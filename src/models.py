import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:128"
import torch
import transformers
import numpy as np
from typing import List, Tuple, Dict, Union, Optional

DEFAULT_CALIBRATION_TEXTS: Tuple[str, ...] = ("N/A", "", "[MASK]")
DEFAULT_PROMPT_PREFIX: str = "Classify the sentiment of the following movie review.\nReview: "
DEFAULT_PROMPT_SUFFIX: str = "\nSentiment:"


class SentimentCausalLM:
    """
    Wrapper for Causal LM sentiment classification on GPU/CPU.
    Calculates probabilities for positive/negative sentiment labels with optional
    Contextual Calibration (Zhao et al., ICML 2021) to remove zero-shot label prior bias.
    """
    _prefix_str: str = DEFAULT_PROMPT_PREFIX
    _suffix_str: str = DEFAULT_PROMPT_SUFFIX

    def __init__(
        self, 
        model_name: str = "microsoft/phi-2", 
        torch_dtype: torch.dtype = torch.bfloat16,
        device: str = None,
        sub_batch_size: Optional[int] = None,
        calibrate_logits: bool = True,
        calibration_texts: Optional[List[str]] = None,
        prompt_prefix: str = DEFAULT_PROMPT_PREFIX,
        prompt_suffix: str = DEFAULT_PROMPT_SUFFIX,
        neg_label: str = " negative",
        pos_label: str = " positive",
        quantization: Optional[str] = None,
        device_map: Optional[str] = None,
        offload_aux_to_cpu: bool = False,
    ):
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device
            
        if model_name.strip() in ["microsoft/phi", "phi", "phi-2", "phi2"]:
            model_name = "microsoft/phi-2"
        self.model_name = model_name
        self.dtype = torch_dtype if self.device == "cuda" else torch.float32
        self.quantization = quantization.lower().strip() if isinstance(quantization, str) and quantization.strip().lower() not in ("", "none") else None
        self.offload_aux_to_cpu = bool(offload_aux_to_cpu)

        mode_tags = []
        if self.quantization:
            mode_tags.append(f"quantization={self.quantization}")
        else:
            mode_tags.append(str(self.dtype).replace("torch.", ""))
        if self.offload_aux_to_cpu:
            mode_tags.append("aux->CPU RAM")
        mode_str = f" [{', '.join(mode_tags)}]"
        print(f"Loading model '{model_name}' on {self.device}{mode_str}...")
        self.tokenizer = transformers.AutoTokenizer.from_pretrained(
            model_name, 
            trust_remote_code=True
        )
        self.tokenizer.padding_side = "left"
        
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            
        config = transformers.AutoConfig.from_pretrained(
            model_name, 
            trust_remote_code=True
        )
        if not hasattr(config, "pad_token_id") or config.pad_token_id is None:
            config.pad_token_id = self.tokenizer.pad_token_id

        load_kwargs = {
            "config": config,
            "trust_remote_code": True,
            "low_cpu_mem_usage": True,
        }
        use_device_map = device_map
        if self.quantization in ("8bit", "4bit"):
            if self.device != "cuda":
                raise RuntimeError(f"Quantization '{self.quantization}' requires a CUDA GPU.")
            if self.quantization == "8bit":
                load_kwargs["quantization_config"] = transformers.BitsAndBytesConfig(
                    load_in_8bit=True,
                    llm_int8_enable_fp32_cpu_offload=True,
                )
            else:
                load_kwargs["quantization_config"] = transformers.BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=torch_dtype,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                )
            use_device_map = use_device_map or "auto"
        else:
            load_kwargs["torch_dtype"] = torch_dtype if self.device == "cuda" else torch.float32

        self._aux_cpu_modules: List[str] = []
        if self.offload_aux_to_cpu and self.device == "cuda" and torch.cuda.is_available() and use_device_map in (None, "auto"):
            use_device_map, self._aux_cpu_modules = self._build_aux_offload_device_map(
                config=config,
                torch_dtype=torch_dtype,
                quantization=self.quantization,
            )

        if use_device_map is not None:
            load_kwargs["device_map"] = use_device_map
            load_kwargs["low_cpu_mem_usage"] = True

        self.model = self._load_hf_model(model_name, load_kwargs)
        if self._aux_cpu_modules:
            self._pin_offloaded_aux_to_cpu_execution(self._aux_cpu_modules)
        if use_device_map is None and self.quantization is None:
            self.model = self.model.to(self.device)
        self.model.eval()
        # Freeze model weights so autograd does not retain intermediate activations for dL/dW
        # during torch.autograd.grad(..., inputs_embeds) in IG and Gradient x Input (~1.5-2 GB VRAM saved on 7B-8B).
        self.model.requires_grad_(False)
        self.model.config.pad_token_id = self.tokenizer.pad_token_id
        self.pad_token_id = self.tokenizer.pad_token_id

        # Track actual embedding device (relevant when device_map='auto' is used)
        try:
            self._input_device = self.model.get_input_embeddings().weight.device
        except Exception:
            self._input_device = torch.device(self.device)

        if self.device == "cuda" and torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        # Determine target token IDs for " positive" and " negative"
        # We test both with and without leading space to get exact token IDs
        pos_id = self._get_token_id(" positive", default="positive")
        neg_id = self._get_token_id(" negative", default="negative")
        
        self.target_token_ids = [neg_id, pos_id] # 0: negative, 1: positive
        print(f"Target token IDs -> Negative: {neg_id} ('{self.tokenizer.decode([neg_id])}'), Positive: {pos_id} ('{self.tokenizer.decode([pos_id])}')")

        # Cache parameter count and default sub-batch size once
        self.param_count = sum(p.numel() for p in self.model.parameters())
        self.max_tokens_per_batch: Optional[int] = None
        if self.device == "cuda" and torch.cuda.is_available():
            total_mem = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            is_ultra_heavy = self.param_count > 20e9
            is_heavy_model = self.param_count > 6e9
            if is_ultra_heavy:
                if total_mem >= 130:
                    self.max_tokens_per_batch = 8192
                elif total_mem >= 90:
                    self.max_tokens_per_batch = 2048
                elif total_mem >= 70:
                    self.max_tokens_per_batch = 1024
                else:
                    self.max_tokens_per_batch = 512
            elif total_mem >= 30:
                self.max_tokens_per_batch = 8192
            elif total_mem >= 16:
                self.max_tokens_per_batch = 768 if is_heavy_model else 4096
            else:
                self.max_tokens_per_batch = 512 if is_heavy_model else 2048

            if sub_batch_size is not None:
                self.default_sub_batch_size = max(1, int(sub_batch_size))
            elif is_ultra_heavy:
                if total_mem >= 130:
                    self.default_sub_batch_size = 64
                elif total_mem >= 90:
                    self.default_sub_batch_size = 32
                elif total_mem >= 70:
                    self.default_sub_batch_size = 16
                else:
                    self.default_sub_batch_size = 8
            elif total_mem >= 30:
                self.default_sub_batch_size = 128
            elif total_mem >= 16:
                self.default_sub_batch_size = 24 if is_heavy_model else 64
            else:
                self.default_sub_batch_size = 16 if is_heavy_model else 32
        else:
            self.default_sub_batch_size = max(1, int(sub_batch_size)) if sub_batch_size is not None else 8

        # Target token IDs and prompt template configuration
        self.calibrate_logits: bool = bool(calibrate_logits)
        self._calibration_texts: Optional[List[str]] = list(calibration_texts) if calibration_texts is not None else None
        self._calibration_bias: Optional[torch.Tensor] = None
        self.calibration_prior_probs: Optional[np.ndarray] = None
        self.set_prompt_template(
            prompt_prefix=prompt_prefix,
            prompt_suffix=prompt_suffix,
            neg_label=neg_label,
            pos_label=pos_label,
            calibrate_logits=self.calibrate_logits,
            calibration_texts=self._calibration_texts,
        )

        # Hardware-invariant complexity tracking
        self.forward_pass_count = 0
        self.backward_pass_count = 0
        self.forward_token_count = 0
        self._baseline_forward_latency_s = None

    @staticmethod
    def _resolve_auto_model_classes():
        """Returns ordered candidate AutoModel classes for CausalLM and multimodal LMs."""
        candidates = [transformers.AutoModelForCausalLM]
        for cls_name in ("AutoModelForMultimodalLM", "AutoModelForImageTextToText", "AutoModelForVision2Seq"):
            auto_cls = getattr(transformers, cls_name, None)
            if auto_cls is not None:
                candidates.append(auto_cls)
        return candidates

    @classmethod
    def _is_auxiliary_offload_module(cls, full_name: str, module: torch.nn.Module) -> bool:
        """
        Identifies auxiliary modules that should stay in CPU RAM (llama.cpp-style offload):
        - Engram / PLE / N-gram massive lookup tables (by name or >1B-param Embedding)
        - Vision tower / multimodal encoders (unused for text-only sentiment)
        - Multi-Token Prediction (MTP) heads (unused for single-step logit classification)
        """
        if not full_name:
            return False
        segments = [seg.lower() for seg in full_name.split(".")]
        last = segments[-1]
        # Engram/PLE: offload ONLY the giant lookup table (nn.Embedding), never the whole PLE block —
        # it also contains small CUDA-only ops (e.g. causal_conv1d short conv) that must stay on GPU.
        if isinstance(module, torch.nn.Embedding):
            is_vocab_embed = last in ("embed_tokens", "wte", "word_embeddings")
            if not is_vocab_embed and module.weight.numel() > 1_000_000_000:
                return True
            return False
        # Vision tower and MTP head are never executed in text-only single-step classification.
        if last in ("visual", "vision_tower", "vision_model", "mtp") or last.startswith("mtp_"):
            return True
        return False

    @classmethod
    def _build_aux_offload_device_map(
        cls,
        config,
        torch_dtype: torch.dtype,
        quantization: Optional[str] = None,
    ) -> Union[Dict[str, Union[int, str]], str]:
        """
        Builds a device_map using accelerate's zero-RAM meta skeleton that pins auxiliary
        modules (Engram/PLE tables, vision tower, MTP) to CPU RAM and places the core LM
        on GPU 0 within a safe VRAM budget (spilling any overflow layers to CPU RAM).
        """
        try:
            from accelerate import init_empty_weights
        except ImportError:
            print("[Offload] 'accelerate' not installed; falling back to device_map='auto'.")
            return "auto", []

        empty_model = None
        for auto_cls in cls._resolve_auto_model_classes():
            try:
                with init_empty_weights():
                    empty_model = auto_cls.from_config(config, trust_remote_code=True)
                break
            except ValueError:
                continue
        if empty_model is None:
            print("[Offload] Could not instantiate meta skeleton; falling back to device_map='auto'.")
            return "auto", []

        # 1. Detect top-most auxiliary modules to pin to CPU RAM
        aux_names: List[str] = []
        for name, mod in empty_model.named_modules():
            if not name:
                continue
            if any(name.startswith(parent + ".") for parent in aux_names):
                continue
            if cls._is_auxiliary_offload_module(name, mod):
                aux_names.append(name)

        # Estimate bytes per parameter (embeddings/norms stay in bf16 even under 8bit/4bit)
        base_bpp = 2.0 if torch_dtype in (torch.bfloat16, torch.float16) else 4.0
        lin_bpp = 1.0 if quantization == "8bit" else (0.55 if quantization == "4bit" else base_bpp)

        def _estimate_bytes(mod: torch.nn.Module) -> int:
            total = 0.0
            for sub in mod.modules():
                bpp = lin_bpp if isinstance(sub, torch.nn.Linear) else base_bpp
                for p in sub.parameters(recurse=False):
                    total += p.numel() * bpp
                for b in sub.buffers(recurse=False):
                    total += b.numel() * base_bpp
            return int(total)

        total_vram_bytes = torch.cuda.get_device_properties(0).total_memory
        # Leave ~10% VRAM headroom (at least 6 GB on 80 GB GPUs) for activations & IG gradients
        gpu_budget_bytes = int(total_vram_bytes * 0.90)
        used_gpu_bytes = 0
        cpu_bytes = 0
        device_map: Dict[str, Union[int, str]] = {}

        def _has_aux_descendant(prefix: str) -> bool:
            dot_prefix = prefix + "." if prefix else ""
            return any(a == prefix or a.startswith(dot_prefix) for a in aux_names)

        def _assign(mod: torch.nn.Module, prefix: str):
            nonlocal used_gpu_bytes, cpu_bytes
            if prefix in aux_names:
                device_map[prefix] = "cpu"
                cpu_bytes += _estimate_bytes(mod)
                return

            children = list(mod.named_children())
            if not children:
                if not prefix:
                    return
                sz = _estimate_bytes(mod)
                if used_gpu_bytes + sz <= gpu_budget_bytes:
                    device_map[prefix] = 0
                    used_gpu_bytes += sz
                else:
                    device_map[prefix] = "cpu"
                    cpu_bytes += sz
                return

            # If this container does NOT hold any auxiliary module and fits as a whole on GPU, keep it intact
            if prefix and not _has_aux_descendant(prefix):
                sz = _estimate_bytes(mod)
                if used_gpu_bytes + sz <= gpu_budget_bytes:
                    device_map[prefix] = 0
                    used_gpu_bytes += sz
                    return

            # Otherwise recurse into children (handles layers list & containers with Engram/Visual/MTP)
            for child_name, child_mod in children:
                full = f"{prefix}.{child_name}" if prefix else child_name
                _assign(child_mod, full)

        _assign(empty_model, "")
        del empty_model

        gpu_gb = used_gpu_bytes / (1024**3)
        cpu_gb = cpu_bytes / (1024**3)
        vram_gb = total_vram_bytes / (1024**3)
        aux_preview = ", ".join(aux_names[:6]) + (" ..." if len(aux_names) > 6 else "")
        print(
            f"[Offload] Custom device_map ready -> GPU 0: ~{gpu_gb:.1f} GB / {vram_gb:.1f} GB VRAM | "
            f"CPU RAM: ~{cpu_gb:.1f} GB"
        )
        if aux_names:
            print(f"[Offload] Pinned auxiliary modules to CPU RAM ({len(aux_names)}): {aux_preview}")
        return device_map, aux_names

    def _pin_offloaded_aux_to_cpu_execution(self, aux_names: List[str]) -> None:
        """
        Converts accelerate's default CPU-offload hooks (which try to copy the entire
        38+ GB Engram/PLE table onto GPU 0 before forward!) into true in-place CPU RAM
        execution: weights stay materialized on CPU, inputs move to CPU, lookup runs
        in CPU RAM, and outputs return to GPU 0 via io_same_device=True.
        """
        from accelerate.utils.modeling import set_module_tensor_to_device

        cpu_dev = torch.device("cpu")
        pinned_count = 0
        for name, mod in self.model.named_modules():
            if not name:
                continue
            if not any(name == a or name.startswith(a + ".") for a in aux_names):
                continue
            hook = getattr(mod, "_hf_hook", None)
            if hook is None:
                continue
            if getattr(hook, "offload", False) and getattr(hook, "weights_map", None) is not None:
                for pname, p in list(mod.named_parameters(recurse=False)):
                    if pname in hook.weights_map:
                        set_module_tensor_to_device(mod, pname, cpu_dev, value=hook.weights_map[pname])
                for bname, b in list(mod.named_buffers(recurse=False)):
                    if bname in hook.weights_map:
                        set_module_tensor_to_device(mod, bname, cpu_dev, value=hook.weights_map[bname])
                hook.offload = False
                hook.weights_map = None
            hook.execution_device = cpu_dev
            hook.io_same_device = True
            pinned_count += 1
        print(f"[Offload] Converted {pinned_count} auxiliary module hooks to in-place CPU RAM execution (0 GB copied to GPU).")

        # Parent containers of the offloaded table (e.g. ple_embedding) were split into children in
        # device_map, so their own small direct buffers (e.g. head_vocab_sizes, non-persistent) were never
        # dispatched and stayed on CPU -> move every stray CPU buffer/param outside aux subtrees to GPU 0.
        gpu_dev = torch.device("cuda", 0)
        moved = 0
        for name, mod in self.model.named_modules():
            if any(name == a or name.startswith(a + ".") for a in aux_names):
                continue
            for bname, b in list(mod._buffers.items()):
                if b is not None and b.device.type == "cpu":
                    mod._buffers[bname] = b.to(gpu_dev)
                    moved += 1
            for pname, p in list(mod._parameters.items()):
                if p is not None and p.device.type == "cpu" and p.numel() < 200_000_000:
                    mod._parameters[pname] = torch.nn.Parameter(p.data.to(gpu_dev), requires_grad=p.requires_grad)
                    moved += 1
        if moved:
            print(f"[Offload] Moved {moved} stray CPU buffers/params (outside offloaded tables) to GPU 0.")

    @classmethod
    def _load_hf_model(cls, model_name: str, load_kwargs: Dict):
        """
        Loads a CausalLM checkpoint, with fallback to AutoModelForMultimodalLM /
        AutoModelForImageTextToText for natively multimodal architectures (e.g. Qwen4).
        """
        first_err = None
        for idx, auto_cls in enumerate(cls._resolve_auto_model_classes()):
            try:
                if idx > 0:
                    print(f"AutoModelForCausalLM unsupported for '{model_name}'; loading via {auto_cls.__name__}...")
                return auto_cls.from_pretrained(model_name, **load_kwargs)
            except ValueError as err:
                if first_err is None:
                    first_err = err
                continue
        raise first_err

    def _resolve_lm_backbone(self):
        """Returns the underlying text transformer backbone (handles both CausalLM and multimodal wrappers)."""
        lm = getattr(self.model, "language_model", None) or getattr(getattr(self.model, "model", None), "language_model", None)
        if lm is not None:
            return getattr(lm, "model", lm)
        return getattr(self.model, "model", None) or getattr(self.model, "transformer", None)

    def _compute_calibration_bias(self, calibration_texts: Optional[List[str]] = None) -> None:
        """
        Estimates the model's content-free label prior over {'negative', 'positive'} using
        neutral placeholders ('N/A', '', '[MASK]') per Zhao et al. (ICML 2021) and stores
        the centered log-prior vector b_cal so calibrated logits equal z(x) - b_cal.
        """
        cf_inputs = list(calibration_texts) if calibration_texts is not None else list(DEFAULT_CALIBRATION_TEXTS)
        self._calibration_bias = None
        cf_probs = []
        with torch.inference_mode():
            for cf_text in cf_inputs:
                ids = self.encode_prompt(cf_text, return_tensors="pt")
                raw_logits = self.forward_target_logits(input_ids=ids)[0]
                p = torch.softmax(raw_logits.float(), dim=-1).cpu().numpy()
                cf_probs.append(p)
        p_bar = np.clip(np.mean(cf_probs, axis=0), 1e-8, 1.0 - 1e-8)
        p_bar = p_bar / np.sum(p_bar)
        log_p = np.log(p_bar)
        b_cal = log_p - float(np.mean(log_p))
        self.calibration_prior_probs = p_bar.astype(np.float64)
        self._calibration_bias = torch.tensor(b_cal, dtype=torch.float32, device=self.device).view(1, 2)
        margin_shift = float(b_cal[0] - b_cal[1])
        print(
            f"Contextual calibration (Zhao et al., 2021) -> content-free prior "
            f"P(neg)={p_bar[0]:.4f}, P(pos)={p_bar[1]:.4f} | pos-neg logit correction: {margin_shift:+.4f}"
        )

    @property
    def device_name(self) -> str:
        if self.device == "cuda" and torch.cuda.is_available():
            return torch.cuda.get_device_name(0)
        return "CPU"

    @property
    def device_memory_gb(self) -> float:
        if self.device == "cuda" and torch.cuda.is_available():
            return round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
        return 0.0

    def _get_token_id(self, token_str: str, default: str) -> int:
        ids = self.tokenizer.encode(token_str, add_special_tokens=False)
        if len(ids) > 0:
            return ids[0]
        ids = self.tokenizer.encode(default, add_special_tokens=False)
        return ids[0]

    def set_prompt_template(
        self,
        prompt_prefix: str = DEFAULT_PROMPT_PREFIX,
        prompt_suffix: str = DEFAULT_PROMPT_SUFFIX,
        neg_label: str = " negative",
        pos_label: str = " positive",
        calibrate_logits: Optional[bool] = None,
        calibration_texts: Optional[List[str]] = None,
    ) -> None:
        """
        Updates the prompt template and verbalizers in-place and recomputes
        Contextual Calibration bias without reloading model weights.
        """
        self._prefix_str = str(prompt_prefix)
        self._suffix_str = str(prompt_suffix)
        self._prefix_ids = self.tokenizer.encode(self._prefix_str, add_special_tokens=False)
        self._suffix_ids = self.tokenizer.encode(self._suffix_str, add_special_tokens=False)

        neg_id = self._get_token_id(neg_label, default=neg_label.strip())
        pos_id = self._get_token_id(pos_label, default=pos_label.strip())
        self.target_token_ids = [neg_id, pos_id]

        if calibrate_logits is not None:
            self.calibrate_logits = bool(calibrate_logits)
        if calibration_texts is not None:
            self._calibration_texts = list(calibration_texts)

        if self.calibrate_logits:
            self._compute_calibration_bias(self._calibration_texts)
        else:
            self._calibration_bias = None
            self.calibration_prior_probs = None

    def format_prompt(self, text: str) -> str:
        """Formats review text into a sentiment classification prompt."""
        return f"{self._prefix_str}{text}{self._suffix_str}"

    def encode_prompt(self, text: str, return_tensors: Optional[str] = "pt") -> Union[torch.Tensor, np.ndarray, List[int]]:
        """
        Canonical tokenizer entrypoint for a single review text.
        Always sets add_special_tokens=False so token indices match extract_word_units across all models.
        """
        prompt = self.format_prompt(text)
        encoded = self.tokenizer(prompt, return_tensors=return_tensors, add_special_tokens=False)
        input_ids = encoded["input_ids"]
        if return_tensors == "pt":
            return input_ids.to(self.device)
        return input_ids

    def find_review_span(self, text: str, num_tokens: Optional[int] = None) -> Tuple[int, int, List[int]]:
        """
        Finds the [start, end) token span of the review inside the formatted prompt
        along with the full token ID list (with add_special_tokens=False).
        """
        prompt = self.format_prompt(text)
        text_start = len(self._prefix_str)
        text_end = text_start + len(text)

        if getattr(self.tokenizer, "is_fast", False):
            try:
                encoded = self.tokenizer(prompt, return_offsets_mapping=True, add_special_tokens=False)
                input_ids = list(encoded["input_ids"])
                n_tok = len(input_ids)
                matching = [
                    i for i, (s, e) in enumerate(encoded["offset_mapping"])
                    if max(s, text_start) < min(e, text_end)
                ]
                if matching and (num_tokens is None or n_tok == num_tokens):
                    return matching[0], matching[-1] + 1, input_ids
            except Exception:
                pass

        input_ids = self.tokenizer.encode(prompt, add_special_tokens=False)
        n_tok = len(input_ids) if num_tokens is None else num_tokens
        p_len = len(self._prefix_ids)
        s_len = len(self._suffix_ids)
        if n_tok > p_len + s_len:
            return p_len, n_tok - s_len, input_ids
        return 0, n_tok, input_ids

    def forward_target_logits(
        self,
        input_ids: Optional[torch.Tensor] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        ple_input_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Computes float32 logits of shape (batch_size, 2) for [negative, positive] at the final token position
        WITHOUT materializing full-vocabulary logits across all sequence positions (B, L, V).
        Projects the 2-class head in float32 to eliminate bfloat16 logit quantization (0.0625-0.125 ULP steps)
        and applies Contextual Calibration bias removal when enabled.
        """
        base = self._resolve_lm_backbone()
        out_emb = self.model.get_output_embeddings()
        if base is not None and out_emb is not None and hasattr(out_emb, "weight"):
            # Qwen4's PLE/Engram layer calls base.reverse_embedding(inputs_embeds) when input_ids is None,
            # which broadcasts (B, L, vocab_size, H) -> ~40 GiB OOM and fails on interpolated IG embeddings.
            # Supply ple_input_ids directly via a scoped override on reverse_embedding.
            orig_reverse_emb = getattr(base, "reverse_embedding", None) if (inputs_embeds is not None and input_ids is None) else None
            if orig_reverse_emb is not None:
                def _fast_reverse_embedding(embeds):
                    if ple_input_ids is not None:
                        ids = ple_input_ids.to(device=embeds.device, dtype=torch.long)
                        if ids.shape[0] == 1 and embeds.shape[0] > 1:
                            ids = ids.expand(embeds.shape[0], -1)
                        return ids
                    return torch.full(embeds.shape[:2], self.pad_token_id, dtype=torch.long, device=embeds.device)
                base.reverse_embedding = _fast_reverse_embedding
            try:
                base_out = base(
                    input_ids=input_ids,
                    inputs_embeds=inputs_embeds,
                    attention_mask=attention_mask,
                    use_cache=False,
                    return_dict=True,
                )
            finally:
                if orig_reverse_emb is not None:
                    base.reverse_embedding = orig_reverse_emb
            last_hidden = base_out.last_hidden_state[:, -1, :].to(torch.float32)  # (B, H)
            target_w = out_emb.weight[self.target_token_ids].to(device=last_hidden.device, dtype=torch.float32)    # (2, H)
            raw_b = getattr(out_emb, "bias", None)
            target_b = raw_b[self.target_token_ids].to(device=last_hidden.device, dtype=torch.float32) if raw_b is not None else None
            logits = torch.nn.functional.linear(last_hidden, target_w, target_b)
        else:
            outputs = self.model(
                input_ids=input_ids,
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                use_cache=False,
            )
            logits = outputs.logits[:, -1, self.target_token_ids].to(torch.float32)

        cal_bias = getattr(self, "_calibration_bias", None)
        if cal_bias is not None:
            logits = logits - cal_bias.to(device=logits.device, dtype=logits.dtype)
        return logits

    def predict_single(self, text: str) -> Tuple[int, np.ndarray]:
        """
        Predicts sentiment for a single text.
        Returns:
            predicted_class (0 for negative, 1 for positive),
            probabilities array [p_neg, p_pos]
        """
        input_ids = self.encode_prompt(text, return_tensors="pt")
        self.forward_pass_count += 1
        self.forward_token_count += int(input_ids.shape[1])
        
        with torch.inference_mode():
            target_logits = self.forward_target_logits(input_ids=input_ids)[0]
            probs = torch.softmax(target_logits.float(), dim=-1).cpu().numpy()
            
        pred_class = int(np.argmax(probs))
        return pred_class, probs

    def _effective_sub_batch_size(self, requested_bs: Optional[int], seq_len: int) -> int:
        """
        Caps sub-batch size by a dynamic token-per-batch budget so long sequences
        do not spill VRAM into Windows Shared GPU Memory on 24 GB cards.
        """
        bs = self.default_sub_batch_size if requested_bs is None else max(1, int(requested_bs))
        max_tokens = getattr(self, "max_tokens_per_batch", None)
        if max_tokens is not None and seq_len > 0:
            cap = max(4, max_tokens // int(seq_len))
            bs = min(bs, cap)
        return max(1, bs)

    def predict_tokens_batch(self, token_ids_batch: np.ndarray, sub_batch_size: int = None) -> np.ndarray:
        """
        Memory-safe batch prediction function compatible with SHAP and Occlusion.
        Takes 1D or 2D array of token IDs, returns probabilities [p_neg, p_pos].
        """
        if len(token_ids_batch.shape) == 1:
            token_ids_batch = np.expand_dims(token_ids_batch, axis=0)

        seq_len = int(token_ids_batch.shape[1])
        sub_batch_size = self._effective_sub_batch_size(sub_batch_size, seq_len)

        num_samples = len(token_ids_batch)
        self.forward_pass_count += num_samples
        self.forward_token_count += int(token_ids_batch.size)

        if num_samples <= sub_batch_size:
            token_ids_tensor = torch.as_tensor(token_ids_batch, dtype=torch.long, device=self.device)
            attention_mask = (token_ids_tensor != self.pad_token_id).long()
            with torch.inference_mode():
                target_logits = self.forward_target_logits(input_ids=token_ids_tensor, attention_mask=attention_mask)
                probs = torch.softmax(target_logits.float(), dim=-1).cpu().numpy()
            del token_ids_tensor, attention_mask, target_logits
            return probs

        probs_list = []
        for i in range(0, num_samples, sub_batch_size):
            chunk = token_ids_batch[i:i + sub_batch_size]
            token_ids_tensor = torch.as_tensor(chunk, dtype=torch.long, device=self.device)
            attention_mask = (token_ids_tensor != self.pad_token_id).long()
            with torch.inference_mode():
                target_logits = self.forward_target_logits(input_ids=token_ids_tensor, attention_mask=attention_mask)
                p = torch.softmax(target_logits.float(), dim=-1).cpu().numpy()
                probs_list.append(p)
            del token_ids_tensor, attention_mask, target_logits
            
        return np.vstack(probs_list)

    def predict_texts_batch(self, texts: List[str], sub_batch_size: int = None) -> np.ndarray:
        """
        Batched prediction for raw texts with automatic left-padding and attention mask.
        Returns array of shape (len(texts), 2) with probabilities [p_neg, p_pos].
        """
        if not texts:
            return np.zeros((0, 2), dtype=np.float32)

        prompts = [self.format_prompt(t) for t in texts]
        approx_seq_len = max(16, max(len(p) for p in prompts) // 3)
        sub_batch_size = self._effective_sub_batch_size(sub_batch_size, approx_seq_len)
        num_samples = len(prompts)
        probs_list = []

        for i in range(0, num_samples, sub_batch_size):
            chunk = prompts[i:i + sub_batch_size]
            encoded = self.tokenizer(
                chunk, 
                padding=True, 
                add_special_tokens=False,
                return_tensors="pt"
            ).to(self.device)
            
            self.forward_pass_count += len(chunk)
            self.forward_token_count += int(encoded["input_ids"].numel())

            with torch.inference_mode():
                target_logits = self.forward_target_logits(
                    input_ids=encoded["input_ids"],
                    attention_mask=encoded["attention_mask"]
                )
                p = torch.softmax(target_logits.float(), dim=-1).cpu().numpy()
                probs_list.append(p)
            del encoded, target_logits

        return np.vstack(probs_list)

    def get_input_embeddings(self) -> torch.nn.Module:
        """Returns the input embedding layer of the underlying model."""
        return self.model.get_input_embeddings()

    def predict_embeddings(
        self, 
        inputs_embeds: torch.Tensor, 
        attention_mask: torch.Tensor = None
    ) -> torch.Tensor:
        """
        Calculates probabilities directly from input embeddings.
        Essential for the Embedding Masking Operator in faithfulness evaluations.
        """
        if attention_mask is None:
            attention_mask = torch.ones(
                inputs_embeds.shape[:2], 
                dtype=torch.long, 
                device=inputs_embeds.device
            )

        self.forward_pass_count += int(inputs_embeds.shape[0])
        self.forward_token_count += int(inputs_embeds.shape[0] * inputs_embeds.shape[1])

        with torch.inference_mode():
            target_logits = self.forward_target_logits(inputs_embeds=inputs_embeds, attention_mask=attention_mask)
            probs = torch.softmax(target_logits.float(), dim=-1)
        return probs

    def reset_counters(self):
        """Resets hardware-invariant operation counters."""
        self.forward_pass_count = 0
        self.backward_pass_count = 0
        self.forward_token_count = 0

    def increment_backward_passes(self, count: int = 1):
        """Increments backward / gradient pass counter."""
        self.backward_pass_count += count

    def get_counters(self) -> Dict[str, int]:
        """Returns snapshot of hardware-invariant counters."""
        return {
            "forward_passes": self.forward_pass_count,
            "backward_passes": self.backward_pass_count,
            "forward_tokens": self.forward_token_count
        }

    def benchmark_baseline_forward(self, num_trials: int = 15) -> float:
        """
        Benchmarks median latency of 1 forward pass on current hardware.
        Used to normalize all explanation runtimes into hardware-invariant Forward Units (FwdU).
        """
        import time
        if self._baseline_forward_latency_s is not None:
            return self._baseline_forward_latency_s

        sample_prompt = self.format_prompt("It is a charming and thoroughly engaging romantic comedy.")
        inputs = self.tokenizer(sample_prompt, return_tensors="pt").to(self.device)

        # Warm-up GPU
        with torch.no_grad():
            for _ in range(5):
                _ = self.model(**inputs)

        latencies = []
        for _ in range(num_trials):
            if self.device == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.no_grad():
                _ = self.model(**inputs)
            if self.device == "cuda":
                torch.cuda.synchronize()
            latencies.append(time.perf_counter() - t0)

        self._baseline_forward_latency_s = float(np.median(latencies))
        return self._baseline_forward_latency_s

    def compute_relative_fwdu(self, elapsed_seconds: float) -> float:
        """Converts raw elapsed seconds into Relative Forward Units (FwdU)."""
        baseline = self.benchmark_baseline_forward()
        return float(elapsed_seconds / baseline) if baseline > 0 else 0.0

