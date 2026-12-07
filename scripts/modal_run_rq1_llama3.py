#!/usr/bin/env python
"""
Modal.com Runner for RQ1 Stability Benchmark — meta-llama/Llama-3.1-8B (BF16).

Cross-family 1:1 comparison counterpart to Qwen/Qwen3-8B-Base (both 8B dense Base, BF16,
identical calibrated budgets: N=300, SHAP=1500, LIME=2500, IG=100/mean, seed=42).

Uses standard @app.function (1x base rate — NOT modal.Sandbox which costs 3x)
and persists both Hugging Face weights and RQ1 checkpoints/results on Modal Volumes.

Prerequisites (meta-llama/Llama-3.1-8B is a gated Hugging Face repository):
    1. Accept Meta Llama 3.1 license at https://huggingface.co/meta-llama/Llama-3.1-8B
    2. Set HF_TOKEN in your environment (or pass --hf-token hf_...):
         PowerShell: $env:HF_TOKEN = "hf_..."
         Bash:       export HF_TOKEN="hf_..."

Usage (from project root):
    # 1. Pre-download weights on CPU (zero GPU cost while downloading ~16 GB):
    modal run scripts/modal_run_rq1_llama3.py --download-only

    # 2. Smoke test (2 samples on A100-40GB):
    modal run scripts/modal_run_rq1_llama3.py --smoke

    # 3. Full RQ1 run (N=300, BF16, detached):
    modal run --detach scripts/modal_run_rq1_llama3.py --samples 300

    # 4. Download results locally when finished:
    modal volume get llm-xai-results rq1_stability_Llama-3.1-8B_bf16 ./results/
"""

import os
import subprocess
import threading
import time
import modal

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

APP_NAME = "llm-xai-rq1-llama3"
HF_CACHE_VOLUME_NAME = "llm-xai-hf-cache"
RESULTS_VOLUME_NAME = "llm-xai-results"

HF_CACHE_MOUNT = "/cache/huggingface"
RESULTS_MOUNT = "/results"

app = modal.App(APP_NAME)

hf_cache_vol = modal.Volume.from_name(HF_CACHE_VOLUME_NAME, create_if_missing=True)
results_vol = modal.Volume.from_name(RESULTS_VOLUME_NAME, create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .pip_install(
        "torch>=2.5.0",
        index_url="https://download.pytorch.org/whl/cu124",
    )
    .pip_install(
        "transformers>=4.46.0,<5.0.0",
        "accelerate>=0.34.0",
        "datasets>=2.19.0",
        "shap>=0.45.1",
        "huggingface_hub>=0.28.0",
        "hf_transfer",
        "scikit-learn",
        "scipy",
        "pandas",
        "matplotlib",
        "seaborn",
        "psutil",
        "tqdm",
    )
    .env(
        {
            "HF_HOME": HF_CACHE_MOUNT,
            "HF_HUB_ENABLE_HF_TRANSFER": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "max_split_size_mb:128",
        }
    )
    .add_local_dir(os.path.join(PROJECT_ROOT, "src"), remote_path="/app/src")
    .add_local_dir(os.path.join(PROJECT_ROOT, "scripts"), remote_path="/app/scripts")
    .add_local_dir(os.path.join(PROJECT_ROOT, "data"), remote_path="/app/data")
)


@app.function(
    image=image,
    cpu=4,
    memory=16384,
    timeout=3600,
    volumes={HF_CACHE_MOUNT: hf_cache_vol},
)
def download_weights(model: str = "meta-llama/Llama-3.1-8B", hf_token: str = ""):
    """
    Downloads gated Llama-3.1-8B weights & tokenizer into the persistent Modal Volume
    using CPU only (avoids paying GPU rates during the ~16 GB download).
    """
    from huggingface_hub import snapshot_download

    if hf_token:
        os.environ["HF_TOKEN"] = hf_token

    print(f"[Modal CPU] Downloading '{model}' into Volume '{HF_CACHE_VOLUME_NAME}' ({HF_CACHE_MOUNT})...")
    t0 = time.time()
    local_path = snapshot_download(
        repo_id=model,
        token=hf_token or None,
    )
    hf_cache_vol.commit()
    elapsed = time.time() - t0
    print(f"[Modal CPU] Download complete and committed to Volume in {elapsed / 60:.1f} min: {local_path}")


@app.function(
    image=image,
    gpu="A100-40GB",
    cpu=8,
    memory=32768,
    timeout=86400,  # 24h max Modal function timeout
    volumes={
        HF_CACHE_MOUNT: hf_cache_vol,
        RESULTS_MOUNT: results_vol,
    },
)
def run_rq1_on_gpu(
    model: str = "meta-llama/Llama-3.1-8B",
    quantization: str = "none",
    samples: int = 300,
    methods: str = "occlusion,grad_x_input,ig,lime,shap",
    max_evals: int = 1500,
    lime_samples: int = 2500,
    ig_steps: int = 100,
    ig_baseline: str = "mean",
    sub_batch_size: int = 0,
    max_run_samples: int = 0,
    seed: int = 42,
    no_resume: bool = False,
    no_noise_floor: bool = False,
    overwrite_methods: bool = False,
    output_subdir: str = "",
    hf_token: str = "",
):
    """
    Executes scripts/run_rq1.py on NVIDIA A100 40 GB in BF16 with periodic
    Modal Volume commits so checkpoints are preserved even if interrupted.
    """
    import torch

    if hf_token:
        os.environ["HF_TOKEN"] = hf_token

    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        print(
            f"[Modal GPU] {props.name} ({props.total_memory / (1024**3):.1f} GB VRAM) "
            f"| sm_{props.major}{props.minor} | bf16={torch.cuda.is_bf16_supported()}"
        )

    tag = model.split("/")[-1]
    prec_suffix = "bf16" if quantization == "none" else quantization
    subdir = output_subdir or f"rq1_stability_{tag}_{prec_suffix}"
    out_dir = os.path.join(RESULTS_MOUNT, subdir)
    os.makedirs(out_dir, exist_ok=True)

    cmd = [
        "python",
        "/app/scripts/run_rq1.py",
        "--model", model,
        "--quantization", quantization,
        "--samples", str(samples),
        "--seed", str(seed),
        "--methods", methods,
        "--max-evals", str(max_evals),
        "--lime-samples", str(lime_samples),
        "--ig-steps", str(ig_steps),
        "--ig-baseline", ig_baseline,
        "--output-dir", out_dir,
    ]
    if sub_batch_size > 0:
        cmd.extend(["--sub-batch-size", str(sub_batch_size)])
    if max_run_samples > 0:
        cmd.extend(["--max-run-samples", str(max_run_samples)])
    if no_resume:
        cmd.append("--no-resume")
    if no_noise_floor:
        cmd.append("--no-noise-floor")
    if overwrite_methods:
        cmd.append("--overwrite-methods")

    print(f"[Modal GPU] Running command:\n  {' '.join(cmd)}")

    # Periodically commit results Volume every 5 minutes so checkpoints survive interruptions
    stop_event = threading.Event()

    def _periodic_commit():
        while not stop_event.wait(300):
            try:
                results_vol.commit()
                print("[Modal Volume] Periodic checkpoint commit completed.")
            except Exception as exc:
                print(f"[Modal Volume] Periodic commit warning: {exc}")

    committer = threading.Thread(target=_periodic_commit, daemon=True)
    committer.start()

    try:
        subprocess.run(cmd, cwd="/app", check=True)
    finally:
        stop_event.set()
        committer.join(timeout=10)
        hf_cache_vol.commit()
        results_vol.commit()
        print(f"[Modal Volume] Final commit saved to '{RESULTS_VOLUME_NAME}/{subdir}'.")


@app.local_entrypoint()
def main(
    model: str = "meta-llama/Llama-3.1-8B",
    quantization: str = "none",
    samples: int = 300,
    methods: str = "occlusion,grad_x_input,ig,lime,shap",
    max_evals: int = 1500,
    lime_samples: int = 2500,
    ig_steps: int = 100,
    ig_baseline: str = "mean",
    sub_batch_size: int = 0,
    max_run_samples: int = 0,
    seed: int = 42,
    no_resume: bool = False,
    no_noise_floor: bool = False,
    overwrite_methods: bool = False,
    download_only: bool = False,
    smoke: bool = False,
    hf_token: str = "",
):
    token = hf_token or os.environ.get("HF_TOKEN", "")
    if not token and model.lower().startswith("meta-llama/"):
        print(
            "[WARNING] No HF_TOKEN provided for gated model 'meta-llama/Llama-3.1-8B'.\n"
            "          If weights are not already cached in Modal Volume 'llm-xai-hf-cache',\n"
            "          set $env:HF_TOKEN='hf_...' or pass --hf-token hf_..."
        )

    if download_only:
        download_weights.remote(model=model, hf_token=token)
        return

    if smoke:
        print("[Modal] Launching 2-sample smoke test on A100-40GB...")
        run_rq1_on_gpu.remote(
            model=model,
            quantization=quantization,
            samples=2,
            methods=methods,
            max_evals=100,
            lime_samples=100,
            ig_steps=10,
            ig_baseline=ig_baseline,
            sub_batch_size=sub_batch_size,
            seed=seed,
            no_resume=True,
            output_subdir="smoke_test_rq1_llama3",
            hf_token=token,
        )
        return

    tag = model.split("/")[-1]
    prec_suffix = "bf16" if quantization == "none" else quantization
    subdir = f"rq1_stability_{tag}_{prec_suffix}"
    print(f"[Modal] Launching RQ1 stability run: {model} ({prec_suffix}, N={samples}) on A100-40GB...")
    run_rq1_on_gpu.remote(
        model=model,
        quantization=quantization,
        samples=samples,
        methods=methods,
        max_evals=max_evals,
        lime_samples=lime_samples,
        ig_steps=ig_steps,
        ig_baseline=ig_baseline,
        sub_batch_size=sub_batch_size,
        max_run_samples=max_run_samples,
        seed=seed,
        no_resume=no_resume,
        no_noise_floor=no_noise_floor,
        overwrite_methods=overwrite_methods,
        output_subdir=subdir,
        hf_token=token,
    )
    print("\nTo download results locally:")
    print(f"  modal volume get {RESULTS_VOLUME_NAME} {subdir} ./results/")
