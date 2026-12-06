#!/usr/bin/env python
"""
CLI Runner for Research Question 1 (RQ1 - Stability Evaluation).

Usage:
    # Uruchomienie w wirtualnym środowisku:
    .venv\\Scripts\\activate
    python scripts/run_rq1.py --samples 100 --methods occlusion,ig,shap --model microsoft/phi-2

    # Lub bezpośrednio przez interpreter środowiska:
    .venv\\Scripts\\python scripts/run_rq1.py --samples 100 --methods occlusion,ig,shap --model microsoft/phi-2
"""

import sys
import os
import argparse

# Check if running inside virtual environment (suppressed in Google Colab / Kaggle environments)
in_colab = "COLAB_GPU" in os.environ or "COLAB_RELEASE_TAG" in os.environ or "google.colab" in sys.modules
in_venv = (sys.prefix != sys.base_prefix) or ("VIRTUAL_ENV" in os.environ)
if not in_venv and not in_colab:
    print("\n" + "!" * 70)
    print("OSTRZEŻENIE: Uruchomiono skrypt w systemowym interpreterze Pythona:")
    print(f"  {sys.executable}")
    print("Wymagane pakiety (np. 'shap', 'torch' z CUDA) znajdują się w '.venv'!")
    print("Aby uniknąć błędów 'ModuleNotFoundError', uruchom:")
    print("  .venv\\Scripts\\activate")
    print("  python scripts/run_rq1.py ...")
    print("LUB bezpośrednio:")
    print("  .venv\\Scripts\\python scripts/run_rq1.py ...")
    print("!" * 70 + "\n")

# Ensure src/ is on python path relative to project root
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC_DIR = os.path.join(PROJECT_ROOT, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from models import SentimentCausalLM
from explainers import (
    OcclusionExplainer,
    SHAPExplainer,
    IntegratedGradientsExplainer,
    GradientXInputExplainer,
    LIMEExplainer,
)
from experiments.rq1_stability import RQ1StabilityExperiment


def main():
    parser = argparse.ArgumentParser(
        description="Eksperyment RQ1: Ocena stabilności wyjaśnień XAI przy perturbacjach promptu (Decision-Preserved Subset)."
    )
    parser.add_argument(
        "--samples", 
        type=int, 
        default=300, 
        help="Liczba próbek ze zbioru SST-2 do ewaluacji (domyślnie: 300)"
    )
    parser.add_argument(
        "--model", 
        type=str, 
        default="Qwen/Qwen2.5-7B", 
        help="Nazwa lub ścieżka modelu HuggingFace (domyślnie: 'Qwen/Qwen2.5-7B')"
    )
    parser.add_argument(
        "--methods",
        type=str,
        default="occlusion,grad_x_input,ig,lime,shap",
        help="Metody do ewaluacji rozdzielone przecinkiem: 'occlusion', 'grad_x_input', 'ig', 'lime', 'shap' (domyślnie: wszystkie 5)"
    )
    parser.add_argument(
        "--max-evals", 
        type=int, 
        default=2500, 
        help="Maksymalna liczba ewaluacji dla permutacyjnego SHAP (domyślnie: 2500)"
    )
    parser.add_argument(
        "--ig-steps",
        type=int,
        default=100,
        help="Liczba kroków integracji numerycznej dla Integrated Gradients (domyślnie: 100)"
    )
    parser.add_argument(
        "--ig-baseline",
        type=str,
        default="mean",
        choices=["zero", "mean", "pad"],
        help="Typ wektora bazowego dla Integrated Gradients: 'mean' (domyślny, stabilny dla LayerNorm/RMSNorm), 'zero' lub 'pad'"
    )
    parser.add_argument(
        "--lime-samples",
        type=int,
        default=1000,
        help="Liczba próbek sąsiedztwa dla LIME (domyślnie: 1000)"
    )
    parser.add_argument(
        "--no-filter-preserved",
        action="store_true",
        help="Wyłącza filtr par ze spójną predykcją (domyślnie: filtr WŁĄCZONY)"
    )
    parser.add_argument(
        "--seed", 
        type=int, 
        default=42, 
        help="Ziarno losowości dla powtarzalności próbek (domyślnie: 42)"
    )
    parser.add_argument(
        "--output-dir", 
        type=str, 
        default="results/rq1_stability", 
        help="Katalog zapisu wyników i wykresów (domyślnie: 'results/rq1_stability')"
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Ignoruje istniejący checkpoint i rozpoczyna obliczenia od zera (domyślnie: wznawianie włączone)."
    )
    parser.add_argument(
        "--max-run-samples",
        type=int,
        default=None,
        help="Maksymalna liczba nowych próbek do przeliczenia w bieżącej sesji (np. podział na partie 12-godzinne)."
    )
    
    parser.add_argument(
        "--no-noise-floor",
        action="store_true",
        help="Wyłącza kontrolę szumu własnego (reseed control) dla LIME/SHAP (domyślnie: WŁĄCZONA)"
    )
    parser.add_argument(
        "--overwrite-methods",
        action="store_true",
        help="Nadpisuje w istniejącym pliku checkpointa wyłącznie wybrane metody (--methods), pozostawiając pozostałe metody bez zmian."
    )
    parser.add_argument(
        "--sub-batch-size",
        type=int,
        default=None,
        help="Opcjonalne ręczne nadpisanie rozmiaru mikro-paczki GPU (domyślnie automatyczne na podstawie VRAM)."
    )
    parser.add_argument(
        "--no-calibrate",
        action="store_true",
        help="Wyłącza kalibrację kontekstową logitów (Zhao et al., 2021); domyślnie kalibracja WŁĄCZONA."
    )
    parser.add_argument(
        "--quantization",
        type=str,
        default="none",
        choices=["none", "8bit", "4bit"],
        help="Opcjonalna kwantyzacja wag przez bitsandbytes ('none', '8bit', '4bit'; domyślnie: 'none')."
    )
    parser.add_argument(
        "--offload-aux-to-cpu",
        action="store_true",
        help="Trzyma pomocnicze moduły modelu (tablicę Engram/PLE, vision tower, MTP) w pamięci CPU RAM, pozostawiając rdzeń LM na GPU (zalecane dla Qwen4-35B-A3B w BF16)."
    )

    args = parser.parse_args()

    selected_methods = [m.strip().lower() for m in args.methods.split(",")]

    # Resolve output-dir relative to project root if relative
    output_dir = args.output_dir
    if not os.path.isabs(output_dir):
        output_dir = os.path.join(PROJECT_ROOT, output_dir)

    filter_preserved = not args.no_filter_preserved
    calibrate_logits = not args.no_calibrate

    print("=" * 70)
    print("LLM XAI EVALUATION FRAMEWORK - RESEARCH QUESTION 1 (STABILITY)")
    print(f"Model: {args.model}")
    if args.quantization != "none":
        print(f"Kwantyzacja (bitsandbytes): {args.quantization}")
    if args.offload_aux_to_cpu:
        print("Offload pomocniczych modułów (Engram/Vision/MTP) do CPU RAM: TAK")
    print(f"Kalibracja kontekstowa logitów (Zhao et al., 2021): {'TAK' if calibrate_logits else 'NIE'}")
    print(f"Próbki SST-2: {args.samples} (seed={args.seed})")
    print(f"Filtr par ze spójną predykcją (Decision-Preserved): {'TAK' if filter_preserved else 'NIE'}")
    print(f"Wybrane metody: {', '.join(selected_methods)}")
    print(f"SHAP max_evals: {args.max_evals} | LIME samples: {args.lime_samples} | IG steps: {args.ig_steps} | IG baseline: {args.ig_baseline}")
    print(f"Katalog wyników: {output_dir}")
    print(f"Auto-wznawianie (Checkpoint): {'WYŁĄCZONE' if args.no_resume else 'WŁĄCZONE'}")
    if args.max_run_samples:
        print(f"Limit próbek w tej sesji: {args.max_run_samples}")
    print("=" * 70)

    model_name = args.model.strip()
    if model_name in ["microsoft/phi", "phi", "phi-2", "phi2"]:
        model_name = "microsoft/phi-2"

    # 1. Initialize model
    model = SentimentCausalLM(
        model_name=model_name,
        sub_batch_size=args.sub_batch_size,
        calibrate_logits=calibrate_logits,
        quantization=None if args.quantization == "none" else args.quantization,
        offload_aux_to_cpu=args.offload_aux_to_cpu,
    )

    # 2. Initialize explainers
    explainers = []
    if "occlusion" in selected_methods or "loo" in selected_methods:
        explainers.append(OcclusionExplainer(model))
    if any(m in selected_methods for m in ["grad_x_input", "gradientxinput", "grad", "saliency"]):
        explainers.append(GradientXInputExplainer(model))
    if any(m in selected_methods for m in ["ig", "integrated_gradients", "integratedgradients"]):
        if IntegratedGradientsExplainer is None:
            raise ImportError("Brak modułu IntegratedGradientsExplainer lub jego zależności!")
        explainers.append(IntegratedGradientsExplainer(model, steps=args.ig_steps, baseline_type=args.ig_baseline))
    if "lime" in selected_methods:
        explainers.append(LIMEExplainer(model, num_samples=args.lime_samples, seed=args.seed))
    if "shap" in selected_methods:
        if SHAPExplainer is None:
            raise ImportError("Pakiet 'shap' nie jest zainstalowany w aktywnym środowisku! Uruchom skrypt w .venv.")
        explainers.append(SHAPExplainer(model, max_evals=args.max_evals))

    if not explainers:
        raise ValueError(f"Nie wybrano żadnej poprawnej metody z: {args.methods}")


    # 3. Create and execute experiment
    experiment = RQ1StabilityExperiment(
        model=model,
        explainers=explainers,
        max_evals_shap=args.max_evals,
        ig_steps=args.ig_steps,
        data_path=os.path.join(PROJECT_ROOT, "data", "sst2_validation.json")
    )

    checkpoint_file = None if args.no_resume else os.path.join(output_dir, "rq1_stability_raw.csv")

    from experiments.rq1_stability import explainer_label
    overwrite_list = [explainer_label(e) for e in explainers] if args.overwrite_methods else None

    print("\n[Start] Rozpoczęcie procedury eksperymentalnej...")
    experiment.run(
        num_samples=args.samples, 
        seed=args.seed, 
        filter_decision_preserved=filter_preserved,
        progress_bar=True,
        checkpoint_path=checkpoint_file,
        max_samples_this_run=args.max_run_samples,
        include_noise_floor=not args.no_noise_floor,
        overwrite_methods=overwrite_list
    )

    # 4. Save artifacts, summary, LaTeX and plots
    print("\n[Zapis] Generowanie podsumowań, tabeli LaTeX oraz wykresów...")
    paths = experiment.save_results(output_dir=output_dir)

    print("\n" + "=" * 70)
    print("ZAKOŃCZONO POMYŚLNIE EKSPERYMENT DLA PYTANIA BADAWCZEGO 1!")
    print(f"Tabela LaTeX gotowa w: {paths['latex_table']}")
    if paths.get("preservation_summary_csv"):
        print(f"Zachowanie decyzji (Preservation Rate): {paths['preservation_summary_csv']}")
    if paths.get("strength_analysis_csv"):
        print(f"Analiza siły perturbacji: {paths['strength_analysis_csv']}")
    print(f"Wykresy do pracy magisterskiej: {paths['plots_dir']}")
    print("=" * 70)

if __name__ == "__main__":
    main()
