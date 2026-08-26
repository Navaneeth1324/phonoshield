"""
PhonoShield Command-Line Interface
"""
import argparse
import sys
import os
import json
import time

from phonoshield.core.classifier import PhonoShieldForensics, AudioVerdict
from phonoshield.core.dsp import read_wav_file
from phonoshield.evaluation.benchmark import evaluate_benchmark, format_academic_report
from phonoshield.web.app import run_web_server


BANNER = r"""
  ██████╗ ██╗  ██╗ ██████╗ ███╗   ██╗ ██████╗ ███████╗██╗  ██╗██╗███████╗██╗     ██████╗ 
  ██╔══██╗██║  ██║██╔═══██╗████╗  ██║██╔═══██╗██╔════╝██║  ██║██║██╔════╝██║     ██╔══██╗
  ██████╔╝███████║██║   ██║██╔██╗ ██║██║   ██║███████╗███████║██║█████╗  ██║     ██║  ██║
  ██╔═══╝ ██╔══██║██║   ██║██║╚██╗██║██║   ██║╚════██║██╔══██║██║██╔══╝  ██║     ██║  ██║
  ██║     ██║  ██║╚██████╔╝██║ ╚████║╚██████╔╝███████║██║  ██║██║███████╗███████╗██████╔╝
  ╚═╝     ╚═╝  ╚═╝ ╚═════╝ ╚═╝  ╚═══╝ ╚═════╝ ╚══════╝╚═╝  ╚═╝╚═╝╚══════╝╚══════╝╚═════╝ 
  >> Real-Time Voice Deepfake & Biometric Defense Framework <<
"""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="phonoshield",
        description="PhonoShield: Real-Time Voice Deepfake Defense via Acoustic & Laryngeal Forensics"
    )
    parser.add_argument("--web", action="store_true", help="Launch interactive Forensic Oscilloscope Web UI")
    parser.add_argument("--benchmark", action="store_true", help="Run formal academic evaluation benchmark (EER, ROC-AUC)")
    parser.add_argument("--file", type=str, help="Path to input audio .wav file to inspect")
    parser.add_argument("--samples", type=int, default=50, help="Number of benchmark evaluation samples (default: 50)")
    parser.add_argument("--port", type=int, default=7777, help="Web UI port (default: 7777)")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Web UI host (default: 127.0.0.1)")
    parser.add_argument("--export", type=str, help="Save evaluation or inspection report to a JSON file")
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()

    print(BANNER)

    forensics = PhonoShieldForensics()

    # Mode 1: Benchmark Mode
    if args.benchmark:
        print(f"[*] Running Academic Evaluation Benchmark ({args.samples} test samples)...")
        results = evaluate_benchmark(n_samples=args.samples, forensics_engine=forensics)
        print(format_academic_report(results))

        if args.export:
            with open(args.export, "w", encoding="utf-8") as f:
                json.dump(results, f, indent=2)
            print(f"[✓] Benchmark metrics exported to {args.export}")
        return

    # Mode 2: Audio File Inspection Mode
    if args.file:
        if not os.path.exists(args.file):
            print(f"[!] Error: File '{args.file}' not found.")
            sys.exit(1)

        print(f"[*] Analyzing audio file: {args.file}...")
        try:
            samples, sr = read_wav_file(args.file)
            report = forensics.analyze_samples(samples, sample_rate=sr)

            print("\n" + "=" * 65)
            print(" 🔬 PHONOSHIELD FORENSIC INSPECTION VERDICT")
            print("=" * 65)
            print(f" Verdict:                {report.verdict.value}")
            print(f" Deepfake Probability:   {report.deepfake_probability * 100:.2f}%")
            print(f" Biological Liveness:    {report.biological_liveness_score * 100:.2f}%")
            print(f" Confidence Score:       {report.confidence_percent:.1f}%")
            print(f" Inference Latency:      {report.processing_time_ms:.2f} ms")
            print("-" * 65)
            print(" Acoustic Forensics Breakdown:")
            print(f"   • Laryngeal Jitter:    {report.glottal_metrics.get('jitter_percent', 0.0)}%")
            print(f"   • Laryngeal Shimmer:   {report.glottal_metrics.get('shimmer_percent', 0.0)}%")
            print(f"   • Phase Discontinuity: {report.phase_metrics.get('mean_phase_discontinuity_rate', 0.0)}")
            print(f"   • Bicoherence Index:   {report.bispectral_metrics.get('bicoherence_index', 0.0)}")
            print(f"   • High-Freq Energy:    {report.spectral_metrics.get('high_freq_energy_ratio', 0.0)}")
            print("-" * 65)
            print(" Forensic Diagnostics:")
            for exp in report.explanations:
                print(f"   - {exp}")
            print("=" * 65 + "\n")

            if args.export:
                with open(args.export, "w", encoding="utf-8") as f:
                    json.dump(report.to_dict(), f, indent=2)
                print(f"[✓] Forensic report saved to {args.export}")

        except Exception as e:
            print(f"[!] Audio inspection failed: {e}")
            sys.exit(1)
        return

    # Mode 3: Web UI Mode (Default)
    print("[*] Launching PhonoShield Forensic Oscilloscope...")
    run_web_server(host=args.host, port=args.port)


if __name__ == "__main__":
    main()
