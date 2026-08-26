"""
PhonoShield Forensic Decision Fusion & Calibrator
Aggregates laryngeal, phase, bispectral, and spectral artifact scores
into a unified Deepfake Probability and Biological Liveness Verdict.
"""
from dataclasses import dataclass
from enum import Enum
from typing import Dict, Any, List, Optional
import time

from phonoshield.core.dsp import compute_stft
from phonoshield.core.glottal import extract_pitch_periods_autocorr, compute_jitter_shimmer
from phonoshield.core.phase import compute_phase_derivatives
from phonoshield.core.bispectrum import compute_bispectral_coupling
from phonoshield.core.spectral_artifacts import compute_spectral_regularity


class AudioVerdict(str, Enum):
    AUTHENTIC_HUMAN = "AUTHENTIC_HUMAN"
    SUSPICIOUS = "SUSPICIOUS"
    AI_DEEPFAKE_CLONE = "AI_DEEPFAKE_CLONE"


@dataclass
class ForensicReport:
    verdict: AudioVerdict
    deepfake_probability: float        # 0.0 to 1.0 (Higher = more likely AI)
    biological_liveness_score: float   # 0.0 to 1.0 (Higher = more likely Human)
    confidence_percent: float          # 0.0% to 100.0%
    processing_time_ms: float
    glottal_metrics: Dict[str, Any]
    phase_metrics: Dict[str, Any]
    bispectral_metrics: Dict[str, Any]
    spectral_metrics: Dict[str, Any]
    explanations: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "verdict": self.verdict.value,
            "deepfake_probability": round(self.deepfake_probability, 4),
            "biological_liveness_score": round(self.biological_liveness_score, 4),
            "confidence_percent": round(self.confidence_percent, 1),
            "processing_time_ms": round(self.processing_time_ms, 2),
            "glottal_metrics": self.glottal_metrics,
            "phase_metrics": self.phase_metrics,
            "bispectral_metrics": self.bispectral_metrics,
            "spectral_metrics": self.spectral_metrics,
            "explanations": self.explanations
        }


class PhonoShieldForensics:
    """
    Main forensic engine coordinating all DSP analyzers.
    """
    def __init__(
        self,
        weight_glottal: float = 0.40,
        weight_phase: float = 0.20,
        weight_bispectrum: float = 0.20,
        weight_spectral: float = 0.20
    ):
        # Weights sum to 1.0
        total = weight_glottal + weight_phase + weight_bispectrum + weight_spectral
        self.w_glottal = weight_glottal / total
        self.w_phase = weight_phase / total
        self.w_bispec = weight_bispectrum / total
        self.w_spectral = weight_spectral / total

    def analyze_samples(self, samples: List[float], sample_rate: int = 16000) -> ForensicReport:
        """
        Executes full forensic evaluation on raw floating-point audio samples.
        """
        start_t = time.perf_counter()

        # 1. DSP Framing & STFT
        mag_spec, phase_spec = compute_stft(samples, sample_rate, n_fft=256)

        # 2. Glottal & Laryngeal Analysis
        periods, amplitudes = extract_pitch_periods_autocorr(samples, sample_rate)
        glottal = compute_jitter_shimmer(periods, amplitudes)

        # 3. Phase Continuity Analysis
        phase_res = compute_phase_derivatives(phase_spec)

        # 4. Higher-Order Statistics & Bispectrum
        bispec_res = compute_bispectral_coupling(samples, sample_rate)

        # 5. Spectral Checkerboard & Bandwidth Regularity
        spectral_res = compute_spectral_regularity(mag_spec, sample_rate)

        # 6. Ensemble Decision Fusion (Biological Liveness Index)
        liveness_score = (
            self.w_glottal * glottal["laryngeal_liveness_score"] +
            self.w_phase * phase_res["phase_naturalness_score"] +
            self.w_bispec * bispec_res["bispectral_naturalness_score"] +
            self.w_spectral * spectral_res["spectral_naturalness_score"]
        )

        deepfake_prob = 1.0 - liveness_score

        # Explanations
        explanations = []
        if glottal["is_anomalous"]:
            explanations.append(f"Anomalous laryngeal tremor: Jitter ({glottal['jitter_percent']}%) lacks natural vocal fold elasticity.")
        if phase_res["is_phase_anomalous"]:
            explanations.append(f"Phase discontinuity jump rate ({phase_res['mean_phase_discontinuity_rate']}) matches neural vocoder reconstruction.")
        if bispec_res["is_bispectrum_anomalous"]:
            explanations.append(f"Low bicoherence ({bispec_res['bicoherence_index']}) indicates decoupled harmonic phase synthesis.")
        if spectral_res["is_spectral_anomalous"]:
            explanations.append(f"High-frequency energy anomalies ({spectral_res['high_freq_energy_ratio']}) match neural upsampling layers.")

        if not explanations:
            explanations.append("Acoustic parameters exhibit natural human vocal tract harmonic coupling and micro-tremor.")

        # Verdict assignment
        if deepfake_prob >= 0.38:
            verdict = AudioVerdict.AI_DEEPFAKE_CLONE
            confidence = min(99.0, max(60.0, 50.0 + (deepfake_prob - 0.38) * 100.0))
        elif deepfake_prob <= 0.25:
            verdict = AudioVerdict.AUTHENTIC_HUMAN
            confidence = min(99.0, max(60.0, 50.0 + (0.25 - deepfake_prob) * 100.0))
        else:
            verdict = AudioVerdict.SUSPICIOUS
            confidence = 50.0 + abs(0.30 - deepfake_prob) * 40.0

        elapsed_ms = (time.perf_counter() - start_t) * 1000.0

        return ForensicReport(
            verdict=verdict,
            deepfake_probability=deepfake_prob,
            biological_liveness_score=liveness_score,
            confidence_percent=confidence,
            processing_time_ms=elapsed_ms,
            glottal_metrics=glottal,
            phase_metrics=phase_res,
            bispectral_metrics=bispec_res,
            spectral_metrics=spectral_res,
            explanations=explanations
        )
