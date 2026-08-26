"""
PhonoShield Neural Vocoder Spectral Artifact Detector
Detects transposed-convolution checkerboard patterns, unnatural brickwall cutoffs,
and spectral roll-off anomalies characteristic of neural audio generators.
"""
import math
from typing import List, Dict, Any


def compute_spectral_regularity(mag_spectrogram: List[List[float]], sample_rate: int) -> Dict[str, float]:
    """
    Analyzes magnitude spectrogram for:
    - High-frequency energy cutoff (unnatural brickwall drop above 7-8kHz)
    - Periodic checkerboard energy spikes (transposed convolution artifacts)
    - Spectral tilt / Spectral Centroid variance
    """
    if not mag_spectrogram or len(mag_spectrogram) < 2:
        return {
            "spectral_tilt_db": 0.0,
            "checkerboard_artifact_score": 0.0,
            "spectral_naturalness_score": 0.5,
            "is_spectral_anomalous": True
        }

    n_frames = len(mag_spectrogram)
    n_bins = len(mag_spectrogram[0])

    # 1. High-frequency energy ratio (top 20% bins vs bottom 20% bins)
    top_bin_start = int(n_bins * 0.8)
    low_bin_end = int(n_bins * 0.2)

    total_low_energy = 0.0
    total_high_energy = 0.0
    checkerboard_spikes = 0
    total_checks = 0

    for f_idx in range(n_frames):
        row = mag_spectrogram[f_idx]
        low_energy = sum(row[:low_bin_end])
        high_energy = sum(row[top_bin_start:])

        total_low_energy += low_energy
        total_high_energy += high_energy

        # Check for alternating 2-bin high-frequency oscillation (checkerboard pattern)
        for k in range(top_bin_start, n_bins - 2):
            val_0 = row[k]
            val_1 = row[k + 1]
            val_2 = row[k + 2]
            # Sharp peak surrounded by lower neighbors
            if val_1 > 1.5 * val_0 and val_1 > 1.5 * val_2 and val_1 > 0.01:
                checkerboard_spikes += 1
            total_checks += 1

    high_ratio = (total_high_energy / (total_low_energy + 1e-9))
    checker_rate = (checkerboard_spikes / float(total_checks)) if total_checks > 0 else 0.0

    # Natural speech has smooth exponential rolloff (high_ratio ~ 0.03 to 0.25)
    # Brickwall truncated models have high_ratio < 0.005
    # Overly noisy vocoders have excessive high_ratio > 0.45 or high checkerboard rate
    naturalness = 1.0
    if high_ratio < 0.008:  # Artificially truncated bandwidth
        naturalness -= 0.45
    elif high_ratio > 0.40:
        naturalness -= min(0.4, (high_ratio - 0.40) / 0.30 * 0.4)

    if checker_rate > 0.15:  # Transposed convolution artifacts
        naturalness -= min(0.5, (checker_rate - 0.15) / 0.20 * 0.5)

    spec_score = max(0.0, min(1.0, naturalness))
    is_anomalous = spec_score < 0.60

    return {
        "high_freq_energy_ratio": round(high_ratio, 4),
        "checkerboard_spike_rate": round(checker_rate, 4),
        "spectral_naturalness_score": round(spec_score, 4),
        "is_spectral_anomalous": is_anomalous
    }
