"""
PhonoShield Higher-Order Statistics (HOS) & Bispectrum Forensics
Computes Bispectral Quadratic Phase Coupling (QPC) and Bicoherence to detect
unnatural harmonic independence in neural voice clones.
"""
import math
from typing import List, Dict, Any, Tuple


def compute_bispectral_coupling(
    samples: List[float],
    sample_rate: int,
    n_points: int = 32
) -> Dict[str, float]:
    """
    Computes a sampled 2D Bispectrum B(w1, w2) across primary vocal tract frequency bins
    and estimates the Non-Linear Quadratic Phase Coupling (QPC) index.
    """
    if len(samples) < 512:
        return {
            "bicoherence_index": 0.0,
            "quadratic_coupling_ratio": 0.0,
            "bispectral_naturalness_score": 0.5,
            "is_bispectrum_anomalous": True
        }

    # Perform DFT over analysis segment (downsampled frequency grid)
    segment = samples[:min(len(samples), 1024)]
    N = len(segment)

    # Compute complex spectrum X(k)
    X_real = [0.0] * n_points
    X_imag = [0.0] * n_points

    for k in range(n_points):
        r_sum = 0.0
        i_sum = 0.0
        for n in range(N):
            angle = -2.0 * math.pi * k * n / N
            r_sum += segment[n] * math.cos(angle)
            i_sum += segment[n] * math.sin(angle)
        X_real[k] = r_sum
        X_imag[k] = i_sum

    # Calculate Bispectrum: B(w1, w2) = X(w1) * X(w2) * X*(w1 + w2)
    bicoherence_sum = 0.0
    valid_pairs = 0

    for w1 in range(1, n_points // 2):
        for w2 in range(w1, n_points // 2):
            w3 = w1 + w2
            if w3 < n_points:
                # X(w1) * X(w2)
                r12 = X_real[w1] * X_real[w2] - X_imag[w1] * X_imag[w2]
                i12 = X_real[w1] * X_imag[w2] + X_imag[w1] * X_real[w2]

                # conjugate of X(w3) is (X_real[w3], -X_imag[w3])
                # Multiply (r12 + j i12) * (X_real[w3] - j X_imag[w3])
                b_real = r12 * X_real[w3] + i12 * X_imag[w3]
                b_imag = i12 * X_real[w3] - r12 * X_imag[w3]

                bispec_mag_sq = b_real * b_real + b_imag * b_imag

                # Normalization denominator
                p12 = (X_real[w1]**2 + X_imag[w1]**2) * (X_real[w2]**2 + X_imag[w2]**2)
                p3 = X_real[w3]**2 + X_imag[w3]**2
                denom = p12 * p3

                if denom > 1e-9:
                    bic = bispec_mag_sq / denom
                    bicoherence_sum += min(1.0, bic)
                    valid_pairs += 1

    avg_bicoherence = (bicoherence_sum / float(valid_pairs)) if valid_pairs > 0 else 0.0

    # Human speech exhibits distinct quadratic harmonic coupling (bicoherence ~ 0.20 to 0.65)
    # Vocoder speech has artificially decoupled harmonics (< 0.12) or flat zero-phase coupling.
    naturalness = 1.0
    if avg_bicoherence < 0.14:
        naturalness -= min(0.65, (0.14 - avg_bicoherence) / 0.14 * 0.65)
    elif avg_bicoherence > 0.85:
        naturalness -= min(0.4, (avg_bicoherence - 0.85) / 0.15 * 0.4)

    bispec_score = max(0.0, min(1.0, naturalness))
    is_anomalous = bispec_score < 0.58

    return {
        "bicoherence_index": round(avg_bicoherence, 4),
        "quadratic_coupling_ratio": round(avg_bicoherence * 1.8, 4),
        "bispectral_naturalness_score": round(bispec_score, 4),
        "is_bispectrum_anomalous": is_anomalous
    }
