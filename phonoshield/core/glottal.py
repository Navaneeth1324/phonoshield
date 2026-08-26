"""
PhonoShield Laryngeal Micro-Tremor & Glottal Forensics
Extracts fundamental frequency (F0) pitch periods, cycle-to-cycle Jitter, and Shimmer.
Quantifies physiological vocal fold biomechanics vs synthetic neural vocoder outputs.
"""
import math
from typing import List, Tuple, Dict, Any


def extract_pitch_periods_autocorr(
    samples: List[float],
    sample_rate: int,
    min_f0: float = 70.0,
    max_f0: float = 400.0
) -> Tuple[List[float], List[float]]:
    """
    Extracts pitch cycle periods (T_i in seconds) and peak amplitudes (A_i)
    using short-time normalized autocorrelation.
    """
    min_lag = int(sample_rate / max_f0)
    max_lag = int(sample_rate / min_f0)
    window_size = int(sample_rate * 0.025)  # 25ms analysis window
    hop_size = int(sample_rate * 0.030)     # 30ms hop

    periods = []
    amplitudes = []

    for start in range(0, len(samples) - window_size - max_lag, hop_size):
        segment = samples[start:start + window_size]
        
        # Energy threshold check to ignore silent frames
        r0 = sum(x * x for x in segment)
        if r0 < 0.001 * window_size:
            continue

        best_lag = -1
        max_corr = -1.0

        for lag in range(min_lag, max_lag):
            corr = 0.0
            r_lag = 0.0
            for i in range(window_size):
                s_i = samples[start + lag + i]
                corr += segment[i] * s_i
                r_lag += s_i * s_i

            denom = math.sqrt(r0 * r_lag)
            if denom > 1e-9:
                norm_corr = corr / denom
                if norm_corr > max_corr:
                    max_corr = norm_corr
                    best_lag = lag

        # If voiced periodicity detected
        if max_corr > 0.45 and best_lag > 0:
            period_sec = best_lag / float(sample_rate)
            peak_amp = max(abs(s) for s in segment)
            periods.append(period_sec)
            amplitudes.append(peak_amp)

    return periods, amplitudes


def compute_jitter_shimmer(periods: List[float], amplitudes: List[float]) -> Dict[str, float]:
    """
    Calculates acoustic laryngeal perturbation metrics:
    - Jitter (local %): Cycle-to-cycle frequency variation
    - Shimmer (local %): Cycle-to-cycle amplitude variation
    - Laryngeal Naturalness Score (0.0 to 1.0)
    """
    if len(periods) < 4:
        return {
            "jitter_percent": 0.0,
            "shimmer_percent": 0.0,
            "mean_f0_hz": 0.0,
            "laryngeal_liveness_score": 0.5,
            "is_anomalous": True,
            "period_count": len(periods)
        }

    # Mean Pitch Period and F0
    mean_period = sum(periods) / len(periods)
    mean_f0 = 1.0 / mean_period if mean_period > 0 else 0.0

    # Jitter (Local): sum(|T_i - T_{i+1}|) / ((N - 1) * mean_T) * 100%
    diff_periods = sum(abs(periods[i] - periods[i + 1]) for i in range(len(periods) - 1))
    jitter_pct = (diff_periods / ((len(periods) - 1) * mean_period)) * 100.0

    # Shimmer (Local): sum(|A_i - A_{i+1}|) / ((N - 1) * mean_A) * 100%
    mean_amp = sum(amplitudes) / len(amplitudes)
    if mean_amp > 1e-9:
        diff_amps = sum(abs(amplitudes[i] - amplitudes[i + 1]) for i in range(len(amplitudes) - 1))
        shimmer_pct = (diff_amps / ((len(amplitudes) - 1) * mean_amp)) * 100.0
    else:
        shimmer_pct = 0.0

    # Human speech typical thresholds:
    # Jitter: 0.3% - 2.5%
    # Shimmer: 1.5% - 6.5%
    # AI deepfakes typically have unnaturally low jitter (< 0.2%) or rigid mechanical repetition.
    liveness = 1.0

    # Penalty for robotically low jitter (characteristic of synthetic vocoders)
    if jitter_pct < 0.25:
        liveness -= (0.25 - jitter_pct) / 0.25 * 0.55
    elif jitter_pct > 3.5:
        liveness -= min(0.4, (jitter_pct - 3.5) / 3.0 * 0.4)

    # Penalty for robotically low shimmer
    if shimmer_pct < 1.0:
        liveness -= (1.0 - shimmer_pct) / 1.0 * 0.45
    elif shimmer_pct > 8.0:
        liveness -= min(0.3, (shimmer_pct - 8.0) / 8.0 * 0.3)

    liveness_score = max(0.0, min(1.0, liveness))
    is_anomalous = liveness_score < 0.60

    return {
        "jitter_percent": round(jitter_pct, 4),
        "shimmer_percent": round(shimmer_pct, 4),
        "mean_f0_hz": round(mean_f0, 1),
        "laryngeal_liveness_score": round(liveness_score, 4),
        "is_anomalous": is_anomalous,
        "period_count": len(periods)
    }
