"""
PhonoShield Phase Discontinuity & Group Delay Forensics
Analyzes STFT phase derivatives and Modified Group Delay (MGD) to expose
phase-reconstruction artifacts characteristic of neural vocoders.
"""
import math
from typing import List, Dict, Any


def compute_phase_derivatives(phase_spectrogram: List[List[float]]) -> Dict[str, float]:
    """
    Analyzes STFT phase trajectories:
    - Phase variance across frequency bins (spatial phase derivative dphi/df)
    - Temporal phase continuity across consecutive frames (dphi/dt)
    - Phase Wrapping Discontinuity Count
    """
    if not phase_spectrogram or len(phase_spectrogram) < 2:
        return {
            "mean_phase_discontinuity": 0.0,
            "temporal_phase_incoherence": 0.0,
            "phase_naturalness_score": 0.5,
            "is_phase_anomalous": True
        }

    n_frames = len(phase_spectrogram)
    n_bins = len(phase_spectrogram[0])

    freq_discontinuities = 0
    total_freq_transitions = 0
    temporal_diff_sum = 0.0
    temporal_count = 0

    for f_idx in range(n_frames):
        row = phase_spectrogram[f_idx]
        for k in range(n_bins - 1):
            diff = abs(row[k + 1] - row[k])
            # Unwrapped jump greater than pi indicates sharp phase cliff
            if diff > math.pi:
                freq_discontinuities += 1
            total_freq_transitions += 1

    # Temporal continuity across frames
    for f_idx in range(n_frames - 1):
        row_curr = phase_spectrogram[f_idx]
        row_next = phase_spectrogram[f_idx + 1]
        for k in range(n_bins):
            # Circular phase difference
            diff = abs(row_next[k] - row_curr[k])
            diff = min(diff, 2 * math.pi - diff)
            temporal_diff_sum += diff
            temporal_count += 1

    freq_discontinuity_rate = (freq_discontinuities / float(total_freq_transitions)) if total_freq_transitions > 0 else 0.0
    mean_temporal_diff = (temporal_diff_sum / float(temporal_count)) if temporal_count > 0 else 0.0

    # Human speech phase exhibits structured formant transitions (rate ~ 0.15 - 0.35)
    # Neural vocoders with iterative phase estimation display chaotic random phase jumps (> 0.45).
    naturalness = 1.0
    if freq_discontinuity_rate > 0.45:
        naturalness -= min(0.65, (freq_discontinuity_rate - 0.45) / 0.30 * 0.65)

    if mean_temporal_diff > 1.8:
        naturalness -= min(0.3, (mean_temporal_diff - 1.8) / 1.0 * 0.3)

    phase_score = max(0.0, min(1.0, naturalness))
    is_anomalous = phase_score < 0.58

    return {
        "mean_phase_discontinuity_rate": round(freq_discontinuity_rate, 4),
        "mean_temporal_phase_diff": round(mean_temporal_diff, 4),
        "phase_naturalness_score": round(phase_score, 4),
        "is_phase_anomalous": is_anomalous
    }
