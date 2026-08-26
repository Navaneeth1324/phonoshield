"""
PhonoShield Digital Signal Processing (DSP) Foundation
Provides framing, pre-emphasis, windowing, STFT, and raw audio utilities.
"""
import math
import struct
import wave
from typing import List, Tuple, Optional, Dict, Any


def read_wav_file(file_path: str) -> Tuple[List[float], int]:
    """
    Reads a standard PCM WAV file and returns normalized floating-point samples (-1.0 to 1.0)
    and the sample rate.
    """
    with wave.open(file_path, 'rb') as wf:
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        framerate = wf.getframerate()
        n_frames = wf.getnframes()
        raw_bytes = wf.readframes(n_frames)

    if sampwidth == 2:  # 16-bit PCM
        fmt = f"<{n_frames * n_channels}h"
        int_samples = struct.unpack(fmt, raw_bytes)
        max_val = 32768.0
    elif sampwidth == 1:  # 8-bit unsigned PCM
        fmt = f"<{n_frames * n_channels}B"
        int_samples = [s - 128 for s in struct.unpack(fmt, raw_bytes)]
        max_val = 128.0
    elif sampwidth == 4:  # 32-bit PCM
        fmt = f"<{n_frames * n_channels}i"
        int_samples = struct.unpack(fmt, raw_bytes)
        max_val = 2147483648.0
    else:
        raise ValueError(f"Unsupported sample width: {sampwidth} bytes")

    # If stereo or multichannel, average channels down to mono
    if n_channels > 1:
        mono_samples = []
        for i in range(0, len(int_samples), n_channels):
            mono_samples.append(sum(int_samples[i:i + n_channels]) / (n_channels * max_val))
        return mono_samples, framerate
    else:
        return [s / max_val for s in int_samples], framerate


def apply_pre_emphasis(samples: List[float], coeff: float = 0.97) -> List[float]:
    """
    Applies high-pass pre-emphasis filter: y[t] = x[t] - coeff * x[t-1]
    Amplifies high frequencies to balance the natural spectral tilt of human speech.
    """
    if not samples:
        return []
    emphasized = [samples[0]]
    for i in range(1, len(samples)):
        emphasized.append(samples[i] - coeff * samples[i - 1])
    return emphasized


def frame_signal(
    samples: List[float],
    sample_rate: int,
    frame_size_ms: float = 25.0,
    frame_stride_ms: float = 10.0
) -> List[List[float]]:
    """
    Splits continuous audio into overlapping short-time frames (e.g. 25ms frame, 10ms hop).
    """
    frame_len = int(round(sample_rate * (frame_size_ms / 1000.0)))
    frame_step = int(round(sample_rate * (frame_stride_ms / 1000.0)))

    if len(samples) < frame_len:
        # Pad with zeros if shorter than 1 frame
        return [samples + [0.0] * (frame_len - len(samples))]

    frames = []
    for start in range(0, len(samples) - frame_len + 1, frame_step):
        frames.append(samples[start:start + frame_len])
    return frames


def apply_hamming_window(frame: List[float]) -> List[float]:
    """
    Applies Hamming window to minimize spectral leakage at frame boundaries:
    w[n] = 0.54 - 0.46 * cos(2*pi*n / (N - 1))
    """
    N = len(frame)
    if N <= 1:
        return frame
    return [
        s * (0.54 - 0.46 * math.cos(2.0 * math.pi * n / (N - 1)))
        for n, s in enumerate(frame)
    ]


_TWIDDLE_CACHE: Dict[int, Tuple[List[List[float]], List[List[float]]]] = {}


def _get_twiddle_tables(n_fft: int) -> Tuple[List[List[float]], List[List[float]]]:
    if n_fft not in _TWIDDLE_CACHE:
        half_n = n_fft // 2 + 1
        cos_table = []
        sin_table = []
        for k in range(half_n):
            cos_row = [math.cos(-2.0 * math.pi * k * n / n_fft) for n in range(n_fft)]
            sin_row = [math.sin(-2.0 * math.pi * k * n / n_fft) for n in range(n_fft)]
            cos_table.append(cos_row)
            sin_table.append(sin_row)
        _TWIDDLE_CACHE[n_fft] = (cos_table, sin_table)
    return _TWIDDLE_CACHE[n_fft]


def compute_dft(frame: List[float], n_fft: int = 256) -> Tuple[List[float], List[float]]:
    """
    Computes Discrete Fourier Transform (DFT) using precomputed trigonometric tables.
    Returns:
    - Magnitude spectrum |X[k]|
    - Phase spectrum phi[k] in radians (-pi to +pi)
    """
    N = len(frame)
    padded = frame + [0.0] * max(0, n_fft - N)
    padded = padded[:n_fft]

    half_n = n_fft // 2 + 1
    cos_table, sin_table = _get_twiddle_tables(n_fft)

    magnitudes = [0.0] * half_n
    phases = [0.0] * half_n

    for k in range(half_n):
        c_row = cos_table[k]
        s_row = sin_table[k]
        real_part = sum(padded[n] * c_row[n] for n in range(n_fft))
        imag_part = sum(padded[n] * s_row[n] for n in range(n_fft))

        magnitudes[k] = math.sqrt(real_part * real_part + imag_part * imag_part)
        phases[k] = math.atan2(imag_part, real_part)

    return magnitudes, phases


def compute_stft(
    samples: List[float],
    sample_rate: int,
    frame_size_ms: float = 25.0,
    frame_stride_ms: float = 10.0,
    n_fft: int = 256
) -> Tuple[List[List[float]], List[List[float]]]:
    """
    Computes Short-Time Fourier Transform (STFT) across all frames.
    Returns (spectrogram_magnitudes, spectrogram_phases).
    """
    emphasized = apply_pre_emphasis(samples)
    frames = frame_signal(emphasized, sample_rate, frame_size_ms, frame_stride_ms)

    mag_spec = []
    phase_spec = []

    for f in frames:
        windowed = apply_hamming_window(f)
        mags, phs = compute_dft(windowed, n_fft=n_fft)
        mag_spec.append(mags)
        phase_spec.append(phs)

    return mag_spec, phase_spec
