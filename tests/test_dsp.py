import unittest
import math
from phonoshield.core.dsp import apply_pre_emphasis, frame_signal, apply_hamming_window, compute_dft, compute_stft


class TestDSP(unittest.TestCase):
    def test_pre_emphasis(self):
        samples = [1.0, 1.0, 1.0, 1.0]
        emphasized = apply_pre_emphasis(samples, coeff=0.97)
        self.assertEqual(len(emphasized), 4)
        self.assertEqual(emphasized[0], 1.0)
        self.assertAlmostEqual(emphasized[1], 0.03, places=4)

    def test_frame_signal(self):
        # 16000 Hz, 1 sec of audio = 16000 samples
        # 25ms frame = 400 samples, 10ms hop = 160 samples
        samples = [0.1] * 16000
        frames = frame_signal(samples, sample_rate=16000, frame_size_ms=25.0, frame_stride_ms=10.0)
        self.assertGreater(len(frames), 50)
        self.assertEqual(len(frames[0]), 400)

    def test_hamming_window(self):
        frame = [1.0] * 100
        windowed = apply_hamming_window(frame)
        self.assertEqual(len(windowed), 100)
        # Edges should be attenuated (~0.08) and center should be ~1.0
        self.assertLess(windowed[0], 0.15)
        self.assertGreater(windowed[50], 0.95)

    def test_dft_sinusoid(self):
        # Generate pure 1000 Hz tone
        sr = 8000
        N = 256
        freq = 1000.0
        tone = [math.sin(2.0 * math.pi * freq * (n / sr)) for n in range(N)]

        mags, phases = compute_dft(tone, n_fft=N)
        self.assertEqual(len(mags), N // 2 + 1)
        self.assertEqual(len(phases), N // 2 + 1)

        # Peak should be at bin index: 1000 / (8000 / 256) = 32
        peak_bin = mags.index(max(mags))
        self.assertTrue(31 <= peak_bin <= 33)


if __name__ == "__main__":
    unittest.main()
