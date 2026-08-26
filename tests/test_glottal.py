import unittest
import math
from phonoshield.core.glottal import compute_jitter_shimmer, extract_pitch_periods_autocorr


class TestGlottal(unittest.TestCase):
    def test_jitter_shimmer_clean_synthetic(self):
        # Perfectly uniform pitch periods (0% jitter) -> should flag low liveness
        periods = [0.008] * 20  # 125 Hz
        amplitudes = [0.9] * 20

        res = compute_jitter_shimmer(periods, amplitudes)
        self.assertAlmostEqual(res["jitter_percent"], 0.0, places=2)
        self.assertAlmostEqual(res["shimmer_percent"], 0.0, places=2)
        # Should be anomalous due to robotic perfection
        self.assertTrue(res["is_anomalous"])

    def test_jitter_shimmer_natural_human(self):
        # Realistic human vocal fold jitter (~1.2%) and shimmer (~3.5%)
        base_period = 0.008
        periods = [base_period + ((-1)**i) * 0.00010 for i in range(20)]
        amplitudes = [0.85 + ((-1)**i) * 0.03 for i in range(20)]

        res = compute_jitter_shimmer(periods, amplitudes)
        self.assertGreater(res["jitter_percent"], 0.5)
        self.assertLessEqual(res["jitter_percent"], 3.0)
        self.assertGreater(res["shimmer_percent"], 1.5)
        self.assertGreater(res["laryngeal_liveness_score"], 0.70)
        self.assertFalse(res["is_anomalous"])


if __name__ == "__main__":
    unittest.main()
