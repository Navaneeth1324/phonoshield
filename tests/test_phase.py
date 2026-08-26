import unittest
import math
from phonoshield.core.phase import compute_phase_derivatives


class TestPhase(unittest.TestCase):
    def test_smooth_phase_trajectory(self):
        # Smooth linearly progressing phase without artificial modulo cliff
        phase_spec = [[(k * 0.02) - 1.0 for k in range(64)] for _ in range(10)]
        res = compute_phase_derivatives(phase_spec)
        self.assertFalse(res["is_phase_anomalous"])
        self.assertGreater(res["phase_naturalness_score"], 0.60)

    def test_chaotic_discontinuous_phase(self):
        # Heavy phase jumps (+pi / -pi alternating)
        phase_spec = [[(math.pi if k % 2 == 0 else -math.pi) for k in range(64)] for _ in range(10)]
        res = compute_phase_derivatives(phase_spec)
        self.assertTrue(res["is_phase_anomalous"])
        self.assertGreater(res["mean_phase_discontinuity_rate"], 0.50)


if __name__ == "__main__":
    unittest.main()
