import unittest
from phonoshield.core.classifier import PhonoShieldForensics, AudioVerdict
from phonoshield.evaluation.synthetic_dataset import (
    generate_authentic_human_speech,
    generate_deepfake_synthetic_speech
)


class TestClassifier(unittest.TestCase):
    def setUp(self):
        self.engine = PhonoShieldForensics()

    def test_authentic_human_classification(self):
        samples = generate_authentic_human_speech(duration_sec=1.5, sample_rate=16000, base_f0=120.0)
        report = self.engine.analyze_samples(samples, sample_rate=16000)

        self.assertIn(report.verdict, [AudioVerdict.AUTHENTIC_HUMAN, AudioVerdict.SUSPICIOUS])
        self.assertLess(report.deepfake_probability, 0.50)
        self.assertGreater(report.biological_liveness_score, 0.50)
        self.assertGreater(report.confidence_percent, 50.0)

    def test_deepfake_classification(self):
        samples = generate_deepfake_synthetic_speech(duration_sec=1.5, sample_rate=16000, base_f0=120.0)
        report = self.engine.analyze_samples(samples, sample_rate=16000)

        self.assertEqual(report.verdict, AudioVerdict.AI_DEEPFAKE_CLONE)
        self.assertGreater(report.deepfake_probability, 0.40)
        self.assertLess(report.biological_liveness_score, 0.60)


if __name__ == "__main__":
    unittest.main()
