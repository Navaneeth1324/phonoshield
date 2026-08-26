import unittest
from phonoshield.evaluation.benchmark import evaluate_benchmark, format_academic_report


class TestBenchmark(unittest.TestCase):
    def test_benchmark_pipeline(self):
        # Run a quick 10-sample benchmark
        results = evaluate_benchmark(n_samples=10)

        self.assertEqual(results["dataset_size"], 10)
        self.assertGreater(results["accuracy_percent"], 70.0)
        self.assertGreater(results["roc_auc"], 0.70)
        self.assertLess(results["equal_error_rate_eer"], 0.35)
        self.assertGreater(results["mean_latency_ms"], 0.0)

        report_str = format_academic_report(results)
        self.assertIn("PHONOSHIELD ACADEMIC BENCHMARK", report_str)
        self.assertIn("Equal Error Rate", report_str)


if __name__ == "__main__":
    unittest.main()
