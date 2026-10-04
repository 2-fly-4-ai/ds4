import unittest

from api_bench_workloads import REFERENCE_NOTE, reference_background


class WorkloadControlTests(unittest.TestCase):
    def test_original_workload_unchanged(self):
        for lines in (0, 80, 250, 450):
            self.assertEqual(reference_background(lines), REFERENCE_NOTE * lines)

    def test_arms_share_the_exact_control(self):
        self.assertEqual(reference_background(250, "1-sampled-code"),
                         reference_background(250, "1-sampled-code"))

    def test_distinct_requests_diverge_before_checkpoint(self):
        first = reference_background(250, "0-sampled-code")
        for key in ("1-sampled-code", "0-sampled-story", "0-tool-code-sampled"):
            other = reference_background(250, key)
            self.assertNotEqual(first[:80], other[:80])
            self.assertEqual(other.split("\n", 1)[1], REFERENCE_NOTE * 250)

    def test_invalid_control_rejected(self):
        for lines, key in ((-1, None), (0, "x"), (20, "")):
            with self.assertRaises(ValueError):
                reference_background(lines, key)


if __name__ == "__main__":
    unittest.main()
