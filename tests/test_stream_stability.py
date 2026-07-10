from __future__ import annotations

import unittest

from scripts.run_stream_stability_test import evaluate_stability


class StreamStabilityTest(unittest.TestCase):
    def test_accepts_bounded_memory_and_complete_processing(self) -> None:
        metrics = {
            "expected_frames": 1000,
            "frames_processed": 1000,
            "frames_rejected": 0,
            "processing_failures": 0,
            "session_resets": 4,
            "expected_session_resets": 4,
            "processing_fps": 30.0,
            "rss_peak_growth_mb": 24.0,
            "gpu_peak_growth_mb": 16.0,
            "max_active_tracks": 20,
        }
        gates = {
            "min_processing_fps": 10.0,
            "max_rss_growth_mb": 64.0,
            "max_gpu_growth_mb": 64.0,
            "max_active_tracks": 100,
        }

        result = evaluate_stability(metrics, gates)

        self.assertEqual(result["status"], "pass")
        self.assertEqual(result["failures"], [])

    def test_rejects_incomplete_processing_growth_and_state_leaks(self) -> None:
        metrics = {
            "expected_frames": 1000,
            "frames_processed": 999,
            "frames_rejected": 1,
            "processing_failures": 2,
            "session_resets": 3,
            "expected_session_resets": 4,
            "processing_fps": 5.0,
            "rss_peak_growth_mb": 96.0,
            "gpu_peak_growth_mb": 80.0,
            "max_active_tracks": 120,
        }
        gates = {
            "min_processing_fps": 10.0,
            "max_rss_growth_mb": 64.0,
            "max_gpu_growth_mb": 64.0,
            "max_active_tracks": 100,
        }

        result = evaluate_stability(metrics, gates)

        self.assertEqual(result["status"], "fail")
        for signal in (
            "frames_processed",
            "frames_rejected",
            "processing_failures",
            "session_resets",
            "processing_fps",
            "rss_peak_growth_mb",
            "gpu_peak_growth_mb",
            "max_active_tracks",
        ):
            self.assertTrue(any(signal in item for item in result["failures"]), signal)


if __name__ == "__main__":
    unittest.main()
