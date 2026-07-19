from __future__ import annotations

import unittest
from pathlib import Path
from unittest.mock import patch

from examples import upstream_queue_demo


class UpstreamQueueDemoTests(unittest.TestCase):
    def test_reference_frames_are_loaded_with_explicit_zero_confidence_floor(self) -> None:
        source = Path("frames.jsonl")
        sentinel = [object(), object()]
        with patch.object(
            upstream_queue_demo,
            "load_frames",
            return_value=sentinel,
        ) as mocked_load:
            frames = upstream_queue_demo.load_reference_frames(source, max_frames=1)

        self.assertEqual(frames, sentinel[:1])
        mocked_load.assert_called_once_with(
            source.resolve(),
            min_confidence=0.0,
        )


if __name__ == "__main__":
    unittest.main()
