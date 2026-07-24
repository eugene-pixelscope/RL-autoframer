import json
from pathlib import Path
import tempfile
import unittest

from rl.tracking import RunTracker


class RunTrackerTest(unittest.TestCase):
    def test_records_append_only_metrics_and_atomic_latest_state(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            tracker = RunTracker(root, {"updates": 2, "device": "cpu"})
            tracker.record(1, {"mean_reward": 1.25, "visible": .8})
            tracker.record(2, {"mean_reward": 1.5, "visible": .9})
            tracker.finish("completed", {"model": "test"})

            rows = [json.loads(line) for line in
                    (root / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
            latest = json.loads((root / "latest.json").read_text(encoding="utf-8"))
            self.assertEqual([row["update"] for row in rows], [1, 2])
            self.assertEqual(latest["status"], "completed")
            self.assertEqual(latest["summary"]["model"], "test")
            self.assertEqual(latest["total_updates"], 2)


if __name__ == "__main__":
    unittest.main()

