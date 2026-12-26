"""run_summary: a run's small results are published, its checkpoints never."""

import csv
import json
import tempfile
import unittest
from pathlib import Path

from training.run_summary import write_summary


class RunSummaryTests(unittest.TestCase):
    def test_publishes_results_without_checkpoints(self):
        with tempfile.TemporaryDirectory() as folder:
            run, output = Path(folder) / "run_x", Path(folder) / "out"
            run.mkdir()
            (run / "summary.json").write_text(json.dumps(dict(fsdiff=dict(best_epoch=2, best_score=0.61,
                                                                         parameters=123))))
            (run / "validation_epoch001.json").write_text("{}")
            (run / "best_fsdiff.pt").write_bytes(b"weights")
            (run / "last.pt").write_bytes(b"state")
            (run / "train.log").write_text("\n".join(f"line {index}" for index in range(100)))
            with (run / "metrics.csv").open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=["arm", "epoch", "val_selection_score", "lr"])
                writer.writeheader()
                writer.writerows([dict(arm="fsdiff", epoch=2, val_selection_score=0.61, lr=1e-4),
                                  dict(arm="fsdiff", epoch=1, val_selection_score=0.5, lr=2e-4)])
            write_summary(run, output, log_lines=5)
            self.assertEqual({path.suffix for path in output.iterdir()}, {".json", ".md"})
            index = (output / "index.md").read_text()
            self.assertIn("| fsdiff | 2 | 0.61 | 123 |", index)
            epochs = index.split("## fsdiff by epoch")[1]
            self.assertLess(epochs.index("| 1 | 0.5 |"), epochs.index("| 2 | 0.61 |"))  # epochs in order
            self.assertIn("line 99", index)
            self.assertNotIn("line 94", index)
            self.assertEqual(len(json.loads((output / "metrics.json").read_text())), 2)


if __name__ == "__main__":
    unittest.main()
