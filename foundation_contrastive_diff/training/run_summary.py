"""Publishable training results of one few-shot run, without checkpoints: summary.json, identity.json,
benchmark.json, validation_epoch*.json, metrics.csv as metrics.json, and index.md with the best epoch per head, the
per-epoch scores and the end of train.log.

    python -m training.run_summary --run_root RUN --output OUT
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path

COPIED = ("summary.json", "identity.json", "benchmark.json")
SHOWN = ("train_pooled_signed_dice", "val_selection_score", "val_shuffled_selection_score",
         "val_ellipse_selection_score", "selection_score", "heldout_dice", "lr")


def _cell(value):
    try:
        return f"{float(value):.4g}"
    except (TypeError, ValueError):
        return "-" if value in (None, "") else str(value)


def write_summary(run, output, log_lines=40):
    run, output = Path(run), Path(output)
    output.mkdir(parents=True, exist_ok=False)
    for name in COPIED:
        if (run / name).is_file():
            shutil.copy2(run / name, output / name)
    for path in sorted(run.glob("validation_epoch*.json")):
        shutil.copy2(path, output / path.name)
    rows = []
    if (run / "metrics.csv").is_file():
        with (run / "metrics.csv").open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
    (output / "metrics.json").write_text(json.dumps(rows, indent=1) + "\n", encoding="utf-8")
    lines = [f"# Training results of {run.name}", ""]
    summary = json.loads((run / "summary.json").read_text(encoding="utf-8")) if (run / "summary.json").is_file() \
        else {}
    if summary:
        lines += ["| head | best epoch | best selection score | parameters |", "|---|---|---|---|"]
        lines += [f"| {arm} | {row.get('best_epoch')} | {_cell(row.get('best_score'))} | {row.get('parameters')} |"
                  for arm, row in summary.items()]
    else:
        lines.append("No summary.json: the run has not finished.")
    for arm in sorted({row["arm"] for row in rows}):
        mine = sorted((row for row in rows if row["arm"] == arm), key=lambda row: int(row["epoch"]))
        columns = [column for column in SHOWN if any(row.get(column) not in (None, "") for row in mine)]
        lines += ["", f"## {arm} by epoch", "", "| epoch | " + " | ".join(columns) + " |",
                  "|---|" + "---|" * len(columns)]
        lines += [f"| {row['epoch']} | " + " | ".join(_cell(row.get(column)) for column in columns) + " |"
                  for row in mine]
    if (run / "train.log").is_file():
        tail = (run / "train.log").read_text(encoding="utf-8", errors="replace").splitlines()[-log_lines:]
        lines += ["", f"## End of train.log (last {len(tail)} lines)", "", "```", *tail, "```"]
    (output / "index.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--run_root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--log_lines", type=int, default=40)
    args = parser.parse_args(argv)
    print(f"[run summary] {write_summary(args.run_root, args.output, args.log_lines) / 'index.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
