"""Training curves of few-shot runs, per epoch and head (CPU, reads metrics.csv and validation_epochNNN.json):

  - training loss (total and its components) and training Dice (pooled over the training queries);
  - validation selection score with the exact supports, shuffled supports (support use) and ellipse supports;
  - the held-out training missions (heldout_dice, runs with heldout_root: the training missions on CTs no run
    trains on), next to the training Dice;
  - validation Dice per support size (n = 1, 4, 16; task macro, GT > 0.001);
  - the learning rate.

One figure per run plus an overview of the validation score of every run, and index.md / summary.json with
best and last epoch per head.

    python -m evaluation.plot_few_shot_curves --runs_root /cs/labs/josko/sahar_aharon/fcd_runs \
        --runs run_few_shot_6_9_12 run_few_shot_6_9_12_combined --output review_outputs/few_shot_curves_<date>
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

SIZES = (1, 4, 16)
SKIPPED = ("train_pooled_signed_dice", "train_total")


def _number(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(number) else number


def load_run(folder):
    """{head: {epoch: {metric: value}}}: metrics.csv plus the validation Dice per support size."""
    folder = Path(folder)
    heads = defaultdict(dict)
    with (folder / "metrics.csv").open(encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            heads[row["arm"]][int(row["epoch"])] = {key: _number(value) for key, value in row.items()
                                                     if key not in ("arm", "epoch")}
    for path in sorted(folder.glob("validation_epoch*.json")):
        epoch = int(path.stem.removeprefix("validation_epoch"))
        summary = json.loads(path.read_text(encoding="utf-8"))["summary"]
        for head, epochs in heads.items():
            if epoch in epochs:
                for n in SIZES:
                    epochs[epoch][f"val_n{n}"] = summary.get(head, {}).get(f"n{n}_gt0.001", {}).get(
                        "task_macro_dice_mean")
    return dict(heads)


def _series(epochs, key):
    points = [(epoch, values.get(key)) for epoch, values in sorted(epochs.items())]
    return [epoch for epoch, value in points if value is not None], [value for _, value in points if value is not None]


def head_summary(epochs):
    # The score the run selected epochs on (selection_score; runs before 2026-12-16 selected on val_selection_score).
    key = "selection_score" if any(values.get("selection_score") is not None for values in epochs.values()) \
        else "val_selection_score"
    scored = {epoch: values[key] for epoch, values in epochs.items() if values.get(key) is not None}
    last = max(epochs)
    best = max(scored, key=scored.get) if scored else None
    at = lambda epoch, key: None if epoch is None else epochs[epoch].get(key)  # noqa: E731
    first_loss = epochs[min(epochs)].get("train_total")
    return dict(epochs=len(epochs), best_epoch=best, best_val=at(best, "val_selection_score"),
                last_epoch=last, last_val=at(last, "val_selection_score"),
                train_dice_at_best=at(best, "train_pooled_signed_dice"),
                train_dice_last=at(last, "train_pooled_signed_dice"),
                heldout_at_best=at(best, "heldout_dice"), heldout_last=at(last, "heldout_dice"),
                shuffled_at_best=at(best, "val_shuffled_selection_score"),
                ellipse_at_best=at(best, "val_ellipse_selection_score"),
                val_n1_at_best=at(best, "val_n1"), val_n16_at_best=at(best, "val_n16"),
                train_loss_first=first_loss, train_loss_last=epochs[last].get("train_total"))


def plot_run(name, heads, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {head: plt.get_cmap("tab10")(index % 10) for index, head in enumerate(heads)}
    components = sorted({key for epochs in heads.values() for values in epochs.values() for key in values
                         if key.startswith("train_") and key not in SKIPPED})
    held = any(values.get("heldout_dice") is not None for epochs in heads.values() for values in epochs.values())
    styles = ("-", "--", ":", "-.")
    figure, axes = plt.subplots(2, 3, figsize=(18, 9))
    panels = (
        (axes[0, 0], "training loss (total)", [("train_total", "-", None)]),
        (axes[0, 1], "Dice: validation (solid) vs training (dashed)"
         + (" vs held-out training missions (dash-dot)" if held else ""),
         [("val_selection_score", "-", "val"), ("train_pooled_signed_dice", "--", "train"),
          ("heldout_dice", "-.", "held-out")]),
        (axes[0, 2], "validation: exact (solid), shuffled (dotted), ellipse supports (dash-dot)",
         [("val_selection_score", "-", "exact"), ("val_shuffled_selection_score", ":", "shuffled"),
          ("val_ellipse_selection_score", "-.", "ellipse")]),
        (axes[1, 0], "validation Dice by support size: n=1 (dotted), 4 (dashed), 16 (solid)",
         [("val_n1", ":", "n=1"), ("val_n4", "--", "n=4"), ("val_n16", "-", "n=16")]),
        (axes[1, 1], "training loss components (" + ", ".join(
            f"{key.removeprefix('train_')} {style}" for key, style in zip(components, styles)) + ")",
         [(key, style, None) for key, style in zip(components, styles)]),
        (axes[1, 2], "learning rate", [("lr", "-", None)]),
    )
    for axis, title, series in panels:
        for head, epochs in heads.items():
            for key, style, _ in series:
                x, y = _series(epochs, key)
                if x:
                    axis.plot(x, y, style, color=colors[head], linewidth=1.2, marker="." if len(x) < 4 else None)
        axis.set_title(title, fontsize=9)
        axis.set_xlabel("epoch")
        axis.grid(alpha=0.3)
    axes[0, 0].legend(handles=[plt.Line2D([], [], color=color, label=head) for head, color in colors.items()],
                      fontsize=7)
    figure.suptitle(f"{name}: training curves (validation = synthetic pathology tasks, EMA weights when used)")
    figure.tight_layout()
    figure.savefig(path, dpi=90)
    plt.close(figure)


def plot_overview(runs, path):
    """Validation selection score of every run: colour = arm, line style = run."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    arms = sorted({head.split("_")[0] for heads in runs.values() for head in heads})
    colors = {arm: plt.get_cmap("tab10")(index % 10) for index, arm in enumerate(arms)}
    styles = ("-", "--", ":", "-.")
    figure, axis = plt.subplots(figsize=(11, 6))
    for (name, heads), style in zip(runs.items(), styles * 4):
        for head, epochs in heads.items():
            x, y = _series(epochs, "val_selection_score")
            if x:
                axis.plot(x, y, style, color=colors[head.split("_")[0]], linewidth=1.1, label=f"{name}: {head}")
    axis.set_xlabel("epoch")
    axis.set_ylabel("validation selection score (task-macro Dice, n 1/4/16)")
    axis.grid(alpha=0.3)
    axis.legend(fontsize=6, ncol=2)
    figure.tight_layout()
    figure.savefig(path, dpi=90)
    plt.close(figure)


def write_index(output, runs, summary):
    f = lambda value: "-" if value is None else f"{value:.3f}"  # noqa: E731
    lines = ["# Few-shot training curves", "",
             "Per run and head: training loss, training Dice (pooled over the training queries), synthetic validation "
             "score with exact / shuffled / ellipse supports and per support size. Training and validation Dice "
             "measure different targets: training queries are small synthetic changes (about 2-3% of the image) "
             "with distractors, validation queries are pathology regions (about 24%), so their levels are not "
             "comparable; the shapes are (validation peak, decline while training Dice still rises, gap to "
             "shuffled supports).", "", "![overview](overview.png)", ""]
    for name in runs:
        lines += [f"## {name}", "", f"![{name}]({name}.png)", "",
                  "| head | epochs | best val (epoch) | last val | train Dice at best / last | held-out at best / last "
                  "| shuffled at best | ellipse at best | val n=1 / n=16 at best | train loss first / last |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
        for head, row in summary[name].items():
            lines.append(f"| {head} | {row['epochs']} | {f(row['best_val'])} ({row['best_epoch']}) | {f(row['last_val'])} "
                         f"| {f(row['train_dice_at_best'])} / {f(row['train_dice_last'])} "
                         f"| {f(row['heldout_at_best'])} / {f(row['heldout_last'])} | {f(row['shuffled_at_best'])} "
                         f"| {f(row['ellipse_at_best'])} | {f(row['val_n1_at_best'])} / {f(row['val_n16_at_best'])} "
                         f"| {f(row['train_loss_first'])} / {f(row['train_loss_last'])} |")
        lines.append("")
    (output / "index.md").write_text("\n".join(lines), encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--runs", nargs="+", required=True, help="Run folders, or names under --runs_root")
    parser.add_argument("--runs_root", default=".")
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    runs = {}
    for run in args.runs:
        folder = Path(run) if Path(run).is_dir() else Path(args.runs_root) / run
        runs[folder.name] = load_run(folder)
    summary = {name: {head: head_summary(epochs) for head, epochs in heads.items()} for name, heads in runs.items()}
    for name, heads in runs.items():
        plot_run(name, heads, output / f"{name}.png")
    plot_overview(runs, output / "overview.png")
    write_index(output, runs, summary)
    (output / "summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    print(f"[curves] {output / 'index.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
