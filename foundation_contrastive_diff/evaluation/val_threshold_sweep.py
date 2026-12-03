"""Synthetic validation at other score thresholds: heads of several runs (and arm A) on the validation selection
manifest (the pathology tasks the few-shot heads never trained on), per threshold of |score|:

  - pixel Dice, the selection metric: pooled signed Dice per task and draw (GT > 0.001, exact supports), task
    macro, mean over the draws and then over the selection sizes n = 1/4/16 (training validates at 0.5);
  - region F1, the ICU rule on validation: ellipse supports and references, |score| > t, components > 250 px,
    one-to-many F1 per task at n = 16 (evaluation/calibrate_threshold.py);
and per task at each head's best pixel threshold next to 0.5.

    python -m evaluation.val_threshold_sweep --runs_root /cs/labs/josko/sahar_aharon/fcd_runs \
        --dataset_root <pathology pairs> --store <val store> --arm_a_checkpoint <arm A best.pt> \
        --heads run2=run_few_shot_6_9_12:fsdiff combined=run_few_shot_6_9_12_combined:dcama_continuous \
        --output review_outputs/few_shot_val_sweep_<date>
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from evaluation import calibrate_threshold, evaluate_few_shot, few_shot_eval, few_shot_manifests
from evaluation.icu_breakdown import load_heads, parse_heads

SELECTION_N = (1, 4, 16)


@torch.no_grad()
def pixel_counts(manifest, source, extractor, predictors, thresholds, cutoff=0.001, query_chunk=8):
    """run_synthetic's task queries (no nuisance pairs), each prediction scored at every threshold:
    {(predictor, task, n, draw, threshold): signed counts}."""
    totals = defaultdict(lambda: np.zeros(6, np.int64))
    done = set()
    for entry in manifest["entries"]:
        bundle = few_shot_eval.SupportBundle(entry["support"], extractor, source.item)
        for start in range(0, len(entry["queries"]), query_chunk):
            chunk = entry["queries"][start:start + query_chunk]
            query = extractor.pairs(chunk, source.item)
            items = [source.item(key) for key in chunk]
            for name, predictor in predictors.items():
                zero = not predictor.uses_support
                if zero and (name, tuple(chunk), entry["task"]) in done:
                    continue
                prediction = few_shot_eval.predict(predictor, query, bundle.tokens, bundle.labels, bundle.targets)
                n, draw = (0, 0) if zero else (entry["n"], entry["draw"])
                for index, item in enumerate(items):
                    for threshold in thresholds:
                        totals[(name, entry["task"], n, draw, threshold)] += few_shot_eval.signed_counts(
                            prediction[index], item[2], item[3], threshold, cutoff)
                if zero:
                    done.add((name, tuple(chunk), entry["task"]))
    return totals


def pixel_summary(totals, thresholds, names):
    """Per predictor and threshold: the selection score (summarize_synthetic's rule), Dice per n and per task."""
    grouped = defaultdict(lambda: defaultdict(list))  # (name, threshold) -> (n, draw) -> task Dice
    per_task = defaultdict(lambda: defaultdict(list))  # (name, threshold) -> task -> Dice over n and draws
    for (name, task, n, draw, threshold), counts in totals.items():
        dice = few_shot_eval.pooled_dice(counts)
        if dice is not None:
            grouped[(name, threshold)][(n, draw)].append(dice)
            per_task[(name, threshold)][task].append(dice)
    out = {name: dict(score={}, by_n={}, per_task={}) for name in names}
    for name in names:
        for threshold in thresholds:
            cells = grouped.get((name, threshold))
            if not cells:
                continue
            sizes = sorted({n for n, _ in cells})
            by_n = {n: float(np.mean([np.mean(values) for (size, _), values in cells.items() if size == n]))
                    for n in sizes}
            chosen = [n for n in sizes if n in SELECTION_N] or sizes
            label = f"{threshold:g}"
            out[name]["score"][label] = float(np.mean([by_n[n] for n in chosen]))
            out[name]["by_n"][label] = {str(n): value for n, value in by_n.items()}
            out[name]["per_task"][label] = {task: float(np.mean(values))
                                            for task, values in sorted(per_task[(name, threshold)].items())}
        out[name]["best"] = max(out[name]["score"], key=out[name]["score"].get)
    return out


def figure(report, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plot, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    for index, name in enumerate(report["pixel"]):
        color = plt.get_cmap("tab20")(index % 20)
        width = 2.2 if name == "arm_a_supervised" else 1.2
        pixel = report["pixel"][name]["score"]
        axes[0].plot([float(t) for t in pixel], list(pixel.values()), "-o", markersize=3, color=color, label=name,
                     linewidth=width)
        region = report["region"]["predictors"].get(name, {}).get("f1_by_threshold", {})
        if region:
            axes[1].plot([float(t) for t in region], list(region.values()), "-o", markersize=3, color=color,
                         linewidth=width)
    axes[0].axvline(0.5, color="gray", linewidth=0.8)
    axes[0].set_ylabel("pixel Dice (selection metric, n 1/4/16)")
    axes[1].axvline(0.75, color="gray", linewidth=0.8)
    axes[1].set_ylabel(f"region F1, ellipse supports (n = {report['region']['n']})")
    for axis in axes:
        axis.set_xlabel("threshold of |score|")
        axis.grid(alpha=0.3)
    axes[0].legend(fontsize=7, ncol=2)
    plot.suptitle("Synthetic validation (pathology tasks) by threshold; gray: 0.5 (selection) / 0.75 (ICU)")
    plot.tight_layout()
    plot.savefig(path, dpi=90)
    plt.close(plot)


def write_index(report, output):
    f = lambda value: "-" if value is None else f"{value:.3f}"  # noqa: E731
    pixel, region = report["pixel"], report["region"]["predictors"]
    labels = [f"{t:g}" for t in report["thresholds"]]
    lines = ["# Synthetic validation by score threshold", "",
             f"Selection manifest of {Path(report['manifest_run']).name} ({report['tasks']} pathology tasks). Heads: "
             + "; ".join(f"{label} = {row['head']} of {Path(row['run_root']).name} (epoch {row['epoch']})"
                         for label, row in report["heads"].items()), "",
             "## Pixel Dice (the selection metric) by threshold", "",
             "Pooled signed Dice per task and draw (GT > 0.001, exact supports), task macro, mean over draws and over "
             "n = 1/4/16. Training selects epochs at 0.5.", "",
             "| predictor | " + " | ".join(labels) + " | best |", "|---|" + "---|" * (len(labels) + 1)]
    for name, row in pixel.items():
        lines.append(f"| {name} | " + " | ".join(f(row["score"].get(label)) for label in labels)
                     + f" | {f(row['score'][row['best']])} @{row['best']} |")
    region_labels = [label for label in labels if any(float(label) in row["f1_by_threshold"] or label in
                                                      row["f1_by_threshold"] for row in region.values())]
    lines += ["", f"## Region F1 (the ICU rule) by threshold, n = {report['region']['n']}", "",
              "Supports and references redrawn as annotation-tool ellipses; |score| > t, components > "
              f"{report['region']['cc_cutoff']} px; one-to-many F1 per task, mean of the tasks.", "",
              "| predictor | " + " | ".join(region_labels) + " | best |", "|---|" + "---|" * (len(region_labels) + 1)]
    for name, row in region.items():
        values = {f"{float(t):g}": v for t, v in row["f1_by_threshold"].items()}
        best = max(values, key=values.get)
        lines.append(f"| {name} | " + " | ".join(f(values.get(label)) for label in region_labels)
                     + f" | {f(values[best])} @{best} |")
    tasks = sorted({task for row in pixel.values() for values in row["per_task"].values() for task in values})
    lines += ["", "## Pixel Dice per task: at 0.5 / at the head's best threshold", "",
              "| predictor (best) | " + " | ".join(task.replace("|", " / ") for task in tasks) + " |",
              "|---|" + "---|" * len(tasks)]
    for name, row in pixel.items():
        at = lambda label, task: row["per_task"].get(label, {}).get(task)  # noqa: E731
        lines.append(f"| {name} (@{row['best']}) | " + " | ".join(
            f"{f(at('0.5', task))} / {f(at(row['best'], task))}" for task in tasks) + " |")
    lines += ["", "![validation by threshold](val_thresholds.png)", ""]
    (output / "index.md").write_text("\n".join(lines), encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--heads", nargs="+", required=True, help="label=<run folder or name>:<head>")
    parser.add_argument("--runs_root", default=".")
    parser.add_argument("--dataset_root", required=True)
    parser.add_argument("--store")
    parser.add_argument("--arm_a_checkpoint")
    parser.add_argument("--output", required=True)
    parser.add_argument("--thresholds", nargs="+", type=float,
                        default=[0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.75, 0.9])
    parser.add_argument("--region_n", type=int, default=16)
    parser.add_argument("--cc_cutoff", type=int, default=250)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--precision", default="bf16", choices=("fp32", "bf16"))
    parser.add_argument("--chunk", type=int, default=32)
    parser.add_argument("--query_chunk", type=int, default=8)
    parser.add_argument("--cache_pairs", type=int, default=1200)
    args = parser.parse_args(argv)
    args.training_free, args.finetune_steps = False, 0
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    specs = parse_heads(args.heads, args.runs_root)
    heads, config, provenance = load_heads(specs, args.device)
    manifests = {str(root): few_shot_manifests.read_manifest(Path(root) / "val_selection_manifest.json")
                 for _, root, _ in specs}
    if len({manifest["meta"]["sha256"] for manifest in manifests.values()}) > 1:
        raise ValueError("The runs validate on different selection manifests")
    manifest_run, manifest = next(iter(manifests.items()))
    extractor = evaluate_few_shot.make_extractor(config, args)
    predictors, extra = evaluate_few_shot.predictors_for(heads, args, config, args.device)
    source = few_shot_eval.SyntheticPairSource(args.dataset_root, "val", args.store, config["rotation_k"],
                                               config["flip_horizontal"])
    totals = pixel_counts(manifest, source, extractor, predictors, args.thresholds, config.get("target_threshold", 0.001),
                          args.query_chunk)
    print("[val sweep] pixel Dice done; region F1 with ellipse supports", flush=True)
    region = calibrate_threshold.calibrate(manifest, source, extractor,
                                           calibrate_threshold.calibration_predictors(predictors), args.region_n,
                                           tuple(args.thresholds), args.cc_cutoff, query_chunk=args.query_chunk)
    report = dict(heads=provenance, extra=extra, manifest_run=manifest_run, manifest_sha256=manifest["meta"]["sha256"],
                  thresholds=args.thresholds, tasks=len(region["tasks"]),
                  pixel=pixel_summary(totals, args.thresholds, list(predictors)), region=region)
    figure(report, output / "val_thresholds.png")
    (output / "summary.json").write_text(json.dumps(report, indent=1, default=float) + "\n", encoding="utf-8")
    write_index(report, output)
    print(f"[val sweep] {output / 'index.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
