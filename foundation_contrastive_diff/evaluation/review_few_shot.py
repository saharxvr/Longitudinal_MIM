"""Viewable few-shot results of a run's best_<arm>.pt: ICU-100 panels with clinician F1, and synthetic
validation panels.

    python -m evaluation.review_few_shot --run_root RUN --output review_outputs/NAME \
        --clinical_root CLIN --dataset_root DATA --store VAL_STORE --arm_a_checkpoint A_BEST.pt

Writes only .md / .json / .png (publishable):
    index.md         aggregate ICU F1 per predictor and n, paired difference vs arm A, per-pair table, links;
                     secondary: ICU F1 at n = panel_n with each head's threshold chosen on synthetic validation
                     (evaluation/calibrate_threshold.py; --no-calibrate skips it)
    summary.json     the same numbers (draw mean/SD, draw ensemble, 95% pair-bootstrap CI, per-pair F1, calibration)
    icu_curves.png   mean clinician one-to-many F1 vs support size n
    icu/pairN.png    prior, current, clinician votes, then each predictor's signed map at n = panel_n
                     (mean over the draws of consensus supports), scored components outlined
    val/<task>.png   synthetic validation: supports and queries of one selection-manifest draw
ICU-100 is a reused cohort and also serves for development (FEW_SHOT_DIFF_PLAN.md section 6, no fixed primary
result); a setting chosen from it is reported with its cross-validated F1 (icu_support_study).
Training-hashed sources (train_few_shot.SOURCES) are only imported, so a running training can still resume.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from evaluation import calibrate_threshold, evaluate_few_shot, few_shot_eval, few_shot_manifests
from evaluation.evaluate_clinical import icu_patients

ARM_A = "arm_a_supervised"


def _pair_number(key):
    match = re.search(r"(\d+)$", key)
    return (int(match.group(1)) if match else 0, key)


def _label(name, n, draws):
    if name == ARM_A:
        return "arm A (supervised, no support)"
    if n is None:
        return f"{name} (no support)"
    return f"{name} (n={n}, mean of {draws} draws)"


@torch.no_grad()
def ensemble_maps(manifest, source, extractor, predictors, n, query_chunk=4):
    """Model-frame signed maps [1, H, W] per predictor and pair: the mean over the manifest draws at
    support size n (the map run_icu scores as "ensemble"); support-free predictors: their one map."""
    sums, counts = defaultdict(dict), defaultdict(lambda: defaultdict(int))

    def loader(key):
        return source.item(key, "consensus")

    for entry in manifest["entries"]:
        if entry["n"] != n:
            continue
        bundle = few_shot_eval.SupportBundle(entry["support"], extractor, loader)
        for start in range(0, len(entry["queries"]), query_chunk):
            chunk = entry["queries"][start:start + query_chunk]
            query = extractor.pairs(chunk, loader)
            for name, predictor in predictors.items():
                if not predictor.uses_support and all(key in sums[name] for key in chunk):
                    continue
                prediction = few_shot_eval.predict(predictor, query, bundle.tokens, bundle.labels, bundle.targets)
                for index, key in enumerate(chunk):
                    value = prediction[index].to(torch.float16)  # same accumulation as run_icu
                    if not predictor.uses_support:
                        sums[name][key], counts[name][key] = value, 1
                    else:
                        sums[name][key] = value if key not in sums[name] else sums[name][key] + value
                        counts[name][key] += 1
    return {name: {key: total.float() / counts[name][key] for key, total in maps.items()}
            for name, maps in sums.items()}


def per_pair_scores(run, n):
    """{predictor: {pair: one-to-many F1 (mean over readers)}} for the draw ensemble at n (support-free
    predictors: n = 0), and {pair: consensus components (both signs)}."""
    readers = [index for index, name in enumerate(run["reference_names"]) if name != "consensus"]
    scores, components = {}, {}
    for name, by_key in run["results"].items():
        key = next((key for key in ((n, "ensemble"), (0, 0)) if key in by_key), None)
        if key is None:
            continue
        scores[name] = {}
        for pair, terms in by_key[key].items():
            values = few_shot_eval.vector_scores(terms[readers].sum(1))["one_to_many"]
            scores[name][pair] = float(np.mean(values))
            components[pair] = int(terms[-1, :, 1].sum())
    return scores, components


def native_images(source, key):
    if hasattr(source, "native_images"):
        return source.native_images(key)
    prior, current, _, _ = source._load_case(dict(source.cases[key]), source.tools)
    return prior, current


def plot_icu_pair(source, key, maps, labels, scores, threshold, cc_cutoff, path):
    """Original geometry, displayed transposed like evaluate_clinical.plot_case (upright)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from evaluation.evaluate_clinical import restore_prediction
    from evaluation.sweep_clinical_postprocessing import masks_for

    prior, current = native_images(source, key)
    loaded = source.load(key)
    annotations = loaded["annotations"]
    votes = sum(masks[0].astype(np.float32) - masks[1].astype(np.float32) for masks in annotations.values())
    consensus = source.consensus(key)
    outline = (consensus[0] | consensus[1]).T
    count = 3 + len(maps)
    columns = 4
    rows = -(-count // columns)
    figure, axes = plt.subplots(rows, columns, figsize=(3.4 * columns, 3.7 * rows), squeeze=False)
    axes = axes.ravel()
    for axis, image, title in ((axes[0], prior, "prior"), (axes[1], current, "current")):
        axis.imshow(image.T, cmap="gray")
        axis.set_title(f"{key}: {title}" if title == "prior" else title, fontsize=9)
    axes[2].imshow(current.T, cmap="gray")
    signed_votes = votes.T / max(len(annotations), 1)
    axes[2].imshow(np.ma.masked_where(signed_votes == 0, signed_votes), cmap="bwr", vmin=-1, vmax=1, alpha=0.55)
    if outline.any():
        axes[2].contour(outline, levels=[0.5], colors="lime", linewidths=0.8)
    axes[2].set_title(f"{len(annotations)} clinicians: signed votes\nlime = consensus (>= {source_k(source)}/5)",
                      fontsize=8)
    for axis, (name, signed) in zip(axes[3:], maps.items()):
        native = restore_prediction(signed[0], loaded["shape"], source.rotation_k, source.flip)
        positive, negative = masks_for(native, f"components_{cc_cutoff}", threshold)
        axis.imshow(current.T, cmap="gray")
        axis.imshow(np.ma.masked_where(np.abs(native.T) < 0.1, native.T), cmap="bwr", vmin=-1, vmax=1, alpha=0.55)
        if (positive | negative).any():
            axis.contour((positive | negative).T, levels=[0.5], colors="yellow", linewidths=0.8)
        if outline.any():
            axis.contour(outline, levels=[0.5], colors="lime", linewidths=0.6, linestyles="dashed")
        score = scores.get(name, {}).get(key)
        axis.set_title(f"{labels[name]}\nF1 one-to-many {score:.2f} (mean of readers)" if score is not None
                       else labels[name], fontsize=8)
    for axis in axes:
        axis.axis("off")
    figure.suptitle("red = positive, blue = negative; yellow = scored prediction "
                    f"(|score| > {threshold}, components > {cc_cutoff} px); lime = consensus", fontsize=9)
    figure.tight_layout()
    figure.savefig(path, dpi=100)
    plt.close(figure)


def source_k(source):
    return getattr(source, "consensus_k", 3)


def review_icu(source, extractor, predictors, output, panel_names, n_values=(1, 4, 16, 64), panel_n=16,
               draws=10, groups=10, threshold=0.75, cc_cutoff=250, bootstrap=2000, seed=20261127, query_chunk=4,
               calibrated=None):
    """Aggregate clinician F1 (run_icu, consensus supports) plus one panel per pair at n = panel_n. calibrated:
    {predictor: threshold chosen on synthetic validation} -> also a secondary scoring at n = panel_n."""
    pairs = sorted(source.cases)
    pool = [key for key in pairs if source.nonempty(key, "consensus")]
    manifest = few_shot_manifests.icu_manifest(pairs, pool, patients=icu_patients(source.cases),
                                               n_values=tuple(n_values), draws=draws, groups=groups, seed=seed)
    run = few_shot_eval.run_icu(manifest, source, extractor, predictors, "consensus", threshold, cc_cutoff,
                                query_chunk=query_chunk, ensemble=True)
    summary = few_shot_eval.summarize_icu(run, bootstrap=bootstrap, seed=seed)
    differences = {}
    if ARM_A in run["results"]:
        for name in predictors:
            for n in n_values:
                if name != ARM_A and any(size == n for size, _ in run["results"][name]):
                    differences[f"{name}-{ARM_A}|n{n}"] = few_shot_eval.paired_difference(
                        run, name, ARM_A, n, bootstrap=bootstrap, seed=seed)
    scores, components = per_pair_scores(run, panel_n)
    shown = {name: predictors[name] for name in panel_names if name in predictors}
    maps = ensemble_maps(manifest, source, extractor, shown, panel_n, query_chunk)
    labels = {name: _label(name, panel_n if predictor.uses_support else None, draws)
              for name, predictor in shown.items()}
    (output / "icu").mkdir()
    for key in sorted(run["pairs"], key=_pair_number):
        plot_icu_pair(source, key, {name: maps[name][key] for name in shown}, labels, scores, threshold, cc_cutoff,
                      output / "icu" / f"{key}.png")
    evaluate_few_shot.plot_curves(summary, output / "icu_curves.png")
    secondary = None
    if calibrated:
        secondary = calibrate_threshold.calibrated_icu(
            manifest, source, extractor, {name: predictors[name] for name in calibrated}, calibrated, (panel_n,),
            cc_cutoff, bootstrap, seed, ARM_A, query_chunk)
    return dict(pairs=len(pairs), support_pool=len(pool), manifest_sha256=manifest["meta"]["sha256"],
                n_values=list(n_values), panel_n=panel_n, draws=draws, groups=groups, threshold=threshold,
                cc_cutoff=cc_cutoff, summary=summary, paired_differences=differences, panels=list(shown),
                per_pair=scores, consensus_components=components, calibrated=secondary)


def plot_val_task(task, n, supports, items, predictions, dice, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    columns = 3 + len(predictions)
    rows = 1 + len(items)
    figure, axes = plt.subplots(rows, columns, figsize=(2.8 * columns, 2.9 * rows), squeeze=False)
    for column, (_, current, gt, _) in enumerate(supports[:columns]):
        gt = gt[0].float().numpy()
        scale = max(float(np.abs(gt).max()), 1e-3)
        axes[0, column].imshow(current[0].float().numpy(), cmap="gray", vmin=0, vmax=1)
        axes[0, column].imshow(np.ma.masked_where(np.abs(gt) <= 0.001, gt), cmap="bwr", vmin=-scale, vmax=scale,
                               alpha=0.55)
        axes[0, column].set_title(f"support {column + 1} of {n}: GT on current", fontsize=7)
    for row, (prior, current, gt, _) in enumerate(items, start=1):
        scale = max(float(gt.abs().max()), 1e-3)
        changed = (gt[0].abs() > 0.001).numpy()
        panels = [(prior[0], "gray", 0, 1, "query prior"), (current[0], "gray", 0, 1, "query current"),
                  (gt[0], "seismic", -scale, scale, f"GT (max {scale:.3f})")]
        panels += [(prediction[row - 1, 0], "seismic", -1, 1,
                    f"{name}\nDice {dice[name][row - 1]:.2f}" if dice[name][row - 1] is not None else name)
                   for name, prediction in predictions.items()]
        for column, (image, cmap, low, high, title) in enumerate(panels):
            axis = axes[row, column]
            axis.imshow(image.float().numpy(), cmap=cmap, vmin=low, vmax=high)
            if column >= 3 and changed.any():
                axis.contour(changed, levels=[0.5], colors="lime", linewidths=0.6)
            axis.set_title(title, fontsize=7)
    for axis in axes.ravel():
        axis.axis("off")
    figure.suptitle(f"{task}: n = {n}; maps p(+) - p(-), red = positive; lime = GT > 0.001; "
                    "Dice at |p| > 0.5", fontsize=9)
    figure.tight_layout()
    figure.savefig(path, dpi=90)
    plt.close(figure)


@torch.no_grad()
def review_val(manifest, source, extractor, predictors, output, panel_names, val_n=16, queries=4, threshold=0.5,
               cutoff=0.001):
    """Per validation task: the first selection-manifest draw at the largest n <= val_n."""
    sizes = sorted({entry["n"] for entry in manifest["entries"]})
    n = max([size for size in sizes if size <= val_n] or sizes[:1])
    chosen = {}
    for entry in manifest["entries"]:
        if entry["n"] == n and entry["queries"] and entry["task"] not in chosen:
            chosen[entry["task"]] = entry
    shown = {name: predictors[name] for name in panel_names if name in predictors}
    (output / "val").mkdir()
    tasks = {}
    for task, entry in sorted(chosen.items()):
        bundle = few_shot_eval.SupportBundle(entry["support"], extractor, source.item)
        keys = entry["queries"][:queries]
        query = extractor.pairs(keys, source.item)
        items = [source.item(key) for key in keys]
        predictions = {name: few_shot_eval.predict(predictor, query, bundle.tokens, bundle.labels, bundle.targets)
                       for name, predictor in shown.items()}
        dice = {name: [few_shot_eval.pooled_dice(few_shot_eval.signed_counts(
                    prediction[index], item[2], item[3], threshold, cutoff)) for index, item in enumerate(items)]
                for name, prediction in predictions.items()}
        file = re.sub(r"[^A-Za-z0-9_.-]+", "_", task) + ".png"
        plot_val_task(task, n, [source.item(key) for key in entry["support"][:3 + len(shown)]], items,
                      predictions, dice, output / "val" / file)
        tasks[task] = dict(file=f"val/{file}", queries=keys, support=entry["support"],
                           dice_mean={name: (float(np.mean([v for v in values if v is not None]))
                                             if any(v is not None for v in values) else None)
                                      for name, values in dice.items()})
    return dict(n=n, queries_per_task=queries, tasks=tasks)


def _cell(value, digits=3):
    return "-" if value is None else f"{value:.{digits}f}"


def _secondary_lines(calibration, icu):
    """Secondary metric: thresholds chosen on synthetic validation, ICU at n = panel_n."""
    secondary = icu.get("calibrated")
    if not calibration or not secondary:
        return []
    n = icu["panel_n"]
    lines = ["", f"## Secondary: threshold chosen on synthetic validation (ICU at n = {n})", "",
             f"Per predictor, the threshold with the best one-to-many component F1 on the synthetic validation "
             f"tasks (n = {calibration['n']}, ellipse supports and ellipse references, components > "
             f"{calibration['cc_cutoff']} px, task mean; ties go to {calibration['primary']}). No ICU information "
             "is used; arm A is calibrated on its own validation families. Primary metric: the table above.", "",
             "| predictor | chosen threshold | val F1 at chosen | val F1 at primary | ICU one-to-many at chosen "
             "(95% CI) | ICU at primary | vs arm A at chosen (95% CI) |", "|---|---|---|---|---|---|---|"]
    for name, row in calibration["predictors"].items():
        size = n if f"{name}|n{n}" in secondary["summary"] else 0
        chosen = secondary["summary"].get(f"{name}|n{size}", {}).get("draws", {}).get("one_to_many", {})
        primary = icu["summary"].get(f"{name}|n{size}", {}).get("draws", {}).get("one_to_many", {})
        ci = chosen.get("ci95")
        difference = secondary["paired_differences"].get(f"{name}-{ARM_A}|n{n}")
        lines.append(f"| {name} | {row['threshold']} | {_cell(row['f1'])} | {_cell(row['f1_primary'])} | "
                     f"{_cell(chosen.get('mean'))} ({'-' if not ci else f'{ci[0]:.3f}-{ci[1]:.3f}'}) | "
                     f"{_cell(primary.get('mean'))} | "
                     + ("-" if not difference else f"{difference['difference']:+.3f} ({difference['ci95'][0]:+.3f} "
                                                   f"to {difference['ci95'][1]:+.3f})") + " |")
    return lines


def write_index(report, output, title):
    lines = [f"# Few-shot review: {title}", "",
             "ICU-100 is a reused cohort and also serves for development (FEW_SHOT_DIFF_PLAN.md section 6, no fixed "
             "primary result); the F1 to expect from a support format or n chosen on it is the cross-validated table "
             "of the support study. Consensus supports (>= 3 of 5) are the reference format.",
             "", "Heads (best_<arm>.pt by synthetic selection score):", ""]
    lines += [f"- {name}: epoch {row['epoch']}, selection score {_cell(row['val_selection_score'])}"
              for name, row in report["heads"].items()]
    icu = report.get("icu")
    if icu:
        order = icu["panels"] + sorted({key.rsplit("|n", 1)[0] for key in icu["summary"]} - set(icu["panels"]))
        lines += ["", "## ICU-100: mean clinician F1", "",
                  f"Supports: clinician consensus masks of other patients' pairs (leave-group-out, {icu['groups']} "
                  "groups of patients), "
                  f"{icu['draws']} draws per n, pool {icu['support_pool']} non-empty pairs. Scoring: |score| > "
                  f"{icu['threshold']}, components > {icu['cc_cutoff']} px (512 scale), F1 averaged over the "
                  "five clinicians. Arm A reference (earlier evaluation): one-to-many 0.510, one-to-one 0.475.", "",
                  "| predictor | n | one-to-many (draw mean +- SD) | 95% CI | draw ensemble | one-to-one legacy "
                  "| one-to-many vs consensus |", "|---|---|---|---|---|---|---|"]
        for name in order:
            sizes = sorted(int(key.rsplit("|n", 1)[1]) for key in icu["summary"] if key.rsplit("|n", 1)[0] == name)
            for n in sizes:
                row = icu["summary"][f"{name}|n{n}"]
                draws = row.get("draws", {})
                many = draws.get("one_to_many", {})
                ci = many.get("ci95")
                ensemble = row.get("ensemble", {}).get("one_to_many", {}).get("mean")
                lines.append(f"| {name} | {n} | {_cell(many.get('mean'))} +- {_cell(many.get('sd'))} | "
                             f"{'-' if not ci else f'{ci[0]:.3f}-{ci[1]:.3f}'} | {_cell(ensemble)} | "
                             f"{_cell(draws.get('one_to_one_legacy', {}).get('mean'))} | "
                             f"{_cell(many.get('consensus'))} |")
        if icu["paired_differences"]:
            lines += ["", "Paired pair-bootstrap difference vs arm A (one-to-many, draw mean):", "",
                      "| predictor - arm A | n | difference | 95% CI |", "|---|---|---|---|"]
            for key, row in icu["paired_differences"].items():
                name, n = key.rsplit("|n", 1)
                lines.append(f"| {name.removesuffix('-' + ARM_A)} | {n} | {row['difference']:+.3f} | "
                             f"{row['ci95'][0]:+.3f} to {row['ci95'][1]:+.3f} |")
        lines += ["", "![ICU F1 vs support size](icu_curves.png)"]
        lines += _secondary_lines(report.get("calibration"), icu)
    val = report.get("val")
    if val:
        names = list(next(iter(val["tasks"].values()))["dice_mean"]) if val["tasks"] else []
        lines += ["", f"## Synthetic validation (selection manifest, n = {val['n']}, first draw, "
                      f"{val['queries_per_task']} queries per task)", "",
                  "Mean signed Dice of the shown queries (|p| > 0.5 vs GT > 0.001); arm A was trained on these "
                  "families.", "", "| task | " + " | ".join(names) + " |", "|---" * (len(names) + 1) + "|"]
        for task, row in val["tasks"].items():
            lines.append(f"| [{task}]({row['file']}) | "
                         + " | ".join(_cell(row["dice_mean"][name], 2) for name in names) + " |")
    if icu:
        lines += ["", f"## ICU pairs (maps at n = {icu['panel_n']}; per-pair one-to-many F1, mean of readers)", "",
                  "| pair | consensus components | " + " | ".join(icu["panels"]) + " |",
                  "|---" * (len(icu["panels"]) + 2) + "|"]
        for key in sorted(icu["consensus_components"], key=_pair_number):
            lines.append(f"| [{key}](icu/{key}.png) | {icu['consensus_components'][key]} | "
                         + " | ".join(_cell(icu["per_pair"].get(name, {}).get(key), 2) for name in icu["panels"])
                         + " |")
    (output / "index.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--run_root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--arms", nargs="*",
                        help="best_<name>.pt to load and show (default: every head of the run; combined runs use "
                             "branch names, e.g. fsdiff_mixed)")
    parser.add_argument("--clinical_root", help="ICU-100 annotation-tool root (omit to skip ICU)")
    parser.add_argument("--dataset_root", help="Synthetic pathology pairs (omit to skip validation panels)")
    parser.add_argument("--store")
    parser.add_argument("--arm_a_checkpoint")
    parser.add_argument("--n_values", nargs="+", type=int, default=[1, 4, 16, 64])
    parser.add_argument("--panel_n", type=int, default=16)
    parser.add_argument("--draws", type=int, default=10)
    parser.add_argument("--groups", type=int, default=10)
    parser.add_argument("--consensus_k", type=int, default=3)
    parser.add_argument("--threshold", type=float, default=0.75)
    parser.add_argument("--cc_cutoff", type=int, default=250)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--val_n", type=int, default=16)
    parser.add_argument("--val_queries", type=int, default=4)
    parser.add_argument("--training_free", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--calibrate", action=argparse.BooleanOptionalAction, default=True,
                        help="Secondary ICU metric: each head and arm A at its threshold chosen on synthetic val "
                             "(needs --dataset_root and --clinical_root)")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--precision", default="bf16", choices=("fp32", "bf16"))
    parser.add_argument("--chunk", type=int, default=32)
    parser.add_argument("--query_chunk", type=int, default=4)
    parser.add_argument("--cache_pairs", type=int, default=1200)
    parser.add_argument("--seed", type=int, default=20261127)
    args = parser.parse_args(argv)
    args.finetune_steps = 0
    if args.panel_n not in args.n_values:
        parser.error("--panel_n must be one of --n_values")
    if not args.clinical_root and not args.dataset_root:
        parser.error("Nothing to review: give --clinical_root and/or --dataset_root")
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    heads, config, provenance = evaluate_few_shot.load_few_shot_heads(args.run_root, args.arms, args.device)
    extractor = evaluate_few_shot.make_extractor(config, args)
    predictors, extra = evaluate_few_shot.predictors_for(heads, args, config, args.device)
    shown = ([ARM_A] if ARM_A in predictors else []) + [name for name in (args.arms or sorted(heads)) if name in heads]
    report = dict(run_root=str(args.run_root), heads=provenance, **extra)
    source = None
    if args.dataset_root:
        source = few_shot_eval.SyntheticPairSource(args.dataset_root, "val", args.store, config["rotation_k"],
                                                   config["flip_horizontal"])
    calibrated = None
    if args.calibrate and source is not None and args.clinical_root:
        report["calibration"] = calibrate_threshold.calibrate_run(
            args.run_root, source, extractor, predictors, args.panel_n, args.cc_cutoff, args.threshold)
        calibrated = {name: row["threshold"] for name, row in report["calibration"]["predictors"].items()}
    if args.clinical_root:
        icu = few_shot_eval.ICUPairSource(args.clinical_root, config["rotation_k"], config["flip_horizontal"],
                                          args.consensus_k)
        report["icu"] = review_icu(icu, extractor, predictors, output, shown, args.n_values, args.panel_n,
                                   args.draws, args.groups, args.threshold, args.cc_cutoff, args.bootstrap,
                                   args.seed, args.query_chunk, calibrated)
    if source is not None:
        manifest = few_shot_manifests.read_manifest(Path(args.run_root) / "val_selection_manifest.json")
        report["val"] = review_val(manifest, source, extractor, predictors, output, shown, args.val_n,
                                   args.val_queries, config.get("eval_threshold", 0.5),
                                   config.get("target_threshold", 0.001))
    (output / "summary.json").write_text(json.dumps(report, indent=1, default=float) + "\n", encoding="utf-8")
    write_index(report, output, Path(args.run_root).name)
    print(f"[review] {output / 'index.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
