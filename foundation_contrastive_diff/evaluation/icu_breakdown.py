"""Why does one few-shot run score lower on ICU-100 than another, and which score threshold suits each head?
Heads of several runs side by side (plus arm A), at one support setting (default: union supports, >= 1 of 5
clinicians, n = 16; the draw-ensemble maps of the review panels). F1 is the review's: one-to-many, region counts
pooled over the pairs, mean of the five clinicians, components > 250 px. Per predictor:

  - F1 and scored area at every fixed threshold of |score| (a sweep; arm A's 0.75 was tuned for arm A);
  - F1 at thresholds relative to each map's own peak |score| (map / max |map|), so the overall intensity of a
    head or of an image does not matter;
  - the threshold chosen on ICU (fixed, peak-relative, or either), cross-validated over the query groups: chosen on
    9 groups, scored on the 10th; the bootstrap repeats the choice; paired with arm A choosing the same way;
  - at the 0.75 threshold: confidence inside / outside the clinicians' marks, sign agreement inside the marks, the
    scored pixels inside any mark, F1 per sign;
and the pairs where two predictors differ most (each at its best fixed threshold), to open the review panels.

    python -m evaluation.icu_breakdown --clinical_root <annotation tool> --arm_a_checkpoint <arm A best.pt> \
        --runs_root /cs/labs/josko/sahar_aharon/fcd_runs \
        --heads run2=run_few_shot_6_9_12:fsdiff combined=run_few_shot_6_9_12_combined:dcama_continuous \
        --output review_outputs/few_shot_icu_breakdown_<date>
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from evaluation import evaluate_few_shot, few_shot_eval, few_shot_manifests
from evaluation.evaluate_clinical import icu_patients

PRIMARY = 0.75
ARM_A = "arm_a_supervised"
VARIANTS = ("fixed", "peak-relative", "either")


def parse_heads(specs, runs_root="."):
    """'label=<run folder or name under runs_root>:<head>' -> [(label, run folder, head)]."""
    parsed = []
    for spec in specs:
        label, rest = spec.split("=", 1) if "=" in spec else (None, spec)
        folder, head = rest.rsplit(":", 1)
        root = Path(folder) if Path(folder).is_dir() else Path(runs_root) / folder
        parsed.append((label or f"{root.name}:{head}", root, head))
    if len({label for label, _, _ in parsed}) != len(parsed):
        raise ValueError("Head labels must be unique")
    return parsed


def load_heads(specs, device):
    heads, provenance, config = {}, {}, None
    for label, root, head in specs:
        loaded, run_config, rows = evaluate_few_shot.load_few_shot_heads(root, [head], device)
        if config and any(run_config[key] != config[key] for key in ("feature_layers", "rotation_k", "flip_horizontal")):
            raise ValueError("Heads of different runs must share the feature depths and the orientation")
        config = config or run_config
        heads[label] = loaded[head]
        provenance[label] = dict(run_root=str(root), head=head, **rows[head])
    return heads, config, provenance


def fixed_label(threshold):
    return f"{threshold:g}"


def peak_label(fraction):
    return f"peak x{fraction:g}"


def reference_components(annotations):
    from evaluation.rescore_subset_clinical_many import components

    return [(components(masks[0]), components(masks[1])) for masks in annotations]


def region_terms(scores, references, threshold, cc_cutoff=250):
    """few_shot_eval.icu_terms with the clinicians' regions labelled once per pair: [readers, 2, 6], scored area."""
    from evaluation.rescore_subset_clinical_many import comparison_terms, components
    from evaluation.sweep_clinical_postprocessing import masks_for

    positive, negative = masks_for(scores, f"components_{cc_cutoff}", threshold)
    predicted = (components(positive), components(negative))
    terms = np.zeros((len(references), 2, 6), np.int64)
    for reader, labelled in enumerate(references):
        for sign in (0, 1):
            terms[reader, sign] = comparison_terms(predicted[sign], labelled[sign])
    return terms, float((positive | negative).mean())


def pair_stats(native, annotations, thresholds=(0.3, 0.5, PRIMARY), relative=(0.5,), cc_cutoff=250):
    """native: signed map in the annotation geometry; annotations: [(positive, negative) per reader]."""
    references = reference_components(annotations)
    positive = np.any([masks[0] for masks in annotations], 0)
    negative = np.any([masks[1] for masks in annotations], 0)
    marked = positive | negative
    single = marked & ~(positive & negative)
    target = np.where(positive, 1, -1)
    magnitude = np.abs(native)
    peak = float(magnitude.max())
    row = dict(marked_area=float(marked.mean()), peak=peak, terms={}, area={}, f1={})
    for threshold in sorted(set(thresholds) | {PRIMARY}):
        row["terms"][fixed_label(threshold)], row["area"][fixed_label(threshold)] = region_terms(
            native, references, threshold, cc_cutoff)
    scaled = native / peak if peak > 0 else native
    for fraction in relative:
        row["terms"][peak_label(fraction)], row["area"][peak_label(fraction)] = region_terms(
            scaled, references, fraction, cc_cutoff)
    for label, terms in row["terms"].items():
        row["f1"][label] = float(few_shot_eval.vector_scores(terms.sum(1))["one_to_many"].mean())
    primary = row["terms"][fixed_label(PRIMARY)]
    row["regions"] = int(primary[0, :, 0].sum())
    row["inside_mean"] = float(magnitude[marked].mean()) if marked.any() else None
    row["outside_mean"] = float(magnitude[~marked].mean())
    for threshold in (0.5, PRIMARY):
        row[f"inside_frac@{threshold:g}"] = float((magnitude[marked] > threshold).mean()) if marked.any() else None
        row[f"outside_frac@{threshold:g}"] = float((magnitude[~marked] > threshold).mean())
    predicted = single & (magnitude > 0.5)
    row["sign_pixels"] = int(predicted.sum())
    row["sign_agree_pixels"] = int((predicted & (np.sign(native) == target)).sum())
    scored = magnitude > PRIMARY
    row["scored_pixels"], row["scored_in_marks"] = int(scored.sum()), int((scored & marked).sum())
    return row


def pooled_f1(rows, label):
    """The review's F1: counts pooled over the pairs, one-to-many per reader, mean of the readers."""
    stack = np.stack([row["terms"][label] for row in rows])  # [pairs, readers, 2, 6]
    return float(few_shot_eval.vector_scores(stack.sum((0, 2)))["one_to_many"].mean())


def aggregate(rows):
    mean = lambda key: float(np.mean([row[key] for row in rows if row[key] is not None]))  # noqa: E731
    ratio = lambda num, den: (sum(row[num] for row in rows) / max(1, sum(row[den] for row in rows)))  # noqa: E731
    labels = list(rows[0]["terms"])
    primary = np.sum([row["terms"][fixed_label(PRIMARY)] for row in rows], 0)  # [readers, signs, 6]
    per_sign = few_shot_eval.vector_scores(primary)["one_to_many"].mean(0)
    fixed = [label for label in labels if not label.startswith("peak")]
    out = dict(f1={label: pooled_f1(rows, label) for label in labels},
               area={label: float(np.mean([row["area"][label] for row in rows])) for label in labels},
               regions_per_pair=mean("regions"), peak_mean=mean("peak"),
               positive_regions=int(primary[0, 0, 0]), negative_regions=int(primary[0, 1, 0]),
               f1_positive_findings=float(per_sign[0]), f1_negative_findings=float(per_sign[1]),
               inside_mean=mean("inside_mean"), outside_mean=mean("outside_mean"),
               sign_agreement=ratio("sign_agree_pixels", "sign_pixels"),
               scored_in_marks=ratio("scored_in_marks", "scored_pixels"))
    out["mean_f1_fixed"] = float(np.mean([out["f1"][label] for label in fixed]))
    out["best_fixed"] = max(fixed, key=lambda label: out["f1"][label])
    for threshold in (0.5, PRIMARY):
        out[f"inside_frac@{threshold:g}"] = mean(f"inside_frac@{threshold:g}")
        out[f"outside_frac@{threshold:g}"] = mean(f"outside_frac@{threshold:g}")
    return out


def threshold_choice(rows, group, readers, weights):
    """Per variant (fixed / peak-relative / either): the threshold chosen on ICU, cross-validated over the query
    groups (icu_support_study.cross_validated_selection; the bootstrap repeats the choice)."""
    from evaluation.icu_support_study import cross_validated_selection

    labels = list(rows[0]["terms"])
    pools = dict(fixed=[label for label in labels if not label.startswith("peak")],
                 **{"peak-relative": [label for label in labels if label.startswith("peak")]}, either=labels)
    result = {}
    for variant, chosen in pools.items():
        if not chosen:
            continue
        candidates = {label: np.stack([row["terms"][label].sum(1) for row in rows])[None] for label in chosen}
        entry = cross_validated_selection(candidates, group, readers, weights)
        counts = defaultdict(int)
        for label in entry["choices"].values():
            counts[label] += 1
        entry["chosen_counts"] = dict(counts)
        result[variant] = entry
    return result


def threshold_figure(report, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    for index, (name, row) in enumerate(report["predictors"].items()):
        color = plt.get_cmap("tab20")(index % 20)
        for axis, prefix in ((axes[0], ""), (axes[1], "peak x")):
            labels = [label for label in row["f1"] if label.startswith("peak") == bool(prefix)]
            x = [float(label.removeprefix(prefix)) for label in labels]
            axis.plot(x, [row["f1"][label] for label in labels], "-o", markersize=3, color=color, label=name,
                      linewidth=2.2 if name == ARM_A else 1.2)
    axes[0].axvline(PRIMARY, color="gray", linewidth=0.8)
    axes[0].set_xlabel("fixed threshold of |score| (gray: 0.75, tuned for arm A)")
    axes[1].set_xlabel("threshold as a fraction of the map's own peak |score|")
    for axis in axes:
        axis.set_ylabel("ICU one-to-many F1 (pooled, mean of clinicians)")
        axis.grid(alpha=0.3)
    axes[0].legend(fontsize=7, ncol=2)
    figure.tight_layout()
    figure.savefig(path, dpi=90)
    plt.close(figure)


def confidence_figure(samples, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(10, 5))
    bins = np.linspace(0, 1, 41)
    for index, (name, (inside, outside)) in enumerate(samples.items()):
        color = plt.get_cmap("tab20")(index % 20)
        for values, style, where in ((inside, "-", "inside marks"), (outside, ":", "outside")):
            if len(values):
                density, edges = np.histogram(values, bins=bins, density=True)
                axis.plot((edges[1:] + edges[:-1]) / 2, density, style, color=color, label=f"{name} ({where})")
    axis.set_yscale("log")
    axis.set_xlabel("|score|")
    axis.set_ylabel("density (log)")
    axis.axvline(PRIMARY, color="gray", linewidth=0.8)
    axis.set_title("|score| inside the clinicians' marks (solid) and outside (dotted)")
    axis.legend(fontsize=6, ncol=2)
    figure.tight_layout()
    figure.savefig(path, dpi=90)
    plt.close(figure)


def _ci(entry):
    return f" ({entry['ci95'][0]:.3f}-{entry['ci95'][1]:.3f})" if "ci95" in entry else ""


def write_index(report, output):
    f = lambda value: "-" if value is None else f"{value:.3f}"  # noqa: E731
    predictors = report["predictors"]
    first = next(iter(predictors.values()))
    fixed = [label for label in first["f1"] if not label.startswith("peak")]
    peaks = [label for label in first["f1"] if label.startswith("peak")]
    lines = ["# ICU-100 breakdown: thresholds, and why the runs differ", "",
             f"Supports: clinicians' marks of >= {report['support_k']} of 5 from the other query groups (groups of "
             f"patients: a patient's pairs never support each other), n = "
             f"{report['n']}, mean map of {report['draws']} draws (the maps of the review panels). F1 = the review's "
             "one-to-many F1: region counts pooled over the 100 pairs, mean of the five clinicians, components > "
             f"{report['cc_cutoff']} px. 'Marks' = union of all clinicians' marks of the pair (mean "
             f"{report['marked_area']:.3f} of the image).", "",
             "Heads: " + "; ".join(f"{label} = {row['head']} of {Path(row['run_root']).name} (epoch {row['epoch']})"
                                   for label, row in report["heads"].items()), "",
             "## F1 by fixed threshold of |score|", "",
             "0.75 was tuned for arm A. 'Mean' = mean F1 over the thresholds (a threshold-free summary).", "",
             "| predictor | " + " | ".join(fixed) + " | best | mean |", "|---|" + "---|" * (len(fixed) + 2)]
    for name, row in predictors.items():
        lines.append(f"| {name} | " + " | ".join(f(row["f1"][label]) for label in fixed)
                     + f" | {f(row['f1'][row['best_fixed']])} @{row['best_fixed']} | {f(row['mean_f1_fixed'])} |")
    if peaks:
        lines += ["", "## F1 by threshold relative to each map's own peak", "",
                  "Each map is divided by its own maximum |score| before thresholding, so a head (or an image) with "
                  "weaker scores is not penalised for it. Mean peak |score| per predictor in the last column.", "",
                  "| predictor | " + " | ".join(label.removeprefix("peak ") for label in peaks) + " | mean peak |",
                  "|---|" + "---|" * (len(peaks) + 1)]
        for name, row in predictors.items():
            lines.append(f"| {name} | " + " | ".join(f(row["f1"][label]) for label in peaks)
                         + f" | {f(row['peak_mean'])} |")
    lines += ["", f"## Threshold chosen on ICU, cross-validated over the {report['groups']} query groups", "",
              "Per predictor and variant, the threshold with the best F1 on 9 groups is applied to the 10th; the "
              "cross-validated F1 pools the held-out groups, and the bootstrap (pairs) repeats the choice. Best on all "
              "pairs = picking the best column above (optimistic). 'vs arm A': paired difference with arm A choosing "
              "its own threshold the same way.", "",
              "| predictor | variant | cross-validated F1 (95% CI) | best on all pairs | chosen in the folds | vs arm A (95% CI) |",
              "|---|---|---|---|---|---|"]
    for name, row in predictors.items():
        for variant, entry in row["choice"].items():
            chosen = ", ".join(f"{label} x{count}" for label, count in
                               sorted(entry["chosen_counts"].items(), key=lambda item: -item[1]))
            versus = entry.get("vs_arm_a")
            versus = (f"{versus['difference']:+.3f} ({versus['ci95'][0]:+.3f} to {versus['ci95'][1]:+.3f})"
                      if versus else "-")
            lines.append(f"| {name} | {variant} | {entry['f1']:.3f}{_ci(entry)} | {entry['in_sample_best']} "
                         f"{entry['in_sample_f1']:.3f} | {chosen} | {versus} |")
    lines += ["", "![F1 by threshold](thresholds.png)", "", "## Scored area by fixed threshold", "",
              "Mean fraction of the image in scored regions (|score| above the threshold, components > "
              f"{report['cc_cutoff']} px).", "",
              "| predictor | " + " | ".join(fixed) + " |", "|---|" + "---|" * len(fixed)]
    for name, row in predictors.items():
        lines.append(f"| {name} | " + " | ".join(f(row["area"][label]) for label in fixed) + " |")
    lines += ["", "## Confidence, sign and location (fixed threshold 0.75)", "",
              "Inside = pixels any clinician marked; sign agreement = predicted pixels (> 0.5) inside single-sign "
              "marks with the clinicians' sign; in marks = scored pixels (> 0.75) inside any mark; F1 per sign pools "
              "the regions over the pairs.", "",
              "| predictor | mean abs score inside / outside | inside > 0.5 / > 0.75 | outside > 0.5 / > 0.75 "
              "| sign agreement | scored in marks | F1 positive / negative findings | regions / pair (+ / - total) |",
              "|---|---|---|---|---|---|---|---|"]
    for name, row in predictors.items():
        lines.append(f"| {name} | {f(row['inside_mean'])} / {f(row['outside_mean'])} "
                     f"| {f(row['inside_frac@0.5'])} / {f(row['inside_frac@0.75'])} "
                     f"| {f(row['outside_frac@0.5'])} / {f(row['outside_frac@0.75'])} | {f(row['sign_agreement'])} "
                     f"| {f(row['scored_in_marks'])} | {f(row['f1_positive_findings'])} / {f(row['f1_negative_findings'])} "
                     f"| {row['regions_per_pair']:.2f} ({row['positive_regions']} / {row['negative_regions']}) |")
    lines += ["", "![confidence](confidence.png)", ""]
    for comparison in report["comparisons"]:
        (first_name, first_label), (second_name, second_label) = comparison["predictors"]
        lines += [f"## Pairs where {first_name} (@{first_label}) and {second_name} (@{second_label}) differ most", "",
                  "Per-pair F1 (mean of the clinicians), each at its best fixed threshold.", "",
                  f"| pair | {first_name} | {second_name} | difference |", "|---|---|---|---|"]
        for pair, a, b in comparison["pairs"]:
            lines.append(f"| {pair} | {a:.2f} | {b:.2f} | {a - b:+.2f} |")
        lines.append("")
    (output / "index.md").write_text("\n".join(lines), encoding="utf-8")


def main(argv=None):
    from evaluation.evaluate_clinical import restore_prediction
    from evaluation.review_few_shot import ensemble_maps

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--heads", nargs="+", required=True, help="label=<run folder or name>:<head>")
    parser.add_argument("--runs_root", default=".")
    parser.add_argument("--clinical_root", required=True)
    parser.add_argument("--arm_a_checkpoint")
    parser.add_argument("--output", required=True)
    parser.add_argument("--support_k", type=int, default=1, help="Supports: pixels marked by >= k of 5 (1 = union)")
    parser.add_argument("--n", type=int, default=16)
    parser.add_argument("--draws", type=int, default=5)
    parser.add_argument("--groups", type=int, default=10)
    parser.add_argument("--thresholds", nargs="+", type=float,
                        default=[0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.75, 0.9])
    parser.add_argument("--relative", nargs="*", type=float, default=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
                        help="Thresholds as fractions of each map's peak |score| (empty: none)")
    parser.add_argument("--cc_cutoff", type=int, default=250)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--compare", nargs=2, action="append", metavar=("A", "B"),
                        help="Predictors whose per-pair F1 differences are listed (default: the first two heads)")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--precision", default="bf16", choices=("fp32", "bf16"))
    parser.add_argument("--chunk", type=int, default=32)
    parser.add_argument("--query_chunk", type=int, default=4)
    parser.add_argument("--cache_pairs", type=int, default=1200)
    parser.add_argument("--seed", type=int, default=20261127)
    args = parser.parse_args(argv)
    args.training_free, args.finetune_steps = False, 0
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    specs = parse_heads(args.heads, args.runs_root)
    heads, config, provenance = load_heads(specs, args.device)
    extractor = evaluate_few_shot.make_extractor(config, args)
    predictors, extra = evaluate_few_shot.predictors_for(heads, args, config, args.device)
    source = few_shot_eval.ICUPairSource(args.clinical_root, config["rotation_k"], config["flip_horizontal"],
                                         args.support_k)
    pairs = sorted(source.cases)
    pool = [key for key in pairs if source.nonempty(key, "consensus")]
    manifest = few_shot_manifests.icu_manifest(pairs, pool, patients=icu_patients(source.cases),
                                               n_values=(args.n,), draws=args.draws, groups=args.groups, seed=args.seed)
    group_of = {key: entry["group"] for entry in manifest["entries"] for key in entry["queries"]}
    maps = ensemble_maps(manifest, source, extractor, predictors, args.n, args.query_chunk)
    rows, samples, marked = defaultdict(dict), {}, []
    rng = np.random.default_rng(0)
    for index, key in enumerate(pairs):
        loaded = source.load(key)
        annotations = [loaded["annotations"][reader] for reader in source.readers]
        union = np.any([masks[0] | masks[1] for masks in annotations], 0)
        marked.append(float(union.mean()))
        for name, by_key in maps.items():
            native = restore_prediction(by_key[key][0], loaded["shape"], source.rotation_k, source.flip)
            rows[name][key] = pair_stats(native, annotations, args.thresholds, args.relative, args.cc_cutoff)
            pick = rng.random(native.shape) < 0.002  # a 0.2% pixel sample for the confidence histogram
            inside, outside = samples.setdefault(name, ([], []))
            inside.append(np.abs(native[pick & union]))
            outside.append(np.abs(native[pick & ~union]))
        if (index + 1) % 10 == 0:
            print(f"[icu_breakdown] scored {index + 1}/{len(pairs)} pairs", flush=True)
    group = [group_of[key] for key in pairs]
    readers = list(range(len(source.readers)))
    weights = None
    if args.bootstrap:
        draws = np.random.default_rng(args.seed).integers(0, len(pairs), size=(args.bootstrap, len(pairs)))
        weights = np.stack([np.bincount(sample, minlength=len(pairs)) for sample in draws]).astype(np.float64)
    summary = {}
    for name, by_key in rows.items():
        ordered = [by_key[key] for key in pairs]
        summary[name] = aggregate(ordered)
        summary[name]["choice"] = threshold_choice(ordered, group, readers, weights)
    if ARM_A in summary and weights is not None:
        for name, row in summary.items():
            for variant, entry in row["choice"].items():
                reference = summary[ARM_A]["choice"].get(variant)
                if name != ARM_A and reference is not None:
                    difference = entry["samples"] - reference["samples"]
                    entry["vs_arm_a"] = dict(difference=entry["f1"] - reference["f1"],
                                             ci95=[float(np.quantile(difference, .025)),
                                                   float(np.quantile(difference, .975))])
    for row in summary.values():
        for entry in row["choice"].values():
            entry.pop("samples", None)
    requested = (args.compare or [[specs[0][0], specs[1][0]]]) if len(specs) > 1 or args.compare else []
    comparisons = []
    for first, second in requested:
        first_label, second_label = summary[first]["best_fixed"], summary[second]["best_fixed"]
        differences = sorted(((key, rows[first][key]["f1"][first_label], rows[second][key]["f1"][second_label])
                              for key in pairs), key=lambda item: item[2] - item[1])
        shown = differences[:10] + [item for item in differences[-10:] if item not in differences[:10]]
        comparisons.append(dict(predictors=[[first, first_label], [second, second_label]], pairs=shown))
    report = dict(heads=provenance, extra=extra, support_k=args.support_k, n=args.n, draws=args.draws,
                  groups=args.groups, cc_cutoff=args.cc_cutoff, pairs=len(pairs), support_pool=len(pool),
                  marked_area=float(np.mean(marked)), predictors=summary, comparisons=comparisons,
                  per_pair={name: {key: dict(f1=row["f1"], area=row["area"], peak=row["peak"],
                                             regions=row["regions"], group=group_of[key])
                                   for key, row in by_key.items()} for name, by_key in rows.items()})
    threshold_figure(report, output / "thresholds.png")
    confidence_figure({name: (np.concatenate(inside), np.concatenate(outside))
                       for name, (inside, outside) in samples.items()}, output / "confidence.png")
    (output / "summary.json").write_text(json.dumps(report, indent=1, default=float) + "\n", encoding="utf-8")
    write_index(report, output)
    print(f"[icu_breakdown] {output / 'index.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
