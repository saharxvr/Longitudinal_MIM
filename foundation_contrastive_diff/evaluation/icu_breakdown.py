"""Why does one few-shot run score lower on ICU-100 than another? Heads of several runs side by side (plus arm A),
at one support setting (default: union supports, >= 1 of 5 clinicians, n = 16; the draw-ensemble maps of the
review panels), per predictor:

  - F1 (one-to-many, mean of the five clinicians) at several score thresholds (components > 250 px);
  - predicted area: |score| above each threshold, and the scored regions (> 0.75, components > 250 px);
  - confidence where the clinicians marked a change (union of their marks): mean |score| and the fraction of
    marked pixels above 0.5 / 0.75, next to the same outside the marks;
  - sign: of the predicted pixels (> 0.5) inside the marks, the fraction with the clinicians' sign (pixels marked
    with both signs are skipped);
  - precision proxy: the fraction of scored pixels (> 0.75) inside any clinician's mark;
  - F1 per sign (regions pooled over the pairs): positive findings vs negative findings;
and the pairs where two predictors differ most (to open their review panels).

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

READERS = 5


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


def pair_stats(native, annotations, thresholds=(0.3, 0.5, 0.75), cc_cutoff=250, primary=0.75):
    """native: signed map in the annotation geometry; annotations: [(positive, negative) per reader]."""
    positive = np.any([masks[0] for masks in annotations], 0)
    negative = np.any([masks[1] for masks in annotations], 0)
    marked = positive | negative
    single = marked & ~(positive & negative)
    target = np.where(positive, 1, -1)
    magnitude = np.abs(native)
    row = dict(marked_area=float(marked.mean()))
    for threshold in thresholds:
        terms, _ = few_shot_eval.icu_terms(native, list(annotations), threshold, cc_cutoff)
        row[f"f1@{threshold:g}"] = float(few_shot_eval.vector_scores(terms.sum(1))["one_to_many"].mean())
        row[f"area@{threshold:g}"] = float((magnitude > threshold).mean())
    terms, scored_area = few_shot_eval.icu_terms(native, list(annotations), primary, cc_cutoff)
    row.update(scored_area=scored_area, regions=int(terms[0, :, 0].sum()), sign_terms=terms.tolist())
    row["inside_mean"] = float(magnitude[marked].mean()) if marked.any() else None
    row["outside_mean"] = float(magnitude[~marked].mean())
    for threshold in (0.5, primary):
        row[f"inside_frac@{threshold:g}"] = float((magnitude[marked] > threshold).mean()) if marked.any() else None
        row[f"outside_frac@{threshold:g}"] = float((magnitude[~marked] > threshold).mean())
    predicted = single & (magnitude > 0.5)
    row["sign_pixels"] = int(predicted.sum())
    row["sign_agree_pixels"] = int((predicted & (np.sign(native) == target)).sum())
    scored = magnitude > primary
    row["scored_pixels"], row["scored_in_marks"] = int(scored.sum()), int((scored & marked).sum())
    return row


def aggregate(rows, thresholds, primary=0.75):
    mean = lambda key: float(np.mean([row[key] for row in rows if row[key] is not None]))  # noqa: E731
    ratio = lambda num, den: (sum(row[num] for row in rows) / max(1, sum(row[den] for row in rows)))  # noqa: E731
    terms = np.sum([np.array(row["sign_terms"]) for row in rows], 0)  # [readers, signs, 6] pooled over pairs
    per_sign = few_shot_eval.vector_scores(terms)["one_to_many"].mean(0)
    out = {f"f1@{threshold:g}": mean(f"f1@{threshold:g}") for threshold in thresholds}
    out.update({f"area@{threshold:g}": mean(f"area@{threshold:g}") for threshold in thresholds})
    out.update(scored_area=mean("scored_area"), regions_per_pair=mean("regions"),
               positive_regions=int(terms[0, 0, 0]), negative_regions=int(terms[0, 1, 0]),
               f1_positive_findings=float(per_sign[0]), f1_negative_findings=float(per_sign[1]),
               inside_mean=mean("inside_mean"), outside_mean=mean("outside_mean"),
               sign_agreement=ratio("sign_agree_pixels", "sign_pixels"),
               scored_in_marks=ratio("scored_in_marks", "scored_pixels"))
    for threshold in (0.5, primary):
        out[f"inside_frac@{threshold:g}"] = mean(f"inside_frac@{threshold:g}")
        out[f"outside_frac@{threshold:g}"] = mean(f"outside_frac@{threshold:g}")
    return out


def confidence_figure(samples, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(10, 5))
    bins = np.linspace(0, 1, 41)
    for index, (name, (inside, outside)) in enumerate(samples.items()):
        color = plt.get_cmap("tab10")(index % 10)
        for values, style, where in ((inside, "-", "inside marks"), (outside, ":", "outside")):
            if len(values):
                density, edges = np.histogram(values, bins=bins, density=True)
                axis.plot((edges[1:] + edges[:-1]) / 2, density, style, color=color, label=f"{name} ({where})")
    axis.set_yscale("log")
    axis.set_xlabel("|score|")
    axis.set_ylabel("density (log)")
    axis.axvline(0.75, color="gray", linewidth=0.8)
    axis.set_title("|score| inside the clinicians' marks (solid) and outside (dotted); scoring threshold 0.75")
    axis.legend(fontsize=6, ncol=2)
    figure.tight_layout()
    figure.savefig(path, dpi=90)
    plt.close(figure)


def write_index(report, output):
    f = lambda value: "-" if value is None else f"{value:.3f}"  # noqa: E731
    thresholds = report["thresholds"]
    lines = ["# ICU-100 breakdown: why the runs differ", "",
             f"Supports: clinicians' marks of >= {report['support_k']} of 5 from the other query groups, n = "
             f"{report['n']}, mean map of {report['draws']} draws (the maps of the review panels). F1 = one-to-many, "
             "mean of the five clinicians, components > 250 px. 'Marks' = union of all clinicians' marks of the pair.",
             "", "Heads: " + "; ".join(f"{label} = {row['head']} of {Path(row['run_root']).name} (epoch {row['epoch']})"
                                       for label, row in report["heads"].items()), "",
             "## F1 and predicted area by score threshold", "",
             "| predictor | " + " | ".join(f"F1 @{t:g}" for t in thresholds) + " | "
             + " | ".join(f"area @{t:g}" for t in thresholds) + " | scored area | regions / pair |",
             "|---|" + "---|" * (2 * len(thresholds) + 2)]
    for name, row in report["predictors"].items():
        lines.append(f"| {name} | " + " | ".join(f(row[f"f1@{t:g}"]) for t in thresholds) + " | "
                     + " | ".join(f(row[f"area@{t:g}"]) for t in thresholds)
                     + f" | {f(row['scored_area'])} | {row['regions_per_pair']:.2f} |")
    lines += ["", "## Confidence, sign and location", "",
              "Inside = pixels any clinician marked; sign agreement = predicted pixels (> 0.5) inside single-sign "
              "marks with the clinicians' sign; in marks = scored pixels (> 0.75) inside any mark. F1 per sign pools "
              "the regions over the pairs.", "",
              "| predictor | mean abs score inside / outside | inside > 0.5 / > 0.75 | outside > 0.5 / > 0.75 "
              "| sign agreement | scored in marks | F1 positive / negative findings | predicted regions + / - |",
              "|---|---|---|---|---|---|---|---|"]
    for name, row in report["predictors"].items():
        lines.append(f"| {name} | {f(row['inside_mean'])} / {f(row['outside_mean'])} "
                     f"| {f(row['inside_frac@0.5'])} / {f(row['inside_frac@0.75'])} "
                     f"| {f(row['outside_frac@0.5'])} / {f(row['outside_frac@0.75'])} | {f(row['sign_agreement'])} "
                     f"| {f(row['scored_in_marks'])} | {f(row['f1_positive_findings'])} / {f(row['f1_negative_findings'])} "
                     f"| {row['positive_regions']} / {row['negative_regions']} |")
    lines += ["", f"Mean marked area per pair: {report['marked_area']:.3f} of the image.", "",
              "![confidence](confidence.png)", ""]
    for comparison in report["comparisons"]:
        first, second = comparison["predictors"]
        lines += [f"## Pairs where {first} and {second} differ most (F1 at 0.75)", "",
                  f"| pair | {first} | {second} | difference |", "|---|---|---|---|"]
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
    parser.add_argument("--thresholds", nargs="+", type=float, default=[0.3, 0.5, 0.75])
    parser.add_argument("--cc_cutoff", type=int, default=250)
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
    thresholds = sorted(set(args.thresholds) | {0.75})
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
    manifest = few_shot_manifests.icu_manifest(pairs, pool, n_values=(args.n,), draws=args.draws, groups=args.groups,
                                               seed=args.seed)
    maps = ensemble_maps(manifest, source, extractor, predictors, args.n, args.query_chunk)
    rows, samples, marked = defaultdict(dict), {}, []
    rng = np.random.default_rng(0)
    for key in pairs:
        loaded = source.load(key)
        annotations = [loaded["annotations"][reader] for reader in source.readers]
        union = np.any([masks[0] | masks[1] for masks in annotations], 0)
        marked.append(float(union.mean()))
        for name, by_key in maps.items():
            native = restore_prediction(by_key[key][0], loaded["shape"], source.rotation_k, source.flip)
            rows[name][key] = pair_stats(native, annotations, thresholds, args.cc_cutoff)
            pick = rng.random(native.shape) < 0.002  # a 0.2% pixel sample for the confidence histogram
            inside, outside = samples.setdefault(name, ([], []))
            inside.append(np.abs(native[pick & union]))
            outside.append(np.abs(native[pick & ~union]))
    pairs_to_compare = (args.compare or [[specs[0][0], specs[1][0]]]) if len(specs) > 1 or args.compare else []
    comparisons = [tuple(pair) for pair in pairs_to_compare]
    report = dict(heads=provenance, extra=extra, support_k=args.support_k, n=args.n, draws=args.draws,
                  thresholds=thresholds, pairs=len(pairs), support_pool=len(pool), marked_area=float(np.mean(marked)),
                  predictors={name: aggregate(list(by_key.values()), thresholds) for name, by_key in rows.items()},
                  comparisons=[], per_pair={name: {key: {k: v for k, v in row.items() if k != "sign_terms"}
                                                   for key, row in by_key.items()} for name, by_key in rows.items()})
    for first, second in comparisons:
        differences = sorted(((key, rows[first][key]["f1@0.75"], rows[second][key]["f1@0.75"]) for key in pairs),
                             key=lambda item: item[2] - item[1])
        shown = differences[:10] + [item for item in differences[-10:] if item not in differences[:10]]
        report["comparisons"].append(dict(predictors=[first, second], pairs=shown))
    confidence_figure({name: (np.concatenate(inside), np.concatenate(outside))
                       for name, (inside, outside) in samples.items()}, output / "confidence.png")
    (output / "summary.json").write_text(json.dumps(report, indent=1, default=float) + "\n", encoding="utf-8")
    write_index(report, output)
    print(f"[icu_breakdown] {output / 'index.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
