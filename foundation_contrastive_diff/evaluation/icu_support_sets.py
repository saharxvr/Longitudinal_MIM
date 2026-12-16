"""ICU random support-set study: how much one query's result depends on which random supports it gets, and whether
the better support sets resemble the query by the retrieval rule (FEW_SHOT_DIFF_PLAN.md section 6).

Per query (all 100 ICU pairs) and support size n, `--sets` random support sets (default 20) are drawn from the pairs
of the other patient groups (union labels, the rule of every ICU study), and each (query, set) is scored on its own:

    per-pair region F1   one-to-many F1 per clinician on that pair (no regions on either side: 1), mean of clinicians
    per-pair pixel Dice  signed Dice per clinician, mean of clinicians
    scored area          share of the image above the threshold
at each head's fixed threshold (`--fixed name=value`, chosen on synthetic validation), so map area cannot be traded
for F1 by a threshold choice. Every set is described by:

    combined     mean similarity of its supports to the query under the retrieval rule (frozen RAD-DINO CLS difference
                 + current-image CLS + patch-difference map, each standardized over the query's candidates)
    change / image / where   the three cues separately (mean cosine)
    label_match  mean signed soft Dice of the supports' labels with the query's own labels (uses the answer; tells
                 what kind of similarity would help)
    label_area   mean marked share of the supports' labels
    sign_gap     |share of positive label area among the supports - the query's own share|
    redundancy   mean combined similarity between the set's supports (n > 1; low = diverse)

Reported per head and n: spread over the sets (per-query SD and range, best and worst of the sets, share of the
per-pair variance that is within queries), and, within each query, Spearman correlation of the set's score with
each feature (mean over queries, 95% CI resampling patients), the feature gap between each query's best and worst
quarter of sets, and a within-query regression of F1 on combined, label_match, label_area and sign_gap.

    python -m evaluation.icu_support_sets --runs_root RUNS --clinical_root CLIN \
        --heads r7_fsdiff=run_few_shot_6_9_12_run7_wide_empty:fsdiff ... --fixed r7_fsdiff=0.1 ... --output OUT
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from evaluation import evaluate_few_shot, few_shot_eval, few_shot_manifests
from evaluation.evaluate_clinical import icu_patients
from evaluation.icu_breakdown import load_heads, parse_heads
from evaluation.icu_support_kinds import REFERENCE_KIND, Scorer, _f, assemble, load_kind, run_kind, save_kind
from evaluation.icu_support_retrieval import frozen_descriptors, label_grids, signed_overlap, standardized
from evaluation.icu_support_study import SupportModes

THRESHOLDS = (0.05, 0.1, 0.2, 0.3, 0.5, 0.75)
FEATURES = ("combined", "change", "image", "where", "label_match", "label_area", "sign_gap", "redundancy")
REGRESSORS = ("combined", "label_match", "label_area", "sign_gap")


# ---------------------------------------------------------------------------- sets and features
def random_sets(pairs, allowed, group_of, n_values, sets, seed):
    """One manifest entry per (query, n, set): n distinct random candidates of the other patient groups."""
    entries = []
    for row, key in enumerate(pairs):
        candidates = np.flatnonzero(allowed[row])
        for n in n_values:
            if n > len(candidates):
                raise ValueError(f"{key}: only {len(candidates)} candidates for n = {n}")
            for draw in range(sets):
                rng = np.random.default_rng([seed, row, n, draw])
                chosen = np.sort(rng.choice(candidates, n, replace=False))
                entries.append(dict(n=int(n), draw=draw, group=int(group_of[key]), queries=[key],
                                    support=[pairs[index] for index in chosen]))
    manifest = dict(meta=dict(kind="icu_support_sets", n_values=list(n_values), sets=sets), entries=entries)
    manifest["meta"]["sha256"] = few_shot_manifests.manifest_hash(manifest)
    return manifest


def set_features(manifest, pairs, descriptors, allowed, labels, sets):
    """{n: {feature: [sets, pairs]}} for every random set of the manifest."""
    position = {key: index for index, key in enumerate(pairs)}
    cosine = {cue: descriptors[cue] @ descriptors[cue].T for cue in ("change", "image", "where")}
    combined = sum(standardized(cosine[cue], allowed) for cue in cosine)
    redundancy = 0.0
    for cue in cosine:
        off = cosine[cue][~np.eye(len(pairs), dtype=bool)]
        redundancy = redundancy + (cosine[cue] - off.mean()) / (off.std() + 1e-8)
    overlap = signed_overlap(labels, labels)
    area = labels.max(1).reshape(len(pairs), -1).mean(1)
    signs = labels.reshape(len(pairs), 2, -1).sum(-1)
    positive = signs[:, 0] / np.maximum(signs.sum(1), 1e-8)
    output = defaultdict(lambda: {name: np.full((sets, len(pairs)), np.nan) for name in FEATURES})
    for entry in manifest["entries"]:
        query = position[entry["queries"][0]]
        chosen = [position[key] for key in entry["support"]]
        values = output[entry["n"]]
        cell = (entry["draw"], query)
        values["combined"][cell] = combined[query, chosen].mean()
        for cue in cosine:
            values[cue][cell] = cosine[cue][query, chosen].mean()
        values["label_match"][cell] = overlap[query, chosen].mean()
        values["label_area"][cell] = area[chosen].mean()
        support_signs = signs[chosen].sum(0)
        values["sign_gap"][cell] = abs(support_signs[0] / max(support_signs.sum(), 1e-8) - positive[query])
        if len(chosen) > 1:
            block = redundancy[np.ix_(chosen, chosen)]
            values["redundancy"][cell] = block[~np.eye(len(chosen), dtype=bool)].mean()
    return dict(output)


# ---------------------------------------------------------------------------- per-pair scores
def per_pair_scores(slot, index):
    """[sets, pairs] per-pair F1, pixel Dice and scored area at threshold `index` from the scorer's terms."""
    terms = slot["terms"][:, :, index].astype(np.float64)  # [sets, pairs, readers, 4]
    predicted, reference, matched_predicted, matched_reference = np.moveaxis(terms, -1, 0)
    total = predicted + reference
    f1 = np.where(total > 0, (matched_predicted + matched_reference) / np.maximum(total, 1), 1.0).mean(-1)
    pixels = slot["pixels"][:, :, index].astype(np.float64)
    agree, scored, marked = np.moveaxis(pixels, -1, 0)
    denominator = scored + marked
    dice = np.where(denominator > 0, 2 * agree / np.maximum(denominator, 1), 1.0).mean(-1)
    return dict(f1=f1, dice=dice, area=slot["area"][:, :, index].astype(np.float64))


def pooled_f1_per_set(slot, index):
    """One random set per query (set k for every query): the 100-pair pooled F1 of each k, as in the ICU studies."""
    counts = slot["terms"][:, :, index].astype(np.float64).sum(1)  # [sets, readers, 4]
    predicted, reference, matched_predicted, matched_reference = np.moveaxis(counts, -1, 0)
    total = predicted + reference
    return np.where(total > 0, (matched_predicted + matched_reference) / np.maximum(total, 1), 1.0).mean(-1)


# ---------------------------------------------------------------------------- statistics
def patient_resamples(pairs, patients, count, seed):
    """[count] lists of pair indices: patients drawn with replacement, all pairs of a drawn patient kept."""
    members = defaultdict(list)
    for index, key in enumerate(pairs):
        members[patients[key]].append(index)
    groups = list(members.values())
    rng = np.random.default_rng(seed)
    return [np.concatenate([groups[pick] for pick in rng.integers(0, len(groups), len(groups))]) for _ in range(count)]


def _mean_ci(values, resamples):
    """Mean over pairs (NaN skipped) and its 95% CI over the patient resamples."""
    values = np.asarray(values, np.float64)
    point = float(np.nanmean(values)) if np.isfinite(values).any() else None
    if point is None or not resamples:
        return dict(mean=point)
    means = [np.nanmean(values[indices]) for indices in resamples if np.isfinite(values[indices]).any()]
    return dict(mean=point, ci95=[float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))])


def within_query_spearman(score, feature):
    """Per query: Spearman correlation of the set's score with the feature over its sets (NaN if either is constant)."""
    output = np.full(score.shape[1], np.nan)
    for query in range(score.shape[1]):
        x, y = feature[:, query], score[:, query]
        keep = np.isfinite(x) & np.isfinite(y)
        if keep.sum() >= 3 and np.ptp(x[keep]) > 0 and np.ptp(y[keep]) > 0:
            output[query] = np.corrcoef(rankdata(x[keep]), rankdata(y[keep]))[0, 1]
    return output


def quarter_gap(score, feature):
    """Per query: mean feature of the best quarter of sets minus the worst quarter (ranked by score; NaN if the
    score is constant)."""
    sets = score.shape[0]
    size = max(1, sets // 4)
    output = np.full(score.shape[1], np.nan)
    for query in range(score.shape[1]):
        if np.ptp(score[:, query]) == 0 or not np.isfinite(feature[:, query]).all():
            continue
        order = np.argsort(score[:, query], kind="stable")
        output[query] = feature[order[-size:], query].mean() - feature[order[:size], query].mean()
    return output


def within_regression(score, features, names, resamples):
    """Pooled OLS of within-query-centred score on within-query-standardized features: coefficient per feature
    (F1 change per within-query SD of the feature), 95% CI over the patient resamples."""
    def centred(values):
        values = values - values.mean(0, keepdims=True)
        spread = values.std(0, keepdims=True)
        return np.where(spread > 0, values / np.where(spread > 0, spread, 1), 0.0)

    y = score - score.mean(0, keepdims=True)
    columns = [centred(features[name]) for name in names]

    def fit(indices):
        design = np.stack([column[:, indices].ravel() for column in columns], 1)
        target = y[:, indices].ravel()
        return np.linalg.lstsq(design, target, rcond=None)[0]

    point = fit(np.arange(score.shape[1]))
    result = {name: dict(coefficient=float(value)) for name, value in zip(names, point)}
    if resamples:
        boot = np.array([fit(indices) for indices in resamples])
        for column, name in enumerate(names):
            result[name]["ci95"] = [float(np.quantile(boot[:, column], 0.025)),
                                    float(np.quantile(boot[:, column], 0.975))]
    return result


def analyse(scores, features, pooled, resamples):
    f1, dice, area = scores["f1"], scores["dice"], scores["area"]
    total = np.var(f1)
    spread = dict(
        mean_f1=float(f1.mean()), best_of_sets=float(f1.max(0).mean()), worst_of_sets=float(f1.min(0).mean()),
        per_query_sd=_mean_ci(f1.std(0, ddof=1), resamples), per_query_range=_mean_ci(np.ptp(f1, 0), resamples),
        share_range_at_least_half=float((np.ptp(f1, 0) >= 0.5).mean()),
        share_constant=float((np.ptp(f1, 0) == 0).mean()),
        within_query_variance_share=float(f1.var(0).mean() / total) if total > 0 else None,
        pooled_f1_over_sets=dict(mean=float(pooled.mean()), sd=float(pooled.std(ddof=1)),
                                 min=float(pooled.min()), max=float(pooled.max())),
        mean_dice=float(dice.mean()), mean_area=float(area.mean()))
    correlations = {}
    for metric, score in (("f1", f1), ("dice", dice), ("area", area)):
        correlations[metric] = {}
        for name in FEATURES:
            rho = within_query_spearman(score, features[name])
            gap = quarter_gap(score, features[name])
            correlations[metric][name] = dict(rho=_mean_ci(rho, resamples), queries=int(np.isfinite(rho).sum()),
                                              best_minus_worst_quarter=_mean_ci(gap, resamples))
    regression = within_regression(f1, features, REGRESSORS, resamples)
    return dict(spread=spread, correlations=correlations, regression=regression)


# ---------------------------------------------------------------------------- the study
def study(source, extractor, predictors, fixed, scorer, n_values=(1, 4, 16), sets=20, groups=10,
          thresholds=THRESHOLDS, bootstrap=1000, seed=20261127, query_chunk=8, work_dir=None, heads_meta=None):
    supported = {name: predictor for name, predictor in predictors.items() if predictor.uses_support}
    missing = sorted(set(supported) - set(fixed))
    if missing:
        raise ValueError(f"--fixed needs a synthetic-validation threshold for every head; missing {missing}")
    grid = sorted(set(map(float, thresholds)) | {float(fixed[name]) for name in supported})
    index_of = {name: int(np.argmin(np.abs(np.array(grid) - fixed[name]))) for name in supported}
    pairs = sorted(source.cases)
    patients = icu_patients(source.cases) or {key: key for key in pairs}
    pool = [key for key in pairs if source.nonempty(key, REFERENCE_KIND)]
    base = few_shot_manifests.icu_manifest(pairs, pool, patients=patients, n_values=(1,), draws=1, groups=groups,
                                           seed=seed)
    group_of = {key: entry["group"] for entry in base["entries"] for key in entry["queries"]}
    in_pool = np.array([key in set(pool) for key in pairs])
    group_array = np.array([group_of[key] for key in pairs])
    allowed = (group_array[:, None] != group_array[None]) & in_pool[None]
    manifest = random_sets(pairs, allowed, group_of, n_values, sets, seed)

    def loader(key):
        return source.item(key, REFERENCE_KIND)

    labels = label_grids(source, pairs)
    features = set_features(manifest, pairs, frozen_descriptors(extractor, pairs, loader), allowed, labels, sets)
    meta = dict(heads=heads_meta or {}, thresholds=grid, pairs=pairs, labels=REFERENCE_KIND,
                manifest_sha256=manifest["meta"]["sha256"], predictors=sorted(supported))
    results = load_kind(work_dir, "support_sets", meta) if work_dir else None
    if results is None:
        print(f"[support sets] {len(manifest['entries'])} (query, n, set) entries x {len(supported)} heads", flush=True)
        results = assemble(run_kind(manifest, source, extractor, supported, REFERENCE_KIND, scorer, query_chunk),
                           pairs, sets)
        if work_dir:
            save_kind(work_dir, "support_sets", meta, results)
    resamples = patient_resamples(pairs, patients, bootstrap, seed) if bootstrap else []
    report = dict(pairs=len(pairs), patients=len(set(patients.values())), n_values=list(n_values), sets=sets,
                  groups=groups, grid=[f"{value:g}" for value in grid], bootstrap=bootstrap,
                  fixed_thresholds={name: grid[index_of[name]] for name in supported}, heads={}, examples={})
    for name in supported:
        report["heads"][name] = {}
        for n in n_values:
            slot = results[name][n]
            scores = per_pair_scores(slot, index_of[name])
            report["heads"][name][f"n{n}"] = analyse(scores, features[n], pooled_f1_per_set(slot, index_of[name]),
                                                     resamples)
            report["heads"][name][f"n{n}"]["by_threshold_mean_f1"] = {
                f"{value:g}": float(per_pair_scores(slot, index)["f1"].mean()) for index, value in enumerate(grid)}
            spread = np.ptp(scores["f1"], 0)
            widest = np.argsort(-spread, kind="stable")[:5]
            report["examples"].setdefault(name, {})[f"n{n}"] = [
                dict(query=pairs[q], f1_range=[float(scores["f1"][:, q].min()), float(scores["f1"][:, q].max())],
                     best_set=manifest_supports(manifest, pairs[q], n, int(scores["f1"][:, q].argmax())),
                     worst_set=manifest_supports(manifest, pairs[q], n, int(scores["f1"][:, q].argmin())))
                for q in widest]
    return report


def manifest_supports(manifest, query, n, draw):
    for entry in manifest["entries"]:
        if entry["queries"][0] == query and entry["n"] == n and entry["draw"] == draw:
            return entry["support"]
    return None


# ---------------------------------------------------------------------------- outputs
def _ci_text(item, digits=3):
    """Correlations and gaps signed (digits 3), spreads unsigned (digits 2)."""
    if not item or item.get("mean") is None:
        return "-"
    form = f"+.{digits}f" if digits == 3 else f".{digits}f"
    text = format(item["mean"], form)
    return text + (f" ({format(item['ci95'][0], form)} to {format(item['ci95'][1], form)})" if "ci95" in item else "")


def figures(report, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    heads, sizes = list(report["heads"]), [f"n{n}" for n in report["n_values"]]
    figure, axes = plt.subplots(len(heads), len(sizes), figsize=(4.6 * len(sizes), 3.2 * len(heads)), squeeze=False)
    for row, head in enumerate(heads):
        for column, size in enumerate(sizes):
            axis = axes[row][column]
            rho = report["heads"][head][size]["correlations"]["f1"]
            names = [name for name in FEATURES if rho[name]["rho"].get("mean") is not None]
            means = [rho[name]["rho"]["mean"] for name in names]
            errors = np.array([[m - rho[name]["rho"]["ci95"][0], rho[name]["rho"]["ci95"][1] - m]
                               if "ci95" in rho[name]["rho"] else [0, 0] for name, m in zip(names, means)]).T
            axis.bar(range(len(names)), means, yerr=errors if len(names) else None, capsize=2,
                     color=["C1" if name == "combined" else "C0" for name in names])
            axis.axhline(0, color="gray", linewidth=0.8)
            axis.set_xticks(range(len(names)))
            axis.set_xticklabels(names, rotation=40, ha="right", fontsize=7)
            axis.set_title(f"{head} {size}: within-query Spearman with F1", fontsize=8)
    figure.tight_layout()
    figure.savefig(output / "correlations.png", dpi=110)
    plt.close(figure)


def write_index(report, output, provenance):
    sizes = [f"n{n}" for n in report["n_values"]]
    lines = ["# ICU random support sets: spread per query, and what the better sets share", "",
             f"Setting: queries = all {report['pairs']} ICU pairs ({report['patients']} patients); per query and n, "
             f"{report['sets']} random support sets from the pairs of the other patient groups ({report['groups']} "
             "groups); support labels = union of the clinicians. Each (query, set) scored on its own at the head's "
             "fixed threshold (" + ", ".join(f"{name} {value:g}" for name, value in report["fixed_thresholds"].items())
             + ", chosen on synthetic validation): per-pair region F1 (components > 250 px, one-to-many, mean of the "
             "clinicians; no regions on either side = 1), per-pair signed pixel Dice, scored area. 95% CIs resample "
             f"patients ({report['bootstrap']}).", "",
             "Heads: " + "; ".join(f"{label} = {Path(row.get('run_root', '')).name}:{row.get('head', '')} "
                                   f"(epoch {row.get('epoch')})" for label, row in provenance.items()), "",
             "## How much the result depends on the random support set", "",
             "| head | n | mean F1 | worst / best of the sets (per-query mean) | per-query SD | per-query range | "
             "queries with range >= 0.5 | same F1 for every set | within-query share of variance | "
             "F1 pooled over all pairs, one set per query: mean over the sets (SD; min-max) | mean Dice | mean area |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for head, by_n in report["heads"].items():
        for size in sizes:
            s = by_n[size]["spread"]
            pooled = s["pooled_f1_over_sets"]
            lines.append(
                f"| {head} | {size[1:]} | {s['mean_f1']:.3f} | {s['worst_of_sets']:.3f} / {s['best_of_sets']:.3f} | "
                f"{_ci_text(s['per_query_sd'], 2)} | {_ci_text(s['per_query_range'], 2)} | "
                f"{100 * s['share_range_at_least_half']:.0f}% | {100 * s['share_constant']:.0f}% | "
                f"{_f(s['within_query_variance_share'])} | {pooled['mean']:.3f} ({pooled['sd']:.3f}; "
                f"{pooled['min']:.3f}-{pooled['max']:.3f}) | {s['mean_dice']:.3f} | {100 * s['mean_area']:.1f}% |")
    lines += ["", "## Do the better sets resemble the query?", "",
              "Within each query, Spearman correlation over its sets between the set's per-pair F1 and the feature "
              "(mean over the queries whose F1 varies; 95% CI). Positive = sets with more of the feature score "
              "higher. combined is the retrieval rule; label_match uses the query's own labels (not available at "
              "test time).", ""]
    for head, by_n in report["heads"].items():
        lines += [f"### {head}", "", "| feature | " + " | ".join(f"rho {size}" for size in sizes) + " | " +
                  " | ".join(f"best - worst quarter {size}" for size in sizes) + " |",
                  "|---|" + "---|" * (2 * len(sizes))]
        for name in FEATURES:
            rho = [by_n[size]["correlations"]["f1"][name] for size in sizes]
            lines.append(f"| {name} | " + " | ".join(_ci_text(item["rho"]) for item in rho) + " | " + " | ".join(
                _ci_text(item["best_minus_worst_quarter"]) for item in rho) + " |")
        lines += ["", "Within-query regression of F1 on standardized features (F1 change per within-query SD):", "",
                  "| feature | " + " | ".join(sizes) + " |", "|---|" + "---|" * len(sizes)]
        for name in REGRESSORS:
            cells = []
            for size in sizes:
                item = by_n[size]["regression"][name]
                cells.append(f"{item['coefficient']:+.3f}" + (f" ({item['ci95'][0]:+.3f} to {item['ci95'][1]:+.3f})"
                                                              if "ci95" in item else ""))
            lines.append(f"| {name} | " + " | ".join(cells) + " |")
        lines += ["", "Same correlations with pixel Dice and with scored area (rho, mean over queries):", "",
                  "| feature | " + " | ".join(f"Dice {size}" for size in sizes) + " | " + " | ".join(
                      f"area {size}" for size in sizes) + " |", "|---|" + "---|" * (2 * len(sizes))]
        for name in FEATURES:
            lines.append(f"| {name} | " + " | ".join(
                _ci_text(by_n[size]["correlations"]["dice"][name]["rho"]) for size in sizes) + " | " + " | ".join(
                _ci_text(by_n[size]["correlations"]["area"][name]["rho"]) for size in sizes) + " |")
        lines.append("")
    lines += ["![Within-query correlations](correlations.png)", ""]
    (output / "index.md").write_text("\n".join(lines), encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--heads", nargs="+", required=True, help="label=<run folder or name>:<head>")
    parser.add_argument("--runs_root", default=".")
    parser.add_argument("--clinical_root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--fixed", nargs="+", required=True, help="head=threshold (chosen on synthetic validation)")
    parser.add_argument("--n_values", nargs="+", type=int, default=[1, 4, 16])
    parser.add_argument("--sets", type=int, default=20, help="Random support sets per query and n")
    parser.add_argument("--groups", type=int, default=10)
    parser.add_argument("--thresholds", nargs="+", type=float, default=list(THRESHOLDS))
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=16, help="Scoring processes (0: score in this process)")
    parser.add_argument("--work_dir", help="Keeps the scored sets; a rerun resumes there")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--precision", default="bf16", choices=("fp32", "bf16"))
    parser.add_argument("--chunk", type=int, default=32)
    parser.add_argument("--query_chunk", type=int, default=8)
    parser.add_argument("--cache_pairs", type=int, default=1200)
    parser.add_argument("--seed", type=int, default=20261127)
    args = parser.parse_args(argv)
    args.training_free, args.finetune_steps, args.arm_a_checkpoint = False, 0, None
    fixed = {}
    for item in args.fixed:
        name, _, value = item.partition("=")
        fixed[name] = float(value)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    specs = parse_heads(args.heads, args.runs_root)
    heads, config, provenance = load_heads(specs, args.device)
    extractor = evaluate_few_shot.make_extractor(config, args)
    predictors, _ = evaluate_few_shot.predictors_for(heads, args, config, args.device)
    source = SupportModes(few_shot_eval.ICUPairSource(args.clinical_root, config["rotation_k"],
                                                      config["flip_horizontal"], 3))
    grid = sorted(set(args.thresholds) | set(fixed.values()))
    scorer = Scorer(source, grid, 250, args.workers, args.clinical_root)
    try:
        report = study(source, extractor, predictors, fixed, scorer, tuple(args.n_values), args.sets, args.groups,
                       grid, args.bootstrap, args.seed, args.query_chunk, args.work_dir,
                       {label: row["sha256"] for label, row in provenance.items()})
    finally:
        scorer.close()
    report.update(heads_provenance=provenance)
    figures(report, output)
    (output / "summary.json").write_text(json.dumps(report, indent=1, default=float) + "\n", encoding="utf-8")
    write_index(report, output, provenance)
    print(f"[support sets] {output / 'index.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
