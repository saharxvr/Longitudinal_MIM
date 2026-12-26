"""Pre-declared ICU support-selection test: choose supports by the direction of change (FEW_SHOT_DIFF_PLAN.md section 6,
declared 2026-12-17 before running).

Why: in the random support-set study (icu_support_sets) the sets whose share of appearing vs resolving labels matched
the query's own scored clearly higher (within-query rank correlation of F1 with the mismatch -0.37 to -0.43 at n = 1),
while the frozen-feature similarity used before ('combined') barely mattered (+0.08 to +0.11). This test selects
supports by direction with information available at test time and compares with random supports.

Strategies (per query, n and draw; every draw ranks within the same random 80% of the query's candidates, the pairs
of the other patient groups, so all strategies have the same number of support sets and the same candidates):
    random              n candidates at random
    direction:n0        the query's appearing share estimated from the support-free FSDiff map (`--guide`, default
                        <primary>_n0): sum of max(S, 0) / sum of |S|; candidates ranked by |their label share - the
                        estimate| (label share = appearing / (appearing + resolving) area of the union labels)
    direction:cls       nearest by the frozen RAD-DINO CLS difference (current - prior), the cue that tracked the
                        direction of change in the CPU check
    matched:true        control: ranked by |label share - the query's own label share| (uses the answer)
    mismatched:true     control: the largest such difference (should score below random)
    self:true           ceiling (--oracle, secondary): the query itself with its own union label, plus n - 1 of the
                        draw's random set; shows how much FSDiff can take from a perfect example
Ties are broken at random within the draw.

Primary (pre-declared): head --primary (r7_fsdiff), direction:n0 and direction:cls vs random at n = 1, 4, 16 (six
comparisons): pooled region F1 at the head's fixed threshold from synthetic validation (`--fixed`), patient bootstrap,
Bonferroni-adjusted intervals (1 - 0.05 / 6); a rule helps at an n if its adjusted interval is above 0. Everything else
is secondary: the other heads, pixel Dice, scored area, the controls, and the diagnostics (how well the support-free
map estimates the query's direction; the chosen supports' direction gap, label match and label area).

Same marked area (secondary, with --area_grid): a strategy can gain F1 only by marking more of the image. With extra
thresholds scored, every strategy's pooled F1 and pixel Dice are read off its curve (linear in the mean scored area
between neighbouring thresholds) at the area random supports mark at the fixed threshold, and compared with random
there (patient bootstrap, 95%).

    python -m evaluation.icu_support_selection --runs_root RUNS --clinical_root CLIN --arm_a_checkpoint A \
        --heads r7_fsdiff=run_few_shot_6_9_12_run7_wide_empty:fsdiff ... --primary r7_fsdiff \
        --fixed r7_fsdiff=0.1 r7_dcama=0.2 r7_memory=0.1 r7_fsdiff_n0=0.05 arm_a_supervised=0.4 --output OUT \
        [--oracle] [--area_grid 0.02 0.05 0.075 0.1 0.15 0.2 0.3 0.4 0.5 0.75]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from evaluation import evaluate_few_shot, few_shot_eval, few_shot_manifests
from evaluation.evaluate_clinical import icu_patients
from evaluation.icu_breakdown import load_heads, parse_heads
from evaluation.icu_support_kinds import (FREE, REFERENCE_KIND, Scorer, _f, assemble, by_threshold, cross_validate,
                                          load_kind, patient_weights, pixel_dice, region_f1, run_free, run_kind,
                                          save_kind)
from evaluation.icu_support_retrieval import chosen_overlap, frozen_descriptors, guide_grids, label_grids, \
    signed_overlap
from evaluation.icu_support_study import SupportModes

STRATEGIES = ("random", "direction:n0", "direction:cls", "matched:true", "mismatched:true")
RULES = ("direction:n0", "direction:cls")
CONTROLS = ("matched:true", "mismatched:true")
ORACLE = "self:true"
DESCRIPTIONS = {
    "random": "n candidates at random",
    "direction:n0": "label share closest to the share estimated from the support-free FSDiff map",
    "direction:cls": "nearest frozen RAD-DINO CLS difference (current - prior)",
    "matched:true": "label share closest to the query's own (uses the answer; control)",
    "mismatched:true": "label share farthest from the query's own (control)",
    ORACLE: "the query itself with its own label, + n - 1 of the random set (ceiling)"}


# ---------------------------------------------------------------------------- direction
def appearing_share(grids):
    """[pairs, 2, g, g] (appearing, resolving parts) -> appearing / (appearing + resolving); 0.5 when both are 0."""
    appearing, resolving = grids[:, 0].sum((1, 2)), grids[:, 1].sum((1, 2))
    total = appearing + resolving
    return np.where(total > 0, appearing / np.maximum(total, 1e-12), 0.5)


def ranked(scores, candidates, n, rng):
    """The n candidates with the highest score; ties in random order."""
    candidates = np.asarray(candidates)
    jitter = rng.random(len(candidates))
    order = np.lexsort((jitter, -scores[candidates]))
    return [int(index) for index in candidates[order[:n]]]


def selection_manifests(pairs, allowed, group_of, n_values, draws, fraction, seed, scores, oracle=False):
    """{strategy: manifest} with one entry per (query, n, draw); scores {strategy: [queries, candidates]} (random
    needs none). The candidate subset of a (query, draw) is shared by every strategy and n. With `oracle` the
    self:true sets are the query itself + n - 1 of the random set of the same (query, n, draw)."""
    entries = {strategy: [] for strategy in ("random", *scores, *((ORACLE,) if oracle else ()))}
    for row, key in enumerate(pairs):
        candidates = np.flatnonzero(allowed[row])
        keep = max(max(n_values), int(round(fraction * len(candidates))))
        if keep > len(candidates):
            raise ValueError(f"{key}: {len(candidates)} candidates for n = {max(n_values)}")
        for draw in range(draws):
            subset = np.sort(np.random.default_rng([seed, row, draw]).permutation(candidates)[:keep])
            for n in n_values:
                base = dict(n=int(n), draw=draw, group=int(group_of[key]), queries=[key])
                pick = np.random.default_rng([seed, row, draw, n])
                drawn = [pairs[index] for index in np.sort(pick.choice(subset, n, replace=False))]
                entries["random"].append(dict(base, support=drawn))
                if oracle:
                    entries[ORACLE].append(dict(base, support=[key] + drawn[:n - 1]))
                for strategy, matrix in scores.items():
                    chosen = ranked(matrix[row], subset, n, np.random.default_rng([seed, row, draw, n, 1]))
                    entries[strategy].append(dict(base, support=[pairs[index] for index in chosen]))
    manifests = {}
    for strategy, items in entries.items():
        manifest = dict(meta=dict(kind="icu_support_selection", strategy=strategy, n_values=list(n_values)),
                        entries=items)
        manifest["meta"]["sha256"] = few_shot_manifests.manifest_hash(manifest)
        manifests[strategy] = manifest
    return manifests


def set_direction_gap(manifest, share, position):
    """Mean |pooled appearing share of the chosen set - the query's own share| per n."""
    values = {}
    for entry in manifest["entries"]:
        query = position[entry["queries"][0]]
        chosen = [position[key] for key in entry["support"]]
        values.setdefault(entry["n"], []).append(abs(float(np.mean(share[chosen])) - share[query]))
    return {f"n{n}": float(np.mean(found)) for n, found in sorted(values.items())}


def support_area(manifest, marked, position):
    values = {}
    for entry in manifest["entries"]:
        values.setdefault(entry["n"], []).append(float(np.mean([marked[position[key]] for key in entry["support"]])))
    return {f"n{n}": float(np.mean(found)) for n, found in sorted(values.items())}


# ---------------------------------------------------------------------------- statistics
def fixed_row(slot, index, group, refs, weights):
    """Pooled F1 / pixel Dice / scored area at one threshold, with bootstrap samples."""
    terms, pixels, area = by_threshold(slot)
    cv = cross_validate(terms[index:index + 1], group, refs, weights, pixels[index:index + 1], area[index:index + 1])
    row = dict(f1=cv["f1"], dice=cv["dice"], area=cv["area"])
    if "ci95" in cv:
        row["ci95"] = cv["ci95"]
    return row, cv.get("samples")


def difference(first, second, samples_first, samples_second, alpha=0.05):
    row = dict(difference=float(first - second))
    if samples_first is not None and samples_second is not None:
        delta = samples_first - samples_second
        row["ci95"] = [float(np.quantile(delta, 0.025)), float(np.quantile(delta, 0.975))]
        if alpha != 0.05:
            row["ci_adjusted"] = [float(np.quantile(delta, alpha / 2)), float(np.quantile(delta, 1 - alpha / 2))]
            row["helps"] = bool(row["ci_adjusted"][0] > 0)
    return row


def at_area(area, values, target):
    """values [T] read at `target` on the curve over area [T] (linear between neighbouring thresholds); NaN outside
    the scored range."""
    order = np.argsort(area)
    area, values = np.asarray(area, np.float64)[order], np.asarray(values, np.float64)[order]
    if not area[0] - 1e-12 <= target <= area[-1] + 1e-12:
        return float("nan")
    return float(np.interp(target, area, values))


def area_curve(slot, refs, weights=None):
    """Pooled F1, pixel Dice and mean scored area at every threshold, [T] each; with bootstrap weights [B, pairs]
    also their samples [B, T]."""
    terms, pixels, area = by_threshold(slot)  # [T, draws, pairs, readers, k], area [T, draws, pairs]
    terms = np.asarray(terms, np.float64)[..., refs, :]
    pixels = np.asarray(pixels, np.float64)[..., refs, :]
    area = np.asarray(area, np.float64)
    curve = dict(f1=region_f1(terms.sum(2)), dice=pixel_dice(pixels.sum(2)), area=area.mean((1, 2)))
    if weights is not None:
        total = weights.sum(1)[:, None] * area.shape[1]
        curve["samples"] = dict(f1=region_f1(np.tensordot(weights, terms, axes=([1], [2]))),
                                dice=pixel_dice(np.tensordot(weights, pixels, axes=([1], [2]))),
                                area=np.tensordot(weights, area, axes=([1], [2])).sum(-1) / total)
    return curve


def same_area(curves, index, thresholds):
    """{strategy: row} at the area random supports mark at threshold index `index`: F1, Dice and the threshold
    where the strategy marks that area, and the difference vs random with its 95% interval."""
    reference = curves["random"]
    target = float(reference["area"][index])
    rows = {}
    for strategy, curve in curves.items():
        row = dict(target_area=target, f1=at_area(curve["area"], curve["f1"], target),
                   dice=at_area(curve["area"], curve["dice"], target),
                   threshold=at_area(curve["area"], np.asarray(thresholds, np.float64), target))
        if strategy != "random":
            for measure in ("f1", "dice"):
                item = dict(difference=row[measure] - float(reference[measure][index]))
                if "samples" in curve:
                    samples, base = curve["samples"], reference["samples"]
                    delta = np.array([at_area(samples["area"][b], samples[measure][b], base["area"][b, index])
                                      for b in range(len(samples["area"]))]) - base[measure][:, index]
                    delta = delta[np.isfinite(delta)]
                    if len(delta):
                        item["ci95"] = [float(np.quantile(delta, 0.025)), float(np.quantile(delta, 0.975))]
                row[f"{measure}_vs_random"] = item
        rows[strategy] = row
    return rows


# ---------------------------------------------------------------------------- the test
def selection_setup(source, extractor, predictors, primary, guide=None, n_values=(1, 4, 16), draws=10, groups=10,
                    fraction=0.8, seed=20261217, oracle=False):
    """Candidates, labels, the direction estimate and every strategy's support sets. Deterministic, so
    icu_support_choices rebuilds the sets this test scored (keep the call order: the extractor caches tokens)."""
    supported = {name: predictor for name, predictor in predictors.items() if predictor.uses_support}
    free = {name: predictor for name, predictor in predictors.items() if not predictor.uses_support}
    guide = guide or f"{primary}_n0"
    if primary not in supported:
        raise ValueError(f"--primary must be a head with supports: {sorted(supported)}")
    if guide not in free:
        raise ValueError(f"--guide must be a support-free predictor: {sorted(free)}")
    pairs = sorted(source.cases)
    position = {key: index for index, key in enumerate(pairs)}
    patients = icu_patients(source.cases) or {key: key for key in pairs}
    pool = [key for key in pairs if source.nonempty(key, REFERENCE_KIND)]
    base = few_shot_manifests.icu_manifest(pairs, pool, patients=patients, n_values=(1,), draws=1, groups=groups,
                                           seed=seed)
    group_of = {key: entry["group"] for entry in base["entries"] for key in entry["queries"]}
    in_pool = np.array([key in set(pool) for key in pairs])
    group_array = np.array([group_of[key] for key in pairs])
    allowed = (group_array[:, None] != group_array[None]) & in_pool[None]

    def loader(key):
        return source.item(key, REFERENCE_KIND)

    labels = label_grids(source, pairs)
    share = appearing_share(labels)
    estimate = appearing_share(guide_grids(free[guide], pairs, extractor, loader))
    change = frozen_descriptors(extractor, pairs, loader)["change"]
    scores = {"direction:n0": -np.abs(share[None, :] - estimate[:, None]),
              "direction:cls": change @ change.T,
              "matched:true": -np.abs(share[None, :] - share[:, None]),
              "mismatched:true": np.abs(share[None, :] - share[:, None])}
    manifests = selection_manifests(pairs, allowed, group_of, n_values, draws, fraction, seed, scores, oracle)
    return dict(pairs=pairs, position=position, patients=patients, group_of=group_of, labels=labels, share=share,
                estimate=estimate, manifests=manifests, supported=supported, free=free, guide=guide)


def threshold_grid(fixed, area_grid=()):
    return sorted({float(value) for value in fixed.values()} | {float(value) for value in area_grid or ()})


def run_test(source, extractor, predictors, fixed, scorer, primary, guide=None, n_values=(1, 4, 16), draws=10,
             groups=10, fraction=0.8, bootstrap=2000, seed=20261217, query_chunk=8, work_dir=None, heads_meta=None,
             oracle=False, area_grid=()):
    missing = sorted(set(predictors) - set(fixed))
    if missing:
        raise ValueError(f"--fixed needs a synthetic-validation threshold for every predictor; missing {missing}")
    grid = threshold_grid(fixed, area_grid)
    index_of = {name: grid.index(float(fixed[name])) for name in predictors}
    setup = selection_setup(source, extractor, predictors, primary, guide, n_values, draws, groups, fraction, seed,
                            oracle)
    pairs, position, patients, group_of = setup["pairs"], setup["position"], setup["patients"], setup["group_of"]
    labels, share, estimate, manifests = setup["labels"], setup["share"], setup["estimate"], setup["manifests"]
    supported, free, guide = setup["supported"], setup["free"], setup["guide"]
    overlap = signed_overlap(labels, labels)
    marked = labels.max(1).reshape(len(pairs), -1).mean(1)
    setting = dict(heads=heads_meta or {}, thresholds=grid, pairs=pairs, labels=REFERENCE_KIND)
    results, info = {}, {}
    for strategy, manifest in manifests.items():
        meta = dict(setting, strategy=strategy, manifest_sha256=manifest["meta"]["sha256"])
        tag = f"selection_{strategy.replace(':', '_')}"
        cached = load_kind(work_dir, tag, meta) if work_dir else None
        if cached is None:
            print(f"[support selection] {strategy}: n {list(n_values)}, {draws} draws", flush=True)
            cached = assemble(run_kind(manifest, source, extractor, supported, REFERENCE_KIND, scorer, query_chunk),
                              pairs, draws)
            if work_dir:
                save_kind(work_dir, tag, meta, cached)
        results[strategy] = cached
        info[strategy] = dict(direction_gap=set_direction_gap(manifest, share, position),
                              label_match=chosen_overlap(manifest, overlap, position),
                              support_area=support_area(manifest, marked, position))
    meta = dict(setting, kind=FREE, predictors=sorted(free))
    cached = load_kind(work_dir, FREE, meta) if work_dir else None
    if cached is None:
        cached = assemble(run_free(pairs, source, extractor, free, scorer, query_chunk), pairs, draws)
        if work_dir:
            save_kind(work_dir, FREE, meta, cached)
    results[FREE] = cached

    group = [group_of[key] for key in pairs]
    weights = patient_weights(pairs, patients, bootstrap, seed) if bootstrap else None
    everyone = list(range(len(source.readers)))
    table, samples = {}, {}
    for strategy, by_name in results.items():
        for name, by_n in by_name.items():
            for n, slot in by_n.items():
                row, sample = fixed_row(slot, index_of[name], group, everyone, weights)
                table.setdefault(name, {}).setdefault(strategy, {})[f"n{n}"] = row
                samples[(name, strategy, n)] = sample
    comparisons = len(RULES) * len(n_values)
    strategies = list(manifests)
    for name in supported:
        for strategy in strategies[1:]:
            for n in n_values:
                row = table[name][strategy][f"n{n}"]
                alpha = 0.05 / comparisons if name == primary and strategy in RULES else 0.05
                row["vs_random"] = difference(row["f1"], table[name]["random"][f"n{n}"]["f1"],
                                              samples[(name, strategy, n)], samples[(name, "random", n)], alpha)
    matched, curves_out = {}, {}
    if area_grid:
        for name in supported:
            for n in n_values:
                curves = {strategy: area_curve(results[strategy][name][n], everyone, weights)
                          for strategy in strategies}
                matched.setdefault(name, {})[f"n{n}"] = same_area(curves, index_of[name], grid)
                curves_out.setdefault(name, {})[f"n{n}"] = {
                    strategy: {measure: [float(value) for value in curve[measure]]
                               for measure in ("area", "f1", "dice")} for strategy, curve in curves.items()}
    rho = spearmanr(estimate, share)
    primary_rows = {f"{strategy} n{n}": table[primary][strategy][f"n{n}"] for strategy in RULES for n in n_values}
    return dict(declared="2026-12-17", primary=primary, guide=guide, comparisons=comparisons,
                fixed_thresholds={name: grid[index_of[name]] for name in predictors}, n_values=list(n_values),
                draws=draws, groups=groups, fraction=fraction, pairs=len(pairs),
                patients=len(set(patients.values())), readers=list(source.readers), bootstrap=bootstrap,
                bootstrap_unit="patient", strategies=strategies, thresholds=grid, table=table, info=info,
                primary_rows=primary_rows, same_area=matched, area_curves=curves_out,
                direction_estimate=dict(spearman=float(rho.correlation), mean_abs_error=float(np.mean(np.abs(
                    estimate - share))), true_share_mean=float(share.mean()), estimate_mean=float(estimate.mean())))


# ---------------------------------------------------------------------------- outputs
def _with_ci(row):
    return f"{row['f1']:.3f}" + (f" ({row['ci95'][0]:.3f}-{row['ci95'][1]:.3f})" if "ci95" in row else "")


def _vs(item, adjusted=False):
    if not item:
        return "-"
    text = f"{item['difference']:+.3f}"
    key = "ci_adjusted" if adjusted and "ci_adjusted" in item else "ci95"
    return text + (f" ({item[key][0]:+.3f} to {item[key][1]:+.3f})" if key in item else "")


def figures(report, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    strategies = report.get("strategies", STRATEGIES)
    heads = [name for name in report["table"] if "random" in report["table"][name]]
    figure, axes = plt.subplots(1, len(heads), figsize=(5.2 * len(heads), 3.8), squeeze=False)
    sizes = [f"n{n}" for n in report["n_values"]]
    for axis, head in zip(axes[0], heads):
        for strategy in strategies:
            axis.plot(report["n_values"], [report["table"][head][strategy][size]["f1"] for size in sizes],
                      marker="o", label=strategy, linestyle=":" if strategy in CONTROLS + (ORACLE,) else "-",
                      linewidth=2.2 if strategy in RULES else 1.2)
        axis.set_xscale("log", base=2)
        axis.set_xlabel("support size n")
        axis.set_ylabel("F1 at the fixed threshold")
        axis.set_title(f"{head} (threshold {report['fixed_thresholds'][head]:g})", fontsize=9)
        axis.legend(fontsize=7)
    figure.tight_layout()
    figure.savefig(output / "selection.png", dpi=110)
    plt.close(figure)
    curves = report.get("area_curves", {}).get(report["primary"])
    if not curves:
        return
    figure, axes = plt.subplots(2, len(sizes), figsize=(4.6 * len(sizes), 7.2), squeeze=False)
    for column, size in enumerate(sizes):
        target = report["same_area"][report["primary"]][size]["random"]["target_area"]
        for row, measure in enumerate(("f1", "dice")):
            axis = axes[row, column]
            for strategy in strategies:
                curve = curves[size][strategy]
                axis.plot(100 * np.asarray(curve["area"]), curve[measure], marker=".", label=strategy,
                          linestyle=":" if strategy in CONTROLS + (ORACLE,) else "-",
                          linewidth=2.2 if strategy in RULES or strategy == "random" else 1.2)
            axis.axvline(100 * target, color="grey", linewidth=0.8)
            axis.set_xlabel("marked area (% of the image)")
            axis.set_ylabel("region F1" if measure == "f1" else "pixel Dice")
            axis.set_title(f"{report['primary']}, {size} (grey: random's area at the fixed threshold)", fontsize=8)
            if row == 0 and column == 0:
                axis.legend(fontsize=7)
    figure.tight_layout()
    figure.savefig(output / "same_area.png", dpi=110)
    plt.close(figure)


def write_index(report, output, provenance):
    sizes = [f"n{n}" for n in report["n_values"]]
    strategies = report.get("strategies", STRATEGIES)
    primary, level = report["primary"], 100 * (1 - 0.05 / report["comparisons"])
    lines = ["# ICU support selection by direction of change (pre-declared 2026-12-17)", "",
             f"**Primary** ({primary}, region F1 at threshold {report['fixed_thresholds'][primary]:g}, difference vs "
             f"random supports with a Bonferroni-adjusted {level:.2f}% interval over {report['comparisons']} "
             "comparisons; a rule helps at an n if the interval is above 0):", "",
             "| rule | " + " | ".join(sizes) + " |", "|---|" + "---|" * len(sizes)]
    for strategy in RULES:
        cells = []
        for size in sizes:
            item = report["table"][primary][strategy][size]["vs_random"]
            cells.append(_vs(item, adjusted=True) + (" **helps**" if item.get("helps") else ""))
        lines.append(f"| {strategy} | " + " | ".join(cells) + " |")
    estimate = report["direction_estimate"]
    lines += ["", f"Setting: queries = all {report['pairs']} ICU pairs ({report['patients']} patients); support labels "
              f"= union of the {len(report['readers'])} clinicians; candidates = pairs of the other patient groups "
              f"({report['groups']} groups); per query, n and draw one support set ({report['draws']} draws), every "
              f"draw ranking within the same random {100 * report['fraction']:.0f}% of the candidates for every "
              "strategy. Region F1 (components > 250 px, one-to-many, region counts pooled over the pairs, mean of the "
              "clinicians) at each predictor's fixed threshold from synthetic validation (" + ", ".join(
                  f"{name} {value:g}" for name, value in report["fixed_thresholds"].items()) + "); 95% CIs resample "
              f"patients ({report['bootstrap']}). Direction estimate ({report['guide']}): Spearman "
              f"{estimate['spearman']:+.2f} with the queries' own appearing share, mean absolute error "
              f"{estimate['mean_abs_error']:.2f} (own share mean {estimate['true_share_mean']:.2f}, estimate mean "
              f"{estimate['estimate_mean']:.2f}).", "",
              "Heads: " + "; ".join(f"{label} = {Path(row.get('run_root', '')).name}:{row.get('head', '')} "
                                    f"(epoch {row.get('epoch')})" for label, row in provenance.items()), "",
              "## Strategies and what they chose", "",
              "Direction gap = |appearing share of the chosen set - the query's own|; label match = signed soft Dice of "
              "the supports' labels with the query's (37 x 37 grid); area = marked share of the supports' labels.", "",
              "| strategy | how | " + " | ".join(f"gap {size}" for size in sizes) + " | " + " | ".join(
                  f"match {size}" for size in sizes) + " | " + " | ".join(f"area {size}" for size in sizes) + " |",
              "|---|---|" + "---|" * (3 * len(sizes))]
    for strategy in strategies:
        row = report["info"][strategy]
        lines.append(f"| {strategy} | {DESCRIPTIONS[strategy]} | " + " | ".join(
            _f(row["direction_gap"][size]) for size in sizes) + " | " + " | ".join(
            _f(row["label_match"][size]) for size in sizes) + " | " + " | ".join(
            f"{100 * row['support_area'][size]:.1f}%" for size in sizes) + " |")
    for head, by_strategy in report["table"].items():
        if "random" not in by_strategy:
            continue
        lines += ["", f"## {head}: F1 at the fixed threshold {report['fixed_thresholds'][head]:g} (difference vs random,"
                  " 95% CI)", "", "| strategy | " + " | ".join(sizes) + " |", "|---|" + "---|" * len(sizes)]
        for strategy in strategies:
            lines.append(f"| {strategy} | " + " | ".join(
                _with_ci(by_strategy[strategy][size]) + (f"; {_vs(by_strategy[strategy][size]['vs_random'])}"
                                                         if "vs_random" in by_strategy[strategy][size] else "")
                for size in sizes) + " |")
        lines += ["", "Pixel Dice / scored area:", "", "| strategy | " + " | ".join(sizes) + " |",
                  "|---|" + "---|" * len(sizes)]
        for strategy in strategies:
            lines.append(f"| {strategy} | " + " | ".join(
                f"{_f(by_strategy[strategy][size]['dice'])} / {100 * by_strategy[strategy][size]['area']:.1f}%"
                for size in sizes) + " |")
    for head, by_size in report.get("same_area", {}).items():
        lines += ["", f"## {head}: at the same marked area as random supports (secondary)", "",
                  "Each strategy's pooled F1 and pixel Dice read off its curve over the thresholds "
                  f"({', '.join(f'{value:g}' for value in report['thresholds'])}; linear in the mean scored area "
                  f"between neighbours) at the area random supports mark at {report['fixed_thresholds'][head]:g}; "
                  "difference vs random with a 95% patient-bootstrap interval; '-' = that area is outside the "
                  "strategy's scored range. Cell: F1 (difference) / Dice (difference) at threshold t.", "",
                  "| strategy | " + " | ".join(f"{size} (area {100 * by_size[size]['random']['target_area']:.1f}%)"
                                                for size in sizes) + " |", "|---|" + "---|" * len(sizes)]
        for strategy in strategies:
            cells = []
            for size in sizes:
                row = by_size[size][strategy]
                if not np.isfinite(row["f1"]):
                    cells.append("-")
                    continue
                cells.append(f"{row['f1']:.3f}" + (f" ({_vs(row['f1_vs_random'])})" if "f1_vs_random" in row else "")
                             + f" / {row['dice']:.3f}" + (f" ({_vs(row['dice_vs_random'])})"
                                                          if "dice_vs_random" in row else "")
                             + f" at t {row['threshold']:.3f}")
            lines.append(f"| {strategy} | " + " | ".join(cells) + " |")
        lines += ["", "![F1 and Dice by marked area](same_area.png)"]
    free = {name: by[FREE]["n0"] for name, by in report["table"].items() if FREE in by}
    lines += ["", "Without supports (fixed thresholds): " + ", ".join(
        f"{name} {_with_ci(row)} (area {100 * row['area']:.1f}%)" for name, row in sorted(free.items())), "",
        "![F1 by strategy](selection.png)", ""]
    (output / "index.md").write_text("\n".join(lines), encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--heads", nargs="+", required=True, help="label=<run folder or name>:<head>")
    parser.add_argument("--runs_root", default=".")
    parser.add_argument("--clinical_root", required=True)
    parser.add_argument("--arm_a_checkpoint")
    parser.add_argument("--output", required=True)
    parser.add_argument("--fixed", nargs="+", required=True,
                        help="name=threshold for every predictor (heads, <fsdiff head>_n0, arm_a_supervised)")
    parser.add_argument("--primary", required=True, help="Head of the primary comparisons")
    parser.add_argument("--guide", help="Support-free predictor estimating the direction (default <primary>_n0)")
    parser.add_argument("--n_values", nargs="+", type=int, default=[1, 4, 16])
    parser.add_argument("--draws", type=int, default=10)
    parser.add_argument("--groups", type=int, default=10)
    parser.add_argument("--fraction", type=float, default=0.8, help="Share of the candidates per draw")
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--workers", type=int, default=16, help="Scoring processes (0: score in this process)")
    parser.add_argument("--work_dir", help="Keeps every finished strategy's scores; a rerun resumes there")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--precision", default="bf16", choices=("fp32", "bf16"))
    parser.add_argument("--chunk", type=int, default=32)
    parser.add_argument("--query_chunk", type=int, default=8)
    parser.add_argument("--cache_pairs", type=int, default=1200)
    parser.add_argument("--seed", type=int, default=20261217)
    parser.add_argument("--oracle", action="store_true",
                        help="Also score self:true (the query itself as its own support, + n - 1 random ones)")
    parser.add_argument("--area_grid", nargs="+", type=float, default=[],
                        help="Extra thresholds to score for the same-marked-area comparison")
    args = parser.parse_args(argv)
    args.training_free, args.finetune_steps = False, 0
    fixed = {}
    for item in args.fixed:
        name, _, value = item.partition("=")
        fixed[name] = float(value)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    heads, config, provenance = load_heads(parse_heads(args.heads, args.runs_root), args.device)
    extractor = evaluate_few_shot.make_extractor(config, args)
    predictors, extra = evaluate_few_shot.predictors_for(heads, args, config, args.device)
    source = SupportModes(few_shot_eval.ICUPairSource(args.clinical_root, config["rotation_k"],
                                                      config["flip_horizontal"], 3))
    heads_meta = {label: row["sha256"] for label, row in provenance.items()}
    heads_meta.update({name: row["sha256"] for name, row in extra.items()})
    scorer = Scorer(source, threshold_grid(fixed, args.area_grid), 250, args.workers, args.clinical_root)
    try:
        report = run_test(source, extractor, predictors, fixed, scorer, args.primary, args.guide,
                          tuple(args.n_values), args.draws, args.groups, args.fraction, args.bootstrap, args.seed,
                          args.query_chunk, args.work_dir, heads_meta, args.oracle, args.area_grid)
    finally:
        scorer.close()
    report.update(heads=provenance, **extra)
    figures(report, output)
    (output / "summary.json").write_text(json.dumps(report, indent=1, default=float) + "\n", encoding="utf-8")
    write_index(report, output, provenance)
    print(f"[support selection] {output / 'index.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
