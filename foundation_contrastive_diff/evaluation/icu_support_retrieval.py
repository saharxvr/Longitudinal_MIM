"""ICU support-retrieval study (FEW_SHOT_DIFF_PLAN.md section 6): which pairs become the supports. The support-kind
study fixed how the supports are labelled (union of the clinicians is best) with random support pairs; here the labels
stay the union and the support pairs are chosen per query:

    random             n pairs drawn at random (the support-kind study's union supports; 5 draws)
    nearest:change     highest cosine of the frozen CLS difference, current - prior (RAD-DINO blocks of the heads)
    nearest:image      highest cosine of the current image's frozen CLS
    nearest:combined   change + image + where (cosine of the 3x3-smoothed patch-difference magnitude map), each
                       standardized over the query's candidates
    guided             candidates whose labels best match the head's own support-free map (signed soft Dice of the
                       + / - fractions on a 37 x 37 grid); --guide NAME uses one support-free predictor for every head
    farthest:combined  lowest combined similarity (control: should score below random)
    upper_bound        candidates whose labels best match the query's own labels (uses the answer; analysis only)

Candidates: pairs of the other patient groups, the same rule as the random supports (10 groups of patients). Every map
is scored on the threshold grid like the support-kind study (|score| > t, components > 250 px, one-to-many region F1
per clinician, mean of the clinicians); F1 at a threshold chosen by cross-validation over the patient groups; the
bootstrap resamples patients; differences are paired with random supports (same head, same n). Also reported: how
well the chosen supports' labels match the query's labels (the retrieval quality, independent of the head), and the
(strategy, n, threshold) chosen on ICU with the F1 to expect from that choice.

    python -m evaluation.icu_support_retrieval --runs_root RUNS --clinical_root CLIN --arm_a_checkpoint A \
        --heads r7_fsdiff=run_few_shot_6_9_12_run7_wide_empty:fsdiff ... --output OUT --work_dir W --workers 16
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from evaluation import evaluate_few_shot, few_shot_eval, few_shot_manifests
from evaluation.evaluate_clinical import icu_patients
from evaluation.icu_breakdown import load_heads, parse_heads
from evaluation.icu_support_kinds import (FREE, REFERENCE_KIND, THRESHOLDS, Scorer, _diff, _difference, _f, _with_ci,
                                          assemble, cross_validate, kind_row, load_kind, patient_weights, run_free,
                                          run_kind, save_kind)
from evaluation.icu_support_study import SupportModes

STRATEGIES = ("random", "nearest:change", "nearest:image", "nearest:combined", "guided", "farthest:combined",
              "upper_bound")
DESCRIPTIONS = {
    "random": "n pairs drawn at random (5 draws; the support-kind study's union supports)",
    "nearest:change": "highest cosine of the frozen CLS difference (current - prior)",
    "nearest:image": "highest cosine of the current image's frozen CLS",
    "nearest:combined": "change + image + patch-difference 'where' map, standardized per query",
    "guided": "labels closest to the head's own support-free map",
    "farthest:combined": "lowest combined similarity (control)",
    "upper_bound": "labels closest to the query's own labels (uses the answer; analysis only)"}
NOT_SELECTABLE = ("farthest:combined", "upper_bound")  # a control and an oracle are never a usable setting
LABEL_GRID = 37
PRIMARY_N = 16


# ---------------------------------------------------------------------------- similarities
def label_grids(source, pairs, kind=REFERENCE_KIND, grid=LABEL_GRID):
    """[pairs, 2, grid, grid]: fraction of each cell marked + / - (pixels marked with both signs count for both)."""
    grids = []
    for key in pairs:
        _, _, signed, ignore = source.item(key, kind)
        signed, ignore = signed.reshape(signed.shape[-2:]), ignore.reshape(signed.shape[-2:])
        marks = torch.stack(((signed > 0) | ignore, (signed < 0) | ignore)).float()[None]
        grids.append(F.adaptive_avg_pool2d(marks, grid)[0])
    return torch.stack(grids).numpy().astype(np.float32)


def signed_overlap(first, second):
    """Soft Dice of the + / - fractions, both signs pooled: [A, 2, g, g] x [B, 2, g, g] -> [A, B] (empty pairs: 0)."""
    a, b = first.reshape(len(first), -1), second.reshape(len(second), -1)
    overlap = np.stack([np.minimum(row[None], b).sum(-1) for row in a])
    total = a.sum(-1)[:, None] + b.sum(-1)[None]
    return 2 * overlap / np.maximum(total, 1e-8)


def frozen_descriptors(extractor, pairs, loader, chunk=16):
    """Unit vectors per pair: change = CLS(current) - CLS(prior), image = CLS(current), where = the 3x3-smoothed map
    of |patch(current) - patch(prior)|, centred (so its cosine is a correlation of where the image changed)."""
    parts = {"change": [], "image": [], "where": []}
    for start in range(0, len(pairs), chunk):
        p_prior, p_curr, c_prior, c_curr = extractor.pairs(pairs[start:start + chunk], loader)
        parts["change"].append((c_curr - c_prior).float().cpu())
        parts["image"].append(c_curr.float().cpu())
        magnitude = (p_curr - p_prior).float().norm(dim=-1)
        grid = int(round(magnitude.shape[1] ** 0.5))
        where = F.avg_pool2d(magnitude.reshape(-1, 1, grid, grid), 3, 1, 1, count_include_pad=False).flatten(1)
        parts["where"].append((where - where.mean(1, keepdim=True)).cpu())
    return {name: F.normalize(torch.cat(values), dim=-1).numpy() for name, values in parts.items()}


def standardized(similarity, allowed):
    """Each query row standardized over its allowed candidates, so cues of different scales can be added."""
    output = np.zeros_like(similarity, dtype=np.float64)
    for row in range(len(similarity)):
        values = similarity[row, allowed[row]]
        output[row] = (similarity[row] - values.mean()) / (values.std() + 1e-8)
    return output


def guide_grids(predictor, pairs, extractor, loader, chunk=8, grid=LABEL_GRID):
    """[pairs, 2, grid, grid]: the support-free map's positive and negative parts, averaged per cell."""
    grids = []
    for start in range(0, len(pairs), chunk):
        query = extractor.pairs(pairs[start:start + chunk], loader)
        signed = few_shot_eval.predict(predictor, query, None, None, None).float()
        signed = signed.reshape(signed.shape[0], 1, *signed.shape[-2:])
        grids.append(F.adaptive_avg_pool2d(torch.cat((signed.clamp(min=0), (-signed).clamp(min=0)), 1), grid))
    return torch.cat(grids).numpy().astype(np.float32)


def support_free_twin(predictor):
    """The same head without supports (FSDiff's n = 0 output; dcama / memory with empty matching inputs)."""
    if not isinstance(predictor, few_shot_eval.HeadPredictor):
        raise ValueError("guided supports need a head predictor (or --guide NAME of a support-free predictor)")
    return few_shot_eval.HeadPredictor(predictor.head, uses_support=False, device=predictor.device)


# ---------------------------------------------------------------------------- manifests
def ranked_manifest(pairs, scores, allowed, group_of, n_values, strategy):
    """One support set per (query, n): the n allowed candidates with the highest score (ties: pair order)."""
    entries = []
    for row, key in enumerate(pairs):
        candidates = np.flatnonzero(allowed[row])
        order = candidates[np.argsort(-scores[row, candidates], kind="stable")]
        for n in n_values:
            entries.append(dict(n=int(n), draw=0, group=int(group_of[key]), queries=[key],
                                support=[pairs[index] for index in order[:n]]))
    manifest = dict(meta=dict(kind="icu_retrieval", strategy=strategy, n_values=list(n_values)), entries=entries)
    manifest["meta"]["sha256"] = few_shot_manifests.manifest_hash(manifest)
    return manifest


def chosen_overlap(manifest, overlap, position):
    """Mean label match of the chosen supports to their query, per n (mean over the queries and draws)."""
    values = {}
    for entry in manifest["entries"]:
        for key in entry["queries"]:
            values.setdefault(entry["n"], []).append(
                float(np.mean([overlap[position[key], position[item]] for item in entry["support"]])))
    return {f"n{n}": float(np.mean(found)) for n, found in sorted(values.items())}


# ---------------------------------------------------------------------------- the study
def study(source, extractor, predictors, strategies, scorer, n_values=(1, 4, 16, 64), draws=5, groups=10,
          thresholds=THRESHOLDS, cc_cutoff=250, bootstrap=1000, seed=20261127, query_chunk=8, work_dir=None,
          heads_meta=None, guide=None):
    pairs = sorted(source.cases)
    readers = list(source.readers)
    position = {key: index for index, key in enumerate(pairs)}
    patients = icu_patients(source.cases) or {key: key for key in pairs}
    supported = {name: predictor for name, predictor in predictors.items() if predictor.uses_support}
    free = {name: predictor for name, predictor in predictors.items() if not predictor.uses_support}
    if guide is not None and guide not in free:
        raise ValueError(f"--guide must name a support-free predictor: {sorted(free)}")
    pool = [key for key in pairs if source.nonempty(key, REFERENCE_KIND)]
    base = few_shot_manifests.icu_manifest(pairs, pool, patients=patients, n_values=tuple(n_values), draws=draws,
                                           groups=groups, seed=seed)
    group_of = {key: entry["group"] for entry in base["entries"] for key in entry["queries"]}
    in_pool = np.array([key in set(pool) for key in pairs])
    group_array = np.array([group_of[key] for key in pairs])
    allowed = (group_array[:, None] != group_array[None]) & in_pool[None]
    fewest = int(allowed.sum(1).min())
    sizes = [n for n in n_values if n <= fewest and n not in {item["n"] for item in base["unavailable"]}]
    base = dict(base, entries=[entry for entry in base["entries"] if entry["n"] in sizes])

    def loader(key):
        return source.item(key, REFERENCE_KIND)

    labels = label_grids(source, pairs)
    overlap = signed_overlap(labels, labels)
    descriptors = None
    if any(strategy.startswith(("nearest:", "farthest:")) for strategy in strategies):
        descriptors = frozen_descriptors(extractor, pairs, loader)
        cosine = {name: value @ value.T for name, value in descriptors.items()}
        cosine["combined"] = sum(standardized(cosine[name], allowed) for name in ("change", "image", "where"))
    setting = dict(heads=heads_meta or {}, thresholds=list(thresholds), cc_cutoff=cc_cutoff, pairs=pairs,
                   labels=REFERENCE_KIND)
    results, info = {}, {}

    def scored(strategy, manifest, chosen, count):
        meta = dict(setting, strategy=strategy, predictors=sorted(chosen),
                    manifest_sha256=few_shot_manifests.manifest_hash(manifest))
        tag = f"retrieval_{strategy}" + ("" if len(chosen) == len(supported) else "_" + "_".join(sorted(chosen)))
        cached = load_kind(work_dir, tag, meta) if work_dir else None
        if cached is None:
            print(f"[support retrieval] {strategy} {sorted(chosen)}: n {sizes}", flush=True)
            cached = assemble(run_kind(manifest, source, extractor, chosen, REFERENCE_KIND, scorer, query_chunk),
                              pairs, count)
            if work_dir:
                save_kind(work_dir, tag, meta, cached)
        return cached

    for strategy in strategies:
        if strategy == "random":
            results[strategy] = scored(strategy, base, supported, draws)
            info[strategy] = dict(label_match=chosen_overlap(base, overlap, position))
        elif strategy == "guided":
            results[strategy], info[strategy] = {}, dict(label_match={}, guide=guide or "each head without supports")
            guides = {}
            for name, predictor in supported.items():
                source_name = guide or name
                if source_name not in guides:
                    twin = free[guide] if guide else support_free_twin(predictor)
                    guides[source_name] = guide_grids(twin, pairs, extractor, loader)
                manifest = ranked_manifest(pairs, signed_overlap(guides[source_name], labels), allowed, group_of,
                                           sizes, f"guided:{source_name}")
                results[strategy].update(scored(strategy, manifest, {name: predictor}, 1))
                info[strategy]["label_match"][name] = chosen_overlap(manifest, overlap, position)
        else:
            if strategy == "upper_bound":
                scores = overlap
            elif strategy.startswith(("nearest:", "farthest:")):
                cue = strategy.split(":", 1)[1]
                if cue not in cosine:
                    raise ValueError(f"Unknown retrieval cue {cue}")
                scores = cosine[cue] if strategy.startswith("nearest:") else -cosine[cue]
            else:
                raise ValueError(f"Unknown strategy {strategy}")
            manifest = ranked_manifest(pairs, scores, allowed, group_of, sizes, strategy)
            results[strategy] = scored(strategy, manifest, supported, 1)
            info[strategy] = dict(label_match=chosen_overlap(manifest, overlap, position))
    if free:
        meta = dict(setting, kind=FREE, predictors=sorted(free))
        cached = load_kind(work_dir, FREE, meta) if work_dir else None
        if cached is None:
            cached = assemble(run_free(pairs, source, extractor, free, scorer, query_chunk), pairs, draws)
            if work_dir:
                save_kind(work_dir, FREE, meta, cached)
        results[FREE] = cached

    group = [group_of[key] for key in pairs]
    weights = patient_weights(pairs, patients, bootstrap, seed) if bootstrap else None
    everyone = list(range(len(readers)))
    table, samples = {}, {}
    for strategy, by_name in results.items():
        for name, by_n in by_name.items():
            for n, slot in by_n.items():
                row, sample = kind_row(slot, group, everyone, weights, thresholds)
                table.setdefault(name, {}).setdefault(strategy, {})[f"n{n}"] = row
                samples[(name, strategy, n)] = sample
    for name, by_strategy in table.items():
        for strategy, by_n in by_strategy.items():
            if strategy in ("random", FREE):
                continue
            for size, row in by_n.items():
                reference = by_strategy.get("random", {}).get(size)
                if reference:
                    n = int(size[1:])
                    row["vs_random"] = _difference(row["f1"], reference["f1"], samples[(name, strategy, n)],
                                                   samples[(name, "random", n)])
    selection = {name: selection_report(results, table, samples, name, strategies, group, weights, thresholds,
                                        list(free), draws) for name in supported}
    return dict(strategies=list(strategies), info=info, readers=readers, pairs=len(pairs),
                patients=len(set(patients.values())), n_values=sizes, draws=draws, groups=groups,
                thresholds=[f"{threshold:g}" for threshold in thresholds], cc_cutoff=cc_cutoff, bootstrap=bootstrap,
                bootstrap_unit="patient", labels=REFERENCE_KIND, label_grid=LABEL_GRID, table=table,
                selection=selection)


def selection_report(results, table, samples, name, strategies, group, weights, thresholds, free, draws):
    """(strategy, n, threshold) chosen by cross-validation over the patient groups (controls and the upper bound
    excluded), paired with random supports at n = 16 and with the support-free predictors."""
    labels, stacks = [], []
    for strategy in strategies:
        if strategy in NOT_SELECTABLE:
            continue
        for n, slot in sorted(results.get(strategy, {}).get(name, {}).items()):
            terms = slot["terms"]
            if terms.shape[0] != draws:  # one support set per query: repeated, so its F1 per draw is unchanged
                terms = np.repeat(terms, draws, axis=0)
            for index, threshold in enumerate(thresholds):
                labels.append(f"{strategy} n{n} @{threshold:g}")
                stacks.append(terms[:, :, index])
    if not labels:
        return {}
    everyone = list(range(stacks[0].shape[-2]))
    cv = cross_validate(np.stack(stacks), group, everyone, weights)
    entry = dict(f1=cv["f1"], candidates=len(labels), chosen=dict(Counter(labels[c] for c in cv["choices"])),
                 in_sample_best=labels[cv["in_sample"]], in_sample_f1=float(cv["apparent"].max()))
    entry["optimism"] = entry["in_sample_f1"] - entry["f1"]
    if "ci95" in cv:
        entry["ci95"] = cv["ci95"]
    compared = {}
    sizes = sorted(int(size[1:]) for size in table[name].get("random", {}))
    if sizes:
        size = PRIMARY_N if PRIMARY_N in sizes else sizes[-1]
        compared[f"random n{size}"] = (table[name]["random"][f"n{size}"]["f1"], samples[(name, "random", size)])
    for other in free:
        row = table.get(other, {}).get(FREE, {}).get("n0")
        if row:
            compared[other] = (row["f1"], samples[(other, FREE, 0)])
    entry["vs"] = {label: _difference(cv["f1"], value, cv.get("samples"), sample)
                   for label, (value, sample) in compared.items()}
    return entry


# ---------------------------------------------------------------------------- outputs
def figures(report, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    heads = list(report["selection"])
    if not heads:
        return
    columns = min(2, len(heads))
    rows = -(-len(heads) // columns)
    figure, axes = plt.subplots(rows, columns, figsize=(7.5 * columns, 3.8 * rows), squeeze=False)
    for axis in axes.ravel()[len(heads):]:
        axis.axis("off")
    free_rows = {name: by_kind[FREE]["n0"] for name, by_kind in report["table"].items() if FREE in by_kind}
    for axis, head in zip(axes.ravel(), heads):
        for index, strategy in enumerate(report["strategies"]):
            by_n = report["table"][head].get(strategy, {})
            sizes = sorted(by_n, key=lambda size: int(size[1:]))
            if sizes:
                axis.plot([int(size[1:]) for size in sizes], [by_n[size]["f1"] for size in sizes], marker="o",
                          label=strategy, color=f"C{index}", linewidth=2.2 if strategy == "random" else 1.2,
                          linestyle=":" if strategy in NOT_SELECTABLE else "-")
        for index, (name, row) in enumerate(sorted(free_rows.items())):
            axis.axhline(row["f1"], linestyle="--", color="gray", linewidth=0.8)
            axis.annotate(name, (1, row["f1"]), fontsize=6, xytext=(2, 2), textcoords="offset points")
        axis.set_xscale("log", base=2)
        axis.set_xlabel("support size n")
        axis.set_ylabel("F1 (cross-validated threshold)")
        axis.set_title(f"{head}: F1 by support selection (union labels)", fontsize=9)
        axis.legend(fontsize=6, ncol=2)
    figure.tight_layout()
    figure.savefig(output / "n_curves.png", dpi=110)
    plt.close(figure)


def write_index(report, output, provenance):
    table, sizes = report["table"], [f"n{n}" for n in report["n_values"]]
    lines = ["# ICU support-retrieval study: which pairs become the supports", "",
             f"Setting: queries = all {report['pairs']} ICU pairs ({report['patients']} patients). Support labels: "
             f"union of the {len(report['readers'])} clinicians (>= 1 of {len(report['readers'])}, + and - kept "
             f"apart) for every strategy. Candidates: pairs of the other patient groups ({report['groups']} groups), "
             f"the rule of the random supports. Random: {report['draws']} draws per n; the other strategies: one "
             "support set per query and n. Scoring: |score| > t on the grid "
             f"{', '.join(report['thresholds'])}, components > {report['cc_cutoff']} px, one-to-many region F1 per "
             "clinician, mean of the clinicians; the threshold chosen by cross-validation over the patient groups "
             f"(chosen on the other groups, applied to the held-out group, pooled); 95% CIs resample patients "
             f"({report['bootstrap']}); differences are paired with random supports (same head, same n). "
             "upper_bound uses the query's own labels and is not a result.", "",
             "Heads: " + "; ".join(f"{label} = {Path(row.get('run_root', '')).name}:{row.get('head', '')} "
                                   f"(epoch {row.get('epoch')})" for label, row in provenance.items()), "",
             "## Strategies", "",
             "| strategy | how the n support pairs are chosen |", "|---|---|"]
    lines += [f"| {strategy} | {DESCRIPTIONS[strategy]} |" for strategy in report["strategies"]]
    lines += ["", "## Label match of the chosen supports", "",
              f"Mean signed soft Dice between the query's labels and each chosen support's labels "
              f"(+ / - fractions on a {report['label_grid']} x {report['label_grid']} grid; independent of the head).",
              "", "| strategy | " + " | ".join(sizes) + " |", "|---|" + "---|" * len(sizes)]
    for strategy in report["strategies"]:
        match = report["info"][strategy]["label_match"]
        if strategy == "guided":
            for head, by_n in match.items():
                lines.append(f"| guided ({head}) | " + " | ".join(_f(by_n.get(size)) for size in sizes) + " |")
        else:
            lines.append(f"| {strategy} | " + " | ".join(_f(match.get(size)) for size in sizes) + " |")
    for head in report["selection"]:
        lines += ["", f"## {head}: F1 by strategy and n (difference vs random supports, 95% CI)", "",
                  "| strategy | " + " | ".join(sizes) + " |", "|---|" + "---|" * len(sizes)]
        for strategy in report["strategies"]:
            by_n = table[head].get(strategy, {})
            cells = []
            for size in sizes:
                row = by_n.get(size)
                cells.append("-" if not row else _with_ci(row) + (f"; {_diff(row['vs_random'])}"
                                                                   if "vs_random" in row else ""))
            lines.append(f"| {strategy} | " + " | ".join(cells) + " |")
        size = f"n{PRIMARY_N}" if f"n{PRIMARY_N}" in sizes else sizes[-1]
        lines += ["", f"At {size}: pixel Dice / scored area / thresholds chosen in the folds", "",
                  "| strategy | Dice | area | thresholds |", "|---|---|---|---|"]
        for strategy in report["strategies"]:
            row = table[head].get(strategy, {}).get(size)
            if row:
                chosen = ", ".join(f"{label} x{count}" for label, count in sorted(row["thresholds"].items()))
                lines.append(f"| {strategy} | {_f(row['dice'])} | {100 * row['area']:.1f}% | {chosen} |")
    free_rows = {name: by_kind[FREE]["n0"] for name, by_kind in table.items() if FREE in by_kind}
    if free_rows:
        lines += ["", "Without supports: " + ", ".join(f"{name} {_with_ci(row)}" for name, row in
                                                      sorted(free_rows.items()))]
    lines += ["", "## Strategy and n chosen on ICU, cross-validated over the patient groups", "",
              "Per head, the (strategy, n, threshold) with the best F1 on the other groups' pairs is applied to each "
              "group (controls and the upper bound are not candidates); 'best on all pairs' is the optimistic "
              "in-sample pick.", "",
              "| head | cross-validated F1 (95% CI) | best on all pairs | optimism | chosen in the folds | vs |",
              "|---|---|---|---|---|---|"]
    for head, entry in report["selection"].items():
        if not entry:
            continue
        chosen = ", ".join(f"{label} x{count}" for label, count in entry["chosen"].items())
        versus = "; ".join(f"{label} {_diff(item)}" for label, item in entry["vs"].items())
        lines.append(f"| {head} | {_with_ci(entry)} | {entry['in_sample_best']} {entry['in_sample_f1']:.3f} | "
                     f"{entry['optimism']:+.3f} | {chosen} | {versus} |")
    lines += ["", "![F1 by support selection](n_curves.png)", ""]
    (output / "index.md").write_text("\n".join(lines), encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--heads", nargs="+", required=True, help="label=<run folder or name>:<head>")
    parser.add_argument("--runs_root", default=".")
    parser.add_argument("--clinical_root", required=True)
    parser.add_argument("--arm_a_checkpoint")
    parser.add_argument("--output", required=True)
    parser.add_argument("--strategies", nargs="+", default=list(STRATEGIES), choices=STRATEGIES)
    parser.add_argument("--guide", help="A support-free predictor (e.g. r7_fsdiff_n0) guiding every head; "
                                        "default: each head's own support-free map")
    parser.add_argument("--n_values", nargs="+", type=int, default=[1, 4, 16, 64])
    parser.add_argument("--draws", type=int, default=5)
    parser.add_argument("--groups", type=int, default=10)
    parser.add_argument("--thresholds", nargs="+", type=float, default=list(THRESHOLDS))
    parser.add_argument("--cc_cutoff", type=int, default=250)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=16, help="Scoring processes (0: score in this process)")
    parser.add_argument("--work_dir", help="Keeps every finished strategy's scores; a rerun resumes there")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--precision", default="bf16", choices=("fp32", "bf16"))
    parser.add_argument("--chunk", type=int, default=32)
    parser.add_argument("--query_chunk", type=int, default=8)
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
    source = SupportModes(few_shot_eval.ICUPairSource(args.clinical_root, config["rotation_k"],
                                                      config["flip_horizontal"], 3))
    heads_meta = {label: row["sha256"] for label, row in provenance.items()}
    heads_meta.update({name: row["sha256"] for name, row in extra.items()})
    scorer = Scorer(source, args.thresholds, args.cc_cutoff, args.workers, args.clinical_root)
    try:
        report = study(source, extractor, predictors, list(args.strategies), scorer, args.n_values, args.draws,
                       args.groups, args.thresholds, args.cc_cutoff, args.bootstrap, args.seed, args.query_chunk,
                       args.work_dir, heads_meta, args.guide)
    finally:
        scorer.close()
    report.update(heads=provenance, **extra)
    figures(report, output)
    (output / "summary.json").write_text(json.dumps(report, indent=1, default=float) + "\n", encoding="utf-8")
    write_index(report, output, provenance)
    print(f"[support retrieval] {output / 'index.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
