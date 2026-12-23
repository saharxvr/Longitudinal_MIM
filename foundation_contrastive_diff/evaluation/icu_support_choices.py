"""Which supports the pre-declared ICU support-selection test chose (icu_support_selection), and how each query scored
with them (FEW_SHOT_DIFF_PLAN.md section 6).

Rebuilds the test's support sets exactly (same candidates, seed and direction estimate; every manifest's sha256 must
equal the one stored with the test's cached scores in --work_dir) and reads the per-pair scores from that cache, so
nothing is scored again except the panels. For the primary head at its fixed threshold it reports:
    - the direction the chosen sets carry (gap = |mean label share of the set - the query's own share|) next to the
      pooled F1 of every strategy and n;
    - pooled F1 by the query's own direction (only resolved ... only new) with the direction estimate and the share
      of the chosen sets;
    - the most chosen supports at n = 1 (label share, marked area, times chosen, distinct queries);
    - per query: own share, estimate, the direction:n0 n = 1 support of every draw and per-pair F1 (mean of the
      clinicians and draws) without supports, with random n = 1 / 16 and with direction:n0 n = 1 / 16;
    - panels (--panels K): the K / 2 queries where direction:n0 n = 1 gained most over random n = 16 and the K / 2
      where it lost most (query with the clinicians' votes, the chosen support with its union label, the maps without
      supports, with that support and with 16 random supports, draw 0), re-scored to check the cache.

    python -m evaluation.icu_support_choices --runs_root RUNS --clinical_root CLIN --work_dir SELECTION_WORK \
        --heads r7_fsdiff=run_few_shot_6_9_12_run7_wide_empty:fsdiff --primary r7_fsdiff \
        --fixed r7_fsdiff=0.1 r7_fsdiff_n0=0.05 --output OUT
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from evaluation import evaluate_few_shot, few_shot_eval
from evaluation.icu_breakdown import load_heads, parse_heads
from evaluation.icu_support_kinds import FREE, REFERENCE_KIND, MapScorer, _work_path, region_f1
from evaluation.icu_support_selection import STRATEGIES, selection_setup, set_direction_gap
from evaluation.icu_support_study import SupportModes

BINS = ("no marks", "only resolved", "mostly resolved", "mixed", "mostly new", "only new")
HUB_STRATEGIES = ("direction:n0", "direction:cls", "matched:true", "random")
RULE = "direction:n0"


# ---------------------------------------------------------------------------- cache
def cached_scores(work_dir, tag, sha=None):
    """(meta, {head: {n: dict(terms, pixels, area)}}) of one strategy the selection test scored; sha: the rebuilt
    manifest's, which must equal the scored one."""
    path = _work_path(work_dir, tag)
    if not path.with_suffix(".npz").is_file():
        raise FileNotFoundError(f"{path.with_suffix('.npz')}: run the support_selection stage first")
    meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    if sha is not None and meta.get("manifest_sha256") != sha:
        raise ValueError(f"{path.with_suffix('.json')}: the rebuilt support sets differ from the scored ones (sha256 "
                         f"{sha[:12]} vs {str(meta.get('manifest_sha256'))[:12]}); use the selection test's --heads, "
                         "--primary, --guide, --n_values, --draws, --groups, --fraction and --seed")
    results = {}
    with np.load(path.with_suffix(".npz")) as stored:
        for name in stored.files:
            head, n, part = name.rsplit("|", 2)
            results.setdefault(head, {}).setdefault(int(n), {})[part] = stored[name]
    return meta, results


def pair_f1(terms):
    """Region terms [..., readers, 4] -> one-to-many F1 per clinician (empty: 1), mean of the clinicians."""
    counts = np.asarray(terms, np.float64)
    predicted, reference, matched_predicted, matched_reference = np.moveaxis(counts, -1, 0)
    total = predicted + reference
    return np.where(total > 0, (matched_predicted + matched_reference) / np.maximum(total, 1), 1.0).mean(-1)


def pooled_f1(terms, rows):
    """Terms [draws, pairs, readers, 4]: region counts pooled over `rows`, F1 per clinician and draw, then means."""
    return float(region_f1(np.asarray(terms)[:, rows].sum(1))) if len(rows) else None


# ---------------------------------------------------------------------------- summaries
def direction_bin(share, marked):
    if marked <= 0:
        return "no marks"
    if share <= 0:
        return "only resolved"
    if share >= 1:
        return "only new"
    return "mostly resolved" if share < 1 / 3 else "mixed" if share <= 2 / 3 else "mostly new"


def supports_of(manifest, n):
    """{query: [support list per draw]} at one n."""
    found = {}
    for entry in manifest["entries"]:
        if entry["n"] == n:
            found.setdefault(entry["queries"][0], {})[entry["draw"]] = entry["support"]
    return {key: [by_draw[draw] for draw in sorted(by_draw)] for key, by_draw in found.items()}


def hubs(manifest, n, share, marked, patients, position, top=10):
    """How often each candidate was chosen at one n: the `top` most chosen, the number of distinct supports and the
    share of all picks going to the five most chosen."""
    picks, queries = Counter(), {}
    for entry in manifest["entries"]:
        if entry["n"] == n:
            for key in entry["support"]:
                picks[key] += 1
                queries.setdefault(key, set()).add(entry["queries"][0])
    total = sum(picks.values())
    rows = [dict(pair=key, patient=str(patients.get(key, key)), share=float(share[position[key]]),
                 marked=float(marked[position[key]]), chosen=count, queries=len(queries[key]))
            for key, count in sorted(picks.items(), key=lambda item: (-item[1], item[0]))[:top]]
    return dict(picks=total, distinct=len(picks), top5_share=sum(row["chosen"] for row in rows[:5]) / max(total, 1),
                top=rows)


def summarize(setup, cache, threshold_index, free_index, primary, guide, n_values):
    pairs, share, estimate, position = setup["pairs"], setup["share"], setup["estimate"], setup["position"]
    marked = setup["labels"].max(1).reshape(len(pairs), -1).mean(1)
    terms = {(strategy, n): cache[strategy][primary][n]["terms"][:, :, threshold_index]
             for strategy in STRATEGIES for n in n_values}
    free_terms = cache[FREE][guide][0]["terms"][:, :, free_index]
    per_pair = {key: pair_f1(value).mean(0) for key, value in terms.items()}  # [pairs], mean of the draws
    everyone = np.arange(len(pairs))
    strategies = {}
    for strategy in STRATEGIES:
        gap = set_direction_gap(setup["manifests"][strategy], share, position)
        strategies[strategy] = {f"n{n}": dict(gap=gap[f"n{n}"], f1=pooled_f1(terms[(strategy, n)], everyone))
                                for n in n_values}
    bins = np.array([direction_bin(share[row], marked[row]) for row in range(len(pairs))])
    rule_sets = supports_of(setup["manifests"][RULE], min(n_values))
    random_sets = supports_of(setup["manifests"]["random"], max(n_values))

    def set_share(sets, key):
        return float(np.mean([np.mean([share[position[support]] for support in chosen]) for chosen in sets[key]]))

    by_direction = {}
    for name in BINS:
        rows = np.flatnonzero(bins == name)
        if not len(rows):
            continue
        by_direction[name] = dict(
            queries=int(len(rows)), own_share=float(share[rows].mean()), estimate=float(estimate[rows].mean()),
            rule_set_share=float(np.mean([set_share(rule_sets, pairs[row]) for row in rows])),
            random_set_share=float(np.mean([set_share(random_sets, pairs[row]) for row in rows])),
            f1={"no supports": pooled_f1(free_terms, rows), **{
                f"{strategy} n{n}": pooled_f1(terms[(strategy, n)], rows)
                for strategy in ("random", RULE, "matched:true") for n in (min(n_values), max(n_values))}})
    queries = []
    for row, key in enumerate(pairs):
        chosen = rule_sets[key]
        queries.append(dict(
            pair=key, patient=str(setup["patients"].get(key, key)), direction=str(bins[row]), own_share=float(share[row]),
            estimate=float(estimate[row]), marked=float(marked[row]), rule_n1=[support[0] for support in chosen],
            rule_n1_share=[float(share[position[support[0]]]) for support in chosen],
            f1={"no supports": float(pair_f1(free_terms[:, row]).mean()), **{
                f"{strategy} n{n}": float(per_pair[(strategy, n)][row])
                for strategy in ("random", RULE, "direction:cls", "matched:true") for n in n_values}}))
    return dict(strategies=strategies, by_direction=by_direction, queries=queries, hubs={
        strategy: {f"n{n}": hubs(setup["manifests"][strategy], n, share, marked, setup["patients"], position)
                   for n in n_values} for strategy in HUB_STRATEGIES})


# ---------------------------------------------------------------------------- panels
def predicted(predictor, extractor, loader, key, supports=None):
    query = extractor.pairs([key], loader)
    if supports is None:
        prediction = few_shot_eval.predict(predictor, query, None, None, None)
    else:
        bundle = few_shot_eval.SupportBundle(supports, extractor, loader)
        prediction = few_shot_eval.predict(predictor, query, bundle.tokens, bundle.labels, bundle.targets)
    return np.ascontiguousarray(prediction[0].reshape(prediction.shape[-2:]).float().numpy())


def panel_queries(queries, count, n_values):
    """count / 2 queries with the largest direction:n0 n = 1 gain over random n = 16 (per-pair F1), count / 2 with
    the largest loss; ties in pair order."""
    first, last = f"{RULE} n{min(n_values)}", f"random n{max(n_values)}"
    order = sorted(queries, key=lambda row: (-(row["f1"][first] - row["f1"][last]), row["pair"]))
    best = order[:count - count // 2]
    worst = [row for row in order[::-1] if row not in best][:count // 2]
    return [(row, "gain") for row in best] + [(row, "loss") for row in worst]


def plot_panel(source, key, cells, threshold, cc_cutoff, path, title):
    """cells: [(title, kind, payload)] with kind 'votes' (query), 'label' (support key) or 'map' (model-frame map,
    threshold)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from evaluation.evaluate_clinical import restore_prediction
    from evaluation.review_few_shot import native_images
    from evaluation.sweep_clinical_postprocessing import masks_for

    icu = getattr(source, "source", source)
    loaded = source.load(key)
    union = source.native_masks(key, REFERENCE_KIND)
    outline = (union[0] | union[1]).T
    figure, axes = plt.subplots(1, len(cells), figsize=(3.4 * len(cells), 3.9), squeeze=False)
    for axis, (name, kind, payload) in zip(axes[0], cells):
        if kind == "label":
            _, current = native_images(icu, payload)
            positive, negative = source.native_masks(payload, REFERENCE_KIND)
            signed = positive.astype(np.float32) - negative.astype(np.float32)
            axis.imshow(current.T, cmap="gray")
            axis.imshow(np.ma.masked_where(signed.T == 0, signed.T), cmap="bwr", vmin=-1, vmax=1, alpha=0.5)
        else:
            _, current = native_images(icu, key)
            axis.imshow(current.T, cmap="gray")
            if kind == "votes":
                positive, negative = source.votes(key)
                signed = (positive - negative).T / max(len(source.readers), 1)
                axis.imshow(np.ma.masked_where(signed == 0, signed), cmap="bwr", vmin=-1, vmax=1, alpha=0.55)
            else:
                signed, level = payload
                native = restore_prediction(signed, loaded["shape"], source.rotation_k, source.flip)
                axis.imshow(np.ma.masked_where(np.abs(native.T) < 0.1, native.T), cmap="bwr", vmin=-1, vmax=1,
                            alpha=0.55)
                positive, negative = masks_for(native, f"components_{cc_cutoff}", level)
                if (positive | negative).any():
                    axis.contour((positive | negative).T, levels=[0.5], colors="yellow", linewidths=0.8)
            if outline.any():
                axis.contour(outline, levels=[0.5], colors="lime", linewidths=0.6, linestyles="dashed")
        axis.set_title(name, fontsize=8)
        axis.axis("off")
    figure.suptitle(f"{title}\nred = appearing, blue = resolving; yellow = scored prediction (components > "
                    f"{cc_cutoff} px); lime = the query's union label; {RULE} / random threshold {threshold:g}",
                    fontsize=9)
    figure.tight_layout(rect=(0, 0, 1, 0.86))  # room for the two-line title
    figure.savefig(path, dpi=100)
    plt.close(figure)


def panels(setup, report, source, extractor, predictors, primary, guide, thresholds, n_values, count, cc_cutoff,
           output, cache):
    """Draw 0 maps of the chosen queries, re-scored at the fixed thresholds (must agree with the cache)."""
    def loader(key):
        return source.item(key, REFERENCE_KIND)

    folder = output / "panels"
    folder.mkdir(exist_ok=True)
    scorer = MapScorer(source, sorted(set(thresholds.values())), cc_cutoff)
    grid = sorted(set(thresholds.values()))
    small, large = min(n_values), max(n_values)
    rule = supports_of(setup["manifests"][RULE], small)
    random = supports_of(setup["manifests"]["random"], large)
    position, share = setup["position"], setup["share"]
    drawn, checks = [], []
    for row, reason in panel_queries(report["queries"], count, n_values):
        key = row["pair"]
        index = position[key]
        support = rule[key][0][0]
        maps = {"no supports": (guide, predicted(predictors[guide], extractor, loader, key), FREE, 0),
                f"{RULE} n{small}": (primary, predicted(predictors[primary], extractor, loader, key, rule[key][0]),
                                     RULE, small),
                f"random n{large}": (primary, predicted(predictors[primary], extractor, loader, key, random[key][0]),
                                     "random", large)}
        cells = [(f"{key} (query)\nown share {row['own_share']:.2f}, estimate {row['estimate']:.2f}", "votes", None),
                 (f"{RULE} n{small} support, draw 0: {support}\nlabel share {share[position[support]]:.2f}; this "
                  f"support in {row['rule_n1'].count(support)}/{len(row['rule_n1'])} draws", "label", support)]
        for name, (head, signed, strategy, n) in maps.items():
            level = thresholds[head]
            terms = scorer(key, signed)[0][grid.index(level)]
            stored = cache[strategy][head][n]["terms"][0, index, cache["grid"].index(level)]
            score, expected = float(pair_f1(terms)), float(pair_f1(stored))
            checks.append(dict(pair=key, map=name, rescored=score, cached=expected, agrees=bool(
                np.array_equal(terms, stored))))
            title = (f"{name}\nF1 {score:.2f} (threshold {level:g})" if strategy == FREE else
                     f"{name} (draw 0)\nF1 {score:.2f}; mean of {len(row['rule_n1'])} draws {row['f1'][name]:.2f}")
            cells.append((title, "map", (signed, level)))
        path = folder / f"{key}.png"
        gain = row["f1"][f"{RULE} n{small}"] - row["f1"][f"random n{large}"]
        plot_panel(source, key, cells, thresholds[primary], cc_cutoff, path,
                   f"{key}: {reason} of {RULE} n{small} over random n{large} ({gain:+.2f} per-pair F1, mean of draws)")
        drawn.append(dict(pair=key, reason=reason, gain=gain, path=f"panels/{path.name}"))
    return drawn, checks


# ---------------------------------------------------------------------------- outputs
def figure(report, output, n_values):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    axis = plt.subplots(figsize=(6.4, 4.4))[1]
    for strategy, by_n in report["strategies"].items():
        gaps = [by_n[f"n{n}"]["gap"] for n in n_values]
        f1 = [by_n[f"n{n}"]["f1"] for n in n_values]
        axis.plot(gaps, f1, marker="o", label=strategy)
        for n, x, y in zip(n_values, gaps, f1):
            axis.annotate(f"n{n}", (x, y), fontsize=7, xytext=(3, 3), textcoords="offset points")
    axis.set_xlabel("direction gap of the chosen sets |set label share - query share|")
    axis.set_ylabel(f"pooled region F1 ({report['primary']}, threshold {report['threshold']:g})")
    axis.legend(fontsize=7)
    axis.figure.tight_layout()
    axis.figure.savefig(output / "direction_gap.png", dpi=110)
    plt.close(axis.figure)


def write_index(report, output, n_values):
    small, large = min(n_values), max(n_values)
    sizes = [f"n{n}" for n in n_values]
    lines = ["# Which supports the ICU support-selection test chose", "",
             f"Setting: the test of `{report['selection']}` rebuilt exactly (every strategy's support sets have the "
             f"sha256 stored with its scores). Head {report['primary']} at its fixed threshold "
             f"{report['threshold']:g} (support-free map {report['guide']} at {report['guide_threshold']:g}); union "
             f"labels of the {report['readers']} clinicians as supports; {report['draws']} draws per query and n, "
             "each choosing within the same random 80% of the other patient groups' pairs. Pooled F1 = region counts "
             "pooled over the queries, one-to-many F1 per clinician, mean of clinicians and draws; per-pair F1 = the "
             "same for one pair. Label share = appearing / (appearing + resolving) area of the union labels.", "",
             "## Direction carried by the chosen sets", "",
             "| strategy | " + " | ".join(f"gap {size}" for size in sizes) + " | " + " | ".join(
                 f"F1 {size}" for size in sizes) + " |", "|---|" + "---|" * (2 * len(sizes))]
    for strategy, by_n in report["strategies"].items():
        lines.append(f"| {strategy} | " + " | ".join(f"{by_n[size]['gap']:.3f}" for size in sizes) + " | " +
                     " | ".join(f"{by_n[size]['f1']:.3f}" for size in sizes) + " |")
    lines += ["", "![F1 against the direction gap](direction_gap.png)", "",
              "## By the query's own direction", "",
              f"Set share = mean label share of the chosen supports ({RULE} n{small} / random n{large}). Bins: no "
              "marks; only resolved (share 0); mostly resolved (< 1/3); mixed (1/3 to 2/3); mostly new (> 2/3); only "
              "new (1).", ""]
    columns = list(next(iter(report["by_direction"].values()))["f1"])
    lines += ["| direction | queries | own share | estimate | set share rule / random | " + " | ".join(columns) +
              " |", "|---|---|---|---|---|" + "---|" * len(columns)]
    for name, row in report["by_direction"].items():
        lines.append(f"| {name} | {row['queries']} | {row['own_share']:.2f} | {row['estimate']:.2f} | "
                     f"{row['rule_set_share']:.2f} / {row['random_set_share']:.2f} | " + " | ".join(
                         "-" if row["f1"][column] is None else f"{row['f1'][column]:.3f}" for column in columns) + " |")
    lines += ["", f"## Most chosen supports at n = {small}", ""]
    for strategy, by_n in report["hubs"].items():
        found = by_n[f"n{small}"]
        lines += [f"**{strategy}**: {found['distinct']} distinct supports in {found['picks']} picks; the five most "
                  f"chosen take {100 * found['top5_share']:.0f}%. Distinct supports at " + ", ".join(
                      f"{size}: {by_n[size]['distinct']}" for size in sizes) + ".", "",
                  "| support | patient | label share | marked area | chosen | queries |", "|---|---|---|---|---|---|"]
        lines += [f"| {row['pair']} | {row['patient']} | {row['share']:.2f} | {100 * row['marked']:.1f}% | "
                  f"{row['chosen']} | {row['queries']} |" for row in found["top"]]
        lines.append("")
    columns = ["no supports", f"random n{small}", f"{RULE} n{small}", f"random n{large}", f"{RULE} n{large}"]
    lines += ["## Per query", "",
              f"{RULE} n{small} support: the chosen pair of each draw (count of draws); per-pair F1 is the mean of the "
              "draws. Sorted by the gain of " + f"{RULE} n{small} over random n{large}.", "",
              "| query | direction | own share | estimate | chosen support (label share) | " + " | ".join(columns) +
              " |", "|---|---|---|---|---|" + "---|" * len(columns)]
    order = sorted(report["queries"], key=lambda row: -(row["f1"][f"{RULE} n{small}"] - row["f1"][f"random n{large}"]))
    for row in order:
        counts = Counter(row["rule_n1"])
        shares = dict(zip(row["rule_n1"], row["rule_n1_share"]))
        chosen = ", ".join(f"{key} x{count} ({shares[key]:.2f})" for key, count in counts.most_common())
        lines.append(f"| {row['pair']} | {row['direction']} | {row['own_share']:.2f} | {row['estimate']:.2f} | "
                     f"{chosen} | " + " | ".join(f"{row['f1'][column]:.2f}" for column in columns) + " |")
    if report.get("panels"):
        agree = sum(check["agrees"] for check in report["panel_checks"])
        lines += ["", "## Panels", "",
                  f"Draw 0 maps re-scored: {agree}/{len(report['panel_checks'])} region counts equal to the cached "
                  "scores.", ""]
        lines += [f"- {item['pair']} ({item['reason']}, {item['gain']:+.2f}): ![{item['pair']}]({item['path']})"
                  for item in report["panels"]]
    (output / "index.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--heads", nargs="+", required=True, help="label=<run folder or name>:<head>")
    parser.add_argument("--runs_root", default=".")
    parser.add_argument("--clinical_root", required=True)
    parser.add_argument("--work_dir", required=True, help="The support_selection test's work_dir (cached scores)")
    parser.add_argument("--output", required=True)
    parser.add_argument("--fixed", nargs="+", required=True,
                        help="name=threshold of the primary head and its guide (as in the selection test)")
    parser.add_argument("--primary", required=True)
    parser.add_argument("--guide")
    parser.add_argument("--n_values", nargs="+", type=int, default=[1, 4, 16])
    parser.add_argument("--draws", type=int, default=10)
    parser.add_argument("--groups", type=int, default=10)
    parser.add_argument("--fraction", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=20261217)
    parser.add_argument("--panels", type=int, default=8, help="Queries drawn (half gains, half losses)")
    parser.add_argument("--cc_cutoff", type=int, default=250)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--precision", default="bf16", choices=("fp32", "bf16"))
    parser.add_argument("--chunk", type=int, default=32)
    parser.add_argument("--cache_pairs", type=int, default=1200)
    args = parser.parse_args(argv)
    args.training_free, args.finetune_steps, args.arm_a_checkpoint = False, 0, None
    fixed = {}
    for item in args.fixed:
        name, _, value = item.partition("=")
        fixed[name] = float(value)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    heads, config, provenance = load_heads(parse_heads(args.heads, args.runs_root), args.device)
    extractor = evaluate_few_shot.make_extractor(config, args)
    predictors, _ = evaluate_few_shot.predictors_for(heads, args, config, args.device)
    source = SupportModes(few_shot_eval.ICUPairSource(args.clinical_root, config["rotation_k"],
                                                      config["flip_horizontal"], 3))
    setup = selection_setup(source, extractor, predictors, args.primary, args.guide, tuple(args.n_values), args.draws,
                            args.groups, args.fraction, args.seed)
    guide = setup["guide"]
    missing = sorted({args.primary, guide} - set(fixed))
    if missing:
        raise ValueError(f"--fixed needs the selection test's thresholds of {missing}")
    cache = {}
    for strategy in STRATEGIES:
        meta, cache[strategy] = cached_scores(args.work_dir, f"selection_{strategy.replace(':', '_')}",
                                              setup["manifests"][strategy]["meta"]["sha256"])
        cache.setdefault("grid", meta["thresholds"])
        if meta["pairs"] != setup["pairs"] or meta["thresholds"] != cache["grid"]:
            raise ValueError(f"{strategy}: cached on other pairs or thresholds")
    _, cache[FREE] = cached_scores(args.work_dir, FREE)
    grid = cache["grid"]
    thresholds = {args.primary: fixed[args.primary], guide: fixed[guide]}
    report = summarize(setup, cache, grid.index(thresholds[args.primary]), grid.index(thresholds[guide]),
                       args.primary, guide, tuple(args.n_values))
    report.update(selection=Path(args.work_dir).name, primary=args.primary, guide=guide,
                  threshold=thresholds[args.primary], guide_threshold=thresholds[guide], draws=args.draws,
                  readers=len(source.readers), n_values=list(args.n_values),
                  heads={label: dict(run=Path(row.get("run_root", "")).name, head=row.get("head"),
                                     epoch=row.get("epoch")) for label, row in provenance.items()},
                  manifests_sha256={strategy: setup["manifests"][strategy]["meta"]["sha256"]
                                    for strategy in STRATEGIES},
                  supports={strategy: {f"n{n}": supports_of(setup["manifests"][strategy], n) for n in args.n_values}
                            for strategy in STRATEGIES})
    if args.panels:
        report["panels"], report["panel_checks"] = panels(
            setup, report, source, extractor, predictors, args.primary, guide, thresholds, tuple(args.n_values),
            args.panels, args.cc_cutoff, output, cache)
    figure(report, output, args.n_values)
    (output / "choices.json").write_text(json.dumps(report, indent=1, default=float) + "\n", encoding="utf-8")
    write_index(report, output, args.n_values)
    print(f"[support choices] {output / 'index.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
