"""Held-out training missions (FEW_SHOT_DIFF_PLAN.md section 6): are the trained missions learned or memorized?

Per head of one or several runs (--heads label=<run name or folder>:<head>), fixed episodes drawn by the training
sampler with the run's tiers, label rule and mission weights (tight labels, real supports only, n 1/4/16):

  seen      scenes of the run's own training corpus: the fit, under the evaluation protocol;
  held-out  scenes of validation-split CTs (generate_supervoxel_corpus --split val): the same missions on CTs no
            run has trained on;

scored like the training queries (no augmentation; best_<head>.pt = the evaluated, EMA, weights): signed pixel Dice
pooled over the queries per support size, mean over n, at every threshold; per level, tier, family and appearance
direction; 95% CIs resample the episodes within each n. Next to them the run's own numbers at the head's best
epoch (metrics.csv): the training Dice (training episodes, while training) and the pathology validation score.
Gaps: seen -> held-out = memorization of scenes / CTs; held-out -> pathology validation = new missions (the
validation score is task-macro, these are pooled over the queries: compare gaps, not single numbers across columns).
--heldout_tiers scores every run on the same held-out tiers (e.g. T2near for a run trained without it); the seen
set always keeps the run's own tiers.

    python -m evaluation.heldout_missions --runs_root RUNS --heldout_root HELDOUT \
        --heads r7_dcama=run_few_shot_6_9_12_run7_wide_empty:dcama ... --output OUT
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from data_generation.supervoxel_tasks import tier_name
from evaluation import evaluate_few_shot, few_shot_eval
from evaluation.icu_breakdown import parse_heads

SETS = ("seen", "heldout")
SET_NAMES = dict(seen="seen (training scenes)", heldout="held-out (validation-split CTs)")


def _number(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(number) else number


def load_runs(specs, device):
    """{run root: dict(config, heads {label: head}, provenance {label: row})}; one entry per run."""
    runs, reference = {}, None
    for label, root, head in specs:
        loaded, config, rows = evaluate_few_shot.load_few_shot_heads(root, [head], device)
        keys = ("feature_layers", "rotation_k", "flip_horizontal", "model_id")
        if reference and any(config[key] != reference[key] for key in keys):
            raise ValueError("Heads of different runs must share the backbone, feature depths and orientation")
        reference = reference or config
        entry = runs.setdefault(str(root), dict(config=config, heads={}, provenance={}))
        entry["heads"][label] = loaded[head]
        entry["provenance"][label] = dict(run_root=str(root), head=head, **rows[head])
    return runs


def training_numbers(root, head, epoch):
    """The run's own numbers at the head's best epoch (metrics.csv)."""
    path = Path(root) / "metrics.csv"
    if not path.is_file():
        return {}
    with path.open(encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if row["arm"] == head and int(row["epoch"]) == int(epoch):
                return dict(train_dice=_number(row.get("train_pooled_signed_dice")),
                            pathology_val=_number(row.get("val_selection_score")),
                            heldout_while_training=_number(row.get("heldout_dice")))
    return {}


def score_samples(rows, position, count, seed):
    """Bootstrap of the score (mean over n of the query-pooled Dice at thresholds[position]): episodes resampled
    within each n; [count] (nan where a resample has no target pixel)."""
    by_n = defaultdict(list)
    for row in rows:
        by_n[row["n"]].append(row["counts"][position])
    rng, values = np.random.default_rng(seed), []
    for _, counts in sorted(by_n.items()):
        counts = np.asarray(counts, np.float64)
        draws = rng.integers(0, len(counts), (count, len(counts)))
        total = np.stack([np.bincount(draw, minlength=len(counts)) for draw in draws]).astype(np.float64) @ counts
        denominator = total[:, 1] + total[:, 2] + total[:, 4] + total[:, 5]
        values.append(np.where(total[:, 2] + total[:, 5] > 0,
                               2 * (total[:, 0] + total[:, 3]) / np.maximum(denominator, 1), np.nan))
    with np.errstate(all="ignore"):
        return np.nanmean(np.stack(values), 0) if values else np.full(count, np.nan)


def _ci(samples):
    samples = samples[np.isfinite(samples)]
    return [float(np.quantile(samples, .025)), float(np.quantile(samples, .975))] if samples.size else None


def evaluate(runs, args, extractor):
    from training import train_few_shot as trainer

    rows, sets, tiers = [], {}, {}
    for root, run in runs.items():
        cfg = trainer.load_config(None, **run["config"])
        predictors, _ = evaluate_few_shot.predictors_for(run["heads"], args, run["config"], args.device)
        corpora = dict(heldout=trainer.heldout_corpus(cfg, args.heldout_root, args.heldout_tiers))
        if args.seen:
            corpora = dict(seen=trainer.make_corpus(cfg), **corpora)
        for name, corpus in corpora.items():
            mission = trainer.mission_episodes(cfg, corpus, args.n_values, args.episodes, args.seed)
            for record in corpus.records:
                for change in record["changes"]:
                    if change.get("realized") and change.get("tier"):
                        tiers.setdefault(change["family"], change["tier"])
            run_tiers = sorted({tier for record in corpus.records for tier in record["corpus_tiers"]})
            sets[f"{Path(root).name}|{name}"] = dict(
                run=Path(root).name, set=name, scenes=len(corpus.records), patients=len(set(corpus.patients)),
                tiers=run_tiers, label_rule=cfg.label_rule, episodes=len(mission["items"]),
                missions=len({item["episode"]["task"].key for item in mission["items"]}),
                episodes_sha256=mission["sha256"])
            print(f"[heldout] {Path(root).name} {name}: {len(corpus.records)} scenes, "
                  f"{len(mission['items'])} episodes", flush=True)
            rows += [dict(row, set=name, run=Path(root).name) for row in few_shot_eval.run_episodes(
                mission["items"], corpus, mission["config"], extractor, predictors, args.thresholds,
                cfg.target_threshold, tag=name)]
    return rows, sets, tiers


def ladder_rows(runs, summary, rows, args):
    labels = [f"{threshold:g}" for threshold in args.thresholds]
    primary = f"{args.primary:g}"
    position = labels.index(primary)
    ladder = {}
    for name in summary["heldout"]:
        entry = dict(run=None, head=None, epoch=None)
        for run in runs.values():
            for label, row in run["provenance"].items():
                if name in (label, f"{label}_n0"):
                    entry.update(run=Path(row["run_root"]).name, head=row["head"], epoch=row["epoch"],
                                 support_free=name != label)
                    if name == label:
                        entry.update(training_numbers(row["run_root"], row["head"], row["epoch"]))
        samples = {}
        for set_name in SETS:
            result = summary.get(set_name, {}).get(name)
            if not result:
                continue
            entry[set_name] = result["score"][primary]
            entry[f"{set_name}_by_n"] = {size: (value or {}).get(primary) for size, value in result["by_n"].items()}
            if args.bootstrap:
                samples[set_name] = score_samples([row for row in rows if row["set"] == set_name
                                                   and row["predictor"] == name], position, args.bootstrap,
                                                  args.seed + SETS.index(set_name))
                entry[f"{set_name}_ci95"] = _ci(samples[set_name])
        held = summary["heldout"][name]["score"]
        scored = {label: value for label, value in held.items() if value is not None}
        if scored:
            best = max(scored, key=scored.get)
            entry["heldout_best"] = dict(threshold=best, dice=scored[best])
        if entry.get("seen") is not None and entry.get("heldout") is not None:
            entry["gap"] = dict(difference=entry["seen"] - entry["heldout"])
            if len(samples) == 2:
                entry["gap"]["ci95"] = _ci(samples["seen"] - samples["heldout"])
        ladder[name] = entry
    return ladder


# ---------------------------------------------------------------------------- outputs
def _f(value, digits=3):
    return "-" if value is None else f"{value:.{digits}f}"


def _ci_text(values):
    return "" if not values else f" ({values[0]:.3f}-{values[1]:.3f})"


def _gap_text(gap):
    if not gap or "difference" not in gap:
        return "-"
    interval = gap.get("ci95")
    return f"{gap['difference']:+.3f}" + ("" if not interval else f" ({interval[0]:+.3f} to {interval[1]:+.3f})")


def _best_text(best):
    return "-" if not best else f"{best['dice']:.3f} @{best['threshold']}"


def figures(report, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ladder = {name: row for name, row in report["ladder"].items() if not row.get("support_free")}
    if not ladder:
        return
    names = list(ladder)
    columns = [("train_dice", "training Dice (while training)", "#c9d1d9"), ("seen", "seen scenes", "#6e7781"),
               ("heldout", "held-out CTs", "#2a9d4b"), ("pathology_val", "pathology validation", "#7b3fa0")]
    figure, axis = plt.subplots(figsize=(max(7, 1.6 * len(names)), 4.2))
    width = 0.2
    for index, (key, label, color) in enumerate(columns):
        values = [ladder[name].get(key) for name in names]
        positions = np.arange(len(names)) + (index - 1.5) * width
        axis.bar(positions, [value or 0 for value in values], width, label=label, color=color)
        for position, name in zip(positions, names):
            interval = ladder[name].get(f"{key}_ci95")
            if interval and ladder[name].get(key) is not None:
                axis.errorbar(position, ladder[name][key], yerr=[[ladder[name][key] - interval[0]],
                                                                 [interval[1] - ladder[name][key]]],
                              color="k", capsize=2, linewidth=0.8)
    axis.set_xticks(np.arange(len(names)))
    axis.set_xticklabels(names, rotation=20, ha="right", fontsize=8)
    axis.set_ylabel(f"signed Dice (threshold {report['primary']})")
    axis.set_ylim(0, 1)
    axis.legend(fontsize=7, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.13))
    axis.grid(axis="y", alpha=0.3)
    figure.tight_layout()
    figure.savefig(output / "ladder.png", dpi=110)
    plt.close(figure)

    tiers = sorted({tier for set_name in SETS for result in report["summary"].get(set_name, {}).values()
                    for tier in result["by_tier"]})
    if not tiers:
        return
    figure, axes = plt.subplots(1, len(names), figsize=(3.4 * len(names), 3.4), squeeze=False)
    for axis, name in zip(axes[0], names):
        for index, set_name in enumerate(SETS):
            result = report["summary"].get(set_name, {}).get(name, {})
            values = [((result.get("by_tier", {}).get(tier) or {}).get("dice") or {}).get(report["primary"])
                      for tier in tiers]
            axis.bar(np.arange(len(tiers)) + (index - 0.5) * 0.38, [value or 0 for value in values], 0.38,
                     label=SET_NAMES[set_name], color=("#6e7781", "#2a9d4b")[index])
        axis.set_xticks(np.arange(len(tiers)))
        axis.set_xticklabels([tier_name(tier) for tier in tiers], fontsize=7, rotation=20, ha="right")
        axis.set_ylim(0, 1)
        axis.set_title(name, fontsize=9)
        axis.grid(axis="y", alpha=0.3)
    axes[0][0].legend(fontsize=7)
    figure.suptitle("Dice by change type (fine and family missions)", fontsize=9)
    figure.tight_layout()
    figure.savefig(output / "tiers.png", dpi=110)
    plt.close(figure)


def write_index(report, output):
    primary, ladder, summary = report["primary"], report["ladder"], report["summary"]
    names = list(ladder)
    lines = ["# Held-out training missions", "",
             "Fixed episodes of each run's own training missions (its tiers, label rule and mission weights; tight "
             "labels, real supports only), drawn by the training sampler on the run's training scenes (seen) and "
             "on scenes of validation-split CTs no run trains on (held-out); best_<head>.pt weights, no "
             f"augmentation. Score = signed Dice pooled over the queries per n (n {', '.join(map(str, report['n_values']))}), "
             f"mean over n, threshold {primary}; 95% CIs resample the episodes. seen - held-out = memorization of "
             "scenes / CTs. Training Dice and pathology validation are the run's own numbers at the head's best epoch "
             "(training Dice: training episodes while training; pathology validation: task-macro Dice on unseen "
             "pathology types), so compare gaps rather than single numbers across those columns.", "",
             "| run | set | change types | label rule | scenes | patients | episodes | missions |",
             "|---|---|---|---|---|---|---|---|"]
    for item in report["sets"].values():
        lines.append(f"| {item['run']} | {item['set']} | {', '.join(tier_name(t, code=True) for t in item['tiers'])} | "
                     f"{item['label_rule']} | {item['scenes']} | {item['patients']} | {item['episodes']} | "
                     f"{item['missions']} |")
    lines += ["", "## Seen, held-out, pathology validation", "", "![ladder](ladder.png)", "",
              "| head | best epoch | training Dice | seen | held-out (95% CI) | seen - held-out (95% CI) | held-out "
              "best threshold | pathology validation | held-out while training |", "|---|---|---|---|---|---|---|---|---|"]
    for name in names:
        row = ladder[name]
        epoch = "no supports" if row.get("support_free") else row.get("epoch")
        lines.append(f"| {name} | {epoch} | {_f(row.get('train_dice'))} | "
                     f"{_f(row.get('seen'))}{_ci_text(row.get('seen_ci95'))} | "
                     f"{_f(row.get('heldout'))}{_ci_text(row.get('heldout_ci95'))} | {_gap_text(row.get('gap'))} | "
                     f"{_best_text(row.get('heldout_best'))} | {_f(row.get('pathology_val'))} | "
                     f"{_f(row.get('heldout_while_training'))} |")
    sizes = report["n_values"]
    lines += ["", f"## By support size n (seen / held-out, threshold {primary})", "",
              "| head | " + " | ".join(f"n = {n}" for n in sizes) + " |", "|---|" + "---|" * len(sizes)]
    for name in names:
        seen_by_n, held_by_n = ladder[name].get("seen_by_n") or {}, ladder[name].get("heldout_by_n") or {}
        cells = [_f(seen_by_n.get("n%d" % n)) + " / " + _f(held_by_n.get("n%d" % n)) for n in sizes]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    lines += ["", "## Held-out by threshold", "", "| head | " + " | ".join(report["thresholds"]) + " |",
              "|---|" + "---|" * len(report["thresholds"])]
    for name in names:
        score = summary["heldout"][name]["score"]
        lines.append(f"| {name} | " + " | ".join(_f(score[label]) for label in report["thresholds"]) + " |")
    for title, key in (("mission level", "by_level"), ("change type (fine and family missions)", "by_tier"),
                       ("appearance direction", "by_direction")):
        groups = sorted({group for set_name in SETS for result in summary.get(set_name, {}).values()
                         for group in result[key]})
        if not groups:
            continue
        shown = [tier_name(group, code=True) if key == "by_tier" else group for group in groups]
        lines += ["", f"## By {title} (seen / held-out, threshold {primary})", "",
                  "| head | " + " | ".join(shown) + " |", "|---|" + "---|" * len(groups)]
        for name in names:
            cells = []
            for group in groups:
                values = [((summary.get(set_name, {}).get(name, {}).get(key, {}).get(group) or {}).get("dice")
                           or {}).get(primary) for set_name in SETS]
                cells.append(" / ".join(_f(value) for value in values))
            lines.append(f"| {name} | " + " | ".join(cells) + " |")
    if any(summary["heldout"][name]["by_tier"] for name in names):
        lines += ["", "![Dice by change type](tiers.png)"]
    families = sorted({family for result in summary["heldout"].values() for family in result["by_family"]},
                      key=lambda family: (report["tiers"].get(family, ""), family))
    if families:
        lines += ["", f"## Held-out by family (fine and family missions, threshold {primary}; in brackets seen)", "",
                  "| family | change type | " + " | ".join(names) + " |", "|---|---|" + "---|" * len(names)]
        for family in families:
            cells = []
            for name in names:
                held = summary["heldout"][name]["by_family"].get(family)
                seen = summary.get("seen", {}).get(name, {}).get("by_family", {}).get(family)
                value = lambda item: None if not item else (item["dice"] or {}).get(primary)  # noqa: E731
                cells.append("-" if not held else f"{_f(value(held))} ({_f(value(seen))}), {held['episodes']} ep.")
            lines.append(f"| {family} | {tier_name(report['tiers'].get(family, '-'), code=True)} | "
                         + " | ".join(cells) + " |")
    (output / "index.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--heads", nargs="+", required=True, help="label=<run folder or name>:<head>")
    parser.add_argument("--runs_root", default=".")
    parser.add_argument("--heldout_root", required=True, help="Corpus of validation-split CTs (--split val)")
    parser.add_argument("--heldout_tiers", nargs="+", help="Held-out tiers for every run (default: each run's own)")
    parser.add_argument("--output", required=True)
    parser.add_argument("--n_values", nargs="+", type=int, default=[1, 4, 16])
    parser.add_argument("--episodes", type=int, default=200, help="Episodes per n and set")
    parser.add_argument("--thresholds", nargs="+", type=float, default=[0.1, 0.2, 0.3, 0.5, 0.75])
    parser.add_argument("--primary", type=float, default=0.5, help="Threshold of the headline numbers")
    parser.add_argument("--seen", action=argparse.BooleanOptionalAction, default=True,
                        help="Also score the run's own training scenes")
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--precision", default="bf16", choices=("fp32", "bf16"))
    parser.add_argument("--chunk", type=int, default=32)
    parser.add_argument("--cache_pairs", type=int, default=1200)
    parser.add_argument("--seed", type=int, default=20261208)
    args = parser.parse_args(argv)
    if args.primary not in args.thresholds:
        parser.error("--primary must be one of --thresholds")
    args.training_free, args.finetune_steps, args.arm_a_checkpoint = False, 0, None
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    runs = load_runs(parse_heads(args.heads, args.runs_root), args.device)
    extractor = evaluate_few_shot.make_extractor(next(iter(runs.values()))["config"], args)
    rows, sets, tiers = evaluate(runs, args, extractor)
    summary = {set_name: few_shot_eval.summarize_episodes([row for row in rows if row["set"] == set_name],
                                                          args.thresholds, tiers)
               for set_name in SETS if any(row["set"] == set_name for row in rows)}
    report = dict(heads={label: row for run in runs.values() for label, row in run["provenance"].items()},
                  heldout_root=str(args.heldout_root), n_values=list(args.n_values), episodes_per_n=args.episodes,
                  thresholds=[f"{threshold:g}" for threshold in args.thresholds], primary=f"{args.primary:g}",
                  bootstrap=args.bootstrap, seed=args.seed, sets=sets, tiers=tiers, summary=summary)
    report["ladder"] = ladder_rows(runs, summary, rows, args)
    figures(report, output)
    (output / "summary.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    write_index(report, output)
    print(f"[heldout] {output / 'index.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
