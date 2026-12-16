"""Label-convention audit of the scene corpus (CPU; reads the scene manifests only): are the training labels
consistent within each mission?

Every realized change has a timepoint mode (appear / progress: present in the current image; resolve / regress:
present in the prior) and a density footprint (pixels brighter / darker in the current image: positive_area /
negative_area of its map). Three labeling rules are compared:

  density      every pixel labeled by its density change (run 2)
  meaning      the config's semantic_families labeled + / - over the whole change by appearance / disappearance,
               the other families by density (runs 3-6)
  meaning_all  every family labeled by appearance / disappearance of its own change (T1 included)
  pure         like meaning_all, and every mission also carries the appearance direction (dense: appearing
               brightens / lucent: appearing darkens), so no mission mixes the two; two-sided changes (density
               "mixed", e.g. shifts) are no mission (episodes.pure_label, label_rule "pure")

The appearance sign of a change is its mode's sign (appear / progress +, resolve / regress -) times the family's
direction (episodes.PATHOLOGY_DIRECTION: heart enlargement, diaphragm elevation). Per rule:

  image conflict       labeled pixels whose sign differs from their density change (a darkening labeled +)
  appearance conflict  labeled pixels whose sign differs from the appearance sign of their change
  image mixing         within one mission, the minority share of the + labels (and of the - labels) between
                       brightening and darkening pixels: the supports of the mission disagree in image terms
  appearance mixing    the same between appearing and disappearing changes

Missions are the sampler's task keys (fine: family + sign, family, compartment + sign, any), weighted like the
sampler: level weight, uniform over the eligible tasks of a level (scenes from >= 2 patients), area within a task.

    python -m training.sign_audit --config configs/few_shot_6_9_12_combined.yaml --output <dir>
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from data_generation.supervoxel_tasks import tier_name
from datasets.episodes import LEVELS, Task, _semantic_sign, pure_label

RULES = ("density", "meaning", "meaning_all", "pure")
POSITIVE, NEGATIVE = 0, 1  # index of + / - in the [label, image, appearance] cells


def load_scenes(corpus_root, extra_roots, tiers):
    """Train-split scene records whose tiers are allowed (like SceneCorpus); missing manifests are reported."""
    scenes, missing = [], []
    allowed = set(tiers)
    for root in [Path(corpus_root)] + [Path(extra) for extra in extra_roots or ()]:
        path = root / "manifest_scenes.jsonl"
        if not path.is_file():
            missing.append(str(root))
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                record = json.loads(line)
                if set(record["corpus_tiers"]) <= allowed and record.get("split") == "train":
                    scenes.append(record)
    return scenes, missing


def label_change(change, rule, semantic):
    """(mission sign, appearance direction or None, cells [label, image, appearance] of its labeled area); None if
    the change has no appearance sign (e.g. stable) or is no mission (pure rule: two-sided changes)."""
    try:
        appearance = _semantic_sign(change)
    except ValueError:
        return None
    bright, dark = float(change.get("positive_area", 0)), float(change.get("negative_area", 0))
    shown = POSITIVE if appearance > 0 else NEGATIVE
    cells = np.zeros((2, 2, 2))
    direction = None
    if rule == "pure":
        mission, _, direction = pure_label(change)
        if not mission:
            return None
    if rule in ("meaning_all", "pure") or (rule == "meaning" and change["family"] in semantic):
        cells[shown, POSITIVE, shown], cells[shown, NEGATIVE, shown] = bright, dark
        return ("positive" if appearance > 0 else "negative"), direction, cells
    cells[POSITIVE, POSITIVE, shown], cells[NEGATIVE, NEGATIVE, shown] = bright, dark
    return change["gt_sign"], None, cells


def conflicts(cells):
    total = cells.sum()
    if not total:
        return dict(area=0.0, image_conflict=None, appearance_conflict=None, image_mixing=None, appearance_mixing=None)
    image = (cells[POSITIVE, NEGATIVE].sum() + cells[NEGATIVE, POSITIVE].sum()) / total
    appearance = (cells[POSITIVE, :, NEGATIVE].sum() + cells[NEGATIVE, :, POSITIVE].sum()) / total
    image_minority = sum(min(cells[label, POSITIVE].sum(), cells[label, NEGATIVE].sum()) for label in (0, 1))
    appearance_minority = sum(min(cells[label, :, POSITIVE].sum(), cells[label, :, NEGATIVE].sum()) for label in (0, 1))
    return dict(area=float(total), image_conflict=float(image), appearance_conflict=float(appearance),
                image_mixing=float(image_minority / total), appearance_mixing=float(appearance_minority / total))


def audit(scenes, rule, semantic, level_weights):
    by_family, missions, patients = defaultdict(lambda: np.zeros((2, 2, 2))), defaultdict(lambda: np.zeros((2, 2, 2))), defaultdict(set)
    counts = defaultdict(int)
    excluded = realized = 0
    for record in scenes:
        for change in record["changes"]:
            if not change.get("realized"):
                continue
            realized += 1
            labeled = label_change(change, rule, semantic)
            if labeled is None:
                excluded += 1
                continue
            sign, direction, cells = labeled
            mode = change.get("timepoint")
            by_family[(change.get("tier"), change["family"], mode)] += cells
            counts[(change.get("tier"), change["family"], mode)] += 1
            relabeled = dict(change, gt_sign=sign, appearance_direction=direction)
            for level in LEVELS:
                key = Task.from_change(level, relabeled).key
                missions[key] += cells
                patients[key].add(record["patient_key"])
    eligible = {key for key, seen in patients.items() if len(seen) >= 2}
    per_level = {level: [key for key in eligible if key.startswith(level + "|")] for level in LEVELS}
    weights = {key: level_weights[index] / len(per_level[level])
               for index, level in enumerate(LEVELS) for key in per_level[level]}
    mission_rows = {key: dict(conflicts(missions[key]), weight=weights[key]) for key in sorted(eligible)}
    summary = {}
    for name in ("image_conflict", "appearance_conflict", "image_mixing", "appearance_mixing"):
        rows = [row for row in mission_rows.values() if row[name] is not None]
        total = sum(row["weight"] for row in rows)
        summary[name] = float(sum(row["weight"] * row[name] for row in rows) / total) if total else None
    levels = {}
    for level, keys in per_level.items():
        rows = [mission_rows[key] for key in keys]
        levels[level] = {name: float(np.mean([row[name] for row in rows if row[name] is not None]))
                         if any(row[name] is not None for row in rows) else None
                         for name in ("image_conflict", "appearance_conflict", "image_mixing", "appearance_mixing")}
        levels[level]["tasks"] = len(keys)
    families = {"|".join(str(part) for part in key): dict(conflicts(cells), changes=counts[key],
                                                         brighter=float(cells[:, POSITIVE].sum() / max(cells.sum(), 1)))
                for key, cells in sorted(by_family.items(), key=lambda item: tuple(str(part) for part in item[0]))}
    return dict(summary=summary, levels=levels, families=families, missions=mission_rows,
                changes=dict(realized=realized, not_labeled=excluded))


def _pct(value):
    return "-" if value is None else f"{100 * value:.1f}%"


def write_index(report, output):
    lines = ["# Label-convention audit of the training corpus", "",
             f"Config `{report['config']}`: tiers {report['tiers']}, {report['scenes']} train scenes"
             + (f"; manifests not found (not included): {report['missing']}" if report["missing"] else "") + ".",
             "", "Rules: **density** = every pixel by its density change (run 2); **meaning** = the config's "
             f"semantic families ({len(report['semantic'])}) by appearance / disappearance over the whole change, the "
             "others by density (runs 3-6); **meaning_all** = every family by appearance / disappearance of its own "
             "change; **pure** = meaning_all with every mission split by appearance direction (dense / lucent) and "
             "two-sided changes (shifts) never a mission. Appearance sign = timepoint mode (appear / progress +, "
             "resolve / regress -) x family direction.",
             "", "Image conflict = labeled pixels whose sign differs from their density change; appearance conflict = "
             "labeled pixels whose sign differs from their change's appearance; image / appearance mixing = inside one "
             "mission, the minority share of + (and of -) labels between brightening / darkening pixels, or between "
             "appearing / disappearing changes. Weighted like the sampler (level weights, uniform over the tasks of a "
             "level, area within a task).", "",
             "## Summary (sampler-weighted)", "",
             "| rule | image conflict | appearance conflict | mission image mixing | mission appearance mixing "
             "| realized changes not labeled |",
             "|---|---|---|---|---|---|"]
    for rule, result in report["rules"].items():
        row, changes = result["summary"], result["changes"]
        lines.append(f"| {rule} | {_pct(row['image_conflict'])} | {_pct(row['appearance_conflict'])} "
                     f"| {_pct(row['image_mixing'])} | {_pct(row['appearance_mixing'])} "
                     f"| {changes['not_labeled']} of {changes['realized']} |")
    lines += ["", "## By mission level (mean over the tasks of the level)", "",
              "| rule | level | tasks | image conflict | appearance conflict | image mixing | appearance mixing |",
              "|---|---|---|---|---|---|---|"]
    for rule, result in report["rules"].items():
        for level, row in result["levels"].items():
            lines.append(f"| {rule} | {level} | {row['tasks']} | {_pct(row['image_conflict'])} "
                         f"| {_pct(row['appearance_conflict'])} | {_pct(row['image_mixing'])} "
                         f"| {_pct(row['appearance_mixing'])} |")
    density, meaning = report["rules"]["density"]["families"], report["rules"]["meaning"]["families"]
    lines += ["", "## Per family and timepoint mode", "",
              "Brighter = share of the change's area that brightens in the current image. Under **density** the "
              "appearance conflict is the share labeled against the change's appearance; under **meaning** (semantic "
              "families) the image conflict is the share labeled against the density change.", "",
              "| change type | family | mode | changes | brighter | density: appearance conflict | meaning: image conflict |",
              "|---|---|---|---|---|---|---|"]
    for key, row in density.items():
        tier, family, mode = key.split("|")
        other = meaning.get(key, {})
        lines.append(f"| {tier_name(tier, code=True)} | {family} | {mode} | {row['changes']} | {_pct(row['brighter'])} "
                     f"| {_pct(row['appearance_conflict'])} | {_pct(other.get('image_conflict'))} |")
    for rule, result in report["rules"].items():
        ranked = sorted(result["missions"].items(), key=lambda item: -item[1]["weight"] * max(
            item[1]["image_mixing"] or 0, item[1]["appearance_mixing"] or 0))[:15]
        lines += ["", f"## {rule}: most mixed missions (weight x mixing)", "",
                  "| mission | sampler weight | image mixing | appearance mixing |", "|---|---|---|---|"]
        for key, row in ranked:
            lines.append(f"| {key.replace('|', ' / ')} | {100 * row['weight']:.2f}% | {_pct(row['image_mixing'])} "
                         f"| {_pct(row['appearance_mixing'])} |")
    (output / "index.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv=None):
    from training import train_few_shot as trainer

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    cfg = trainer.load_config(args.config)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    scenes, missing = load_scenes(cfg.corpus_root, cfg.extra_corpus_roots, cfg.corpus_tiers)
    semantic = set(cfg.semantic_families)
    report = dict(config=str(args.config), tiers=list(cfg.corpus_tiers), scenes=len(scenes), missing=missing,
                  semantic=sorted(semantic),
                  rules={rule: audit(scenes, rule, semantic, list(cfg.level_weights)) for rule in RULES})
    (output / "summary.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    write_index(report, output)
    print(f"[sign audit] {output / 'index.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
