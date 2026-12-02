"""Episode statistics of few-shot configs (CPU only, no backbone), to check episode settings before a long run.

    python -m training.episode_stats --config configs/few_shot_6_9_12_combined.yaml \
        configs/few_shot_6_9_12_run6_coarse_union.yaml [--episodes 300] [--val_queries 256]

Per mission level (fine / family / compartment / any, and all): share of episodes, query target area
(fraction of the image with |GT| > target_threshold, ignore excluded; mean over all queries and over the
non-empty ones), share of empty queries and of coarse (ellipse-style) episodes, share of supports that are
no-change pairs and of queries that are no-change pairs. The synthetic validation
queries (selection manifest) are printed once as the reference the episodes should approach.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from datasets.episodes import LEVELS, EpisodeDataset
from evaluation import few_shot_eval, few_shot_manifests
from training import train_few_shot as trainer


def _area(gt, ignore, threshold):
    """Per-image fraction of valid pixels with |gt| > threshold."""
    changed = (gt.abs() > threshold) & ~ignore
    return changed.flatten(1).float().mean(1).tolist()


def _summary(values, total_episodes):
    areas = np.array(values["area"], np.float64)
    nonempty = areas[areas > 0]
    mean = lambda key: float(np.mean(values[key])) if values.get(key) else None
    return dict(episodes=len(values["coarse"]), episode_share=len(values["coarse"]) / max(total_episodes, 1),
                queries=int(areas.size), target_area_mean=float(areas.mean()) if areas.size else None,
                nonempty_area_mean=float(nonempty.mean()) if nonempty.size else None,
                nonempty_area_median=float(np.median(nonempty)) if nonempty.size else None,
                empty_query_share=float((areas == 0).mean()) if areas.size else None,
                coarse_share=mean("coarse"), empty_support_share=mean("empty_supports"),
                nochange_query_share=mean("nochange_queries"))


def episode_stats(cfg, episodes=300, max_support=4, seed=0):
    """Query statistics of `episodes` training episodes of cfg. Supports are capped at max_support for speed;
    query targets and coarse labels do not depend on the support size."""
    corpus = trainer.make_corpus(cfg)
    dataset = EpisodeDataset(corpus, trainer.episode_config(cfg, max_support=max_support), episodes,
                             seed=cfg.seed + seed, nochange=trainer.make_nochange(cfg))
    rows = defaultdict(lambda: dict(area=[], coarse=[], empty_supports=[], nochange_queries=[]))
    for index in range(episodes):
        batch = dataset[index]
        areas = _area(batch["query_gt"], batch["query_ignore"], cfg.target_threshold)
        for key in (batch["level"], "all"):
            rows[key]["area"].extend(areas)
            rows[key]["coarse"].append(float(batch["coarse"]))
            rows[key]["empty_supports"].append(batch["empty_supports"] / max(1, batch["n"]))
            rows[key]["nochange_queries"].append(batch["nochange_queries"] / len(areas))
    return {key: _summary(rows[key], episodes) for key in (*LEVELS, "all") if key in rows}


def val_stats(cfg, run_root, queries=256):
    """Target area of the synthetic validation queries of the run's selection manifest."""
    path = Path(run_root) / "val_selection_manifest.json"
    if not path.is_file() or not cfg.val_dataset_root:
        return None
    manifest = few_shot_manifests.read_manifest(path)
    keys = sorted({key for entry in manifest["entries"] for key in entry["queries"]})
    keys = [keys[index] for index in np.linspace(0, len(keys) - 1, min(queries, len(keys))).astype(int)]
    source = few_shot_eval.SyntheticPairSource(cfg.val_dataset_root, "val", cfg.val_store, cfg.rotation_k,
                                               cfg.flip_horizontal)
    areas = []
    for key in keys:
        _, _, gt, ignore = source.item(key)
        areas.extend(_area(gt, ignore, cfg.target_threshold))
    return _summary(dict(area=areas, coarse=[0.0] * len(keys)), len(keys))


def _cell(value, percent=False):
    if value is None:
        return "-"
    return f"{100 * value:.2f}%" if percent else f"{value:.2f}"


def print_table(name, stats):
    print(f"\n{name}")
    print(f"{'level':12s} {'episodes':>8s} {'share':>6s} {'area mean':>10s} {'nonempty mean':>14s} "
          f"{'nonempty med':>13s} {'empty q':>8s} {'coarse':>7s} {'empty sup':>10s} {'no-chg q':>9s}")
    for level, row in stats.items():
        print(f"{level:12s} {row['episodes']:8d} {_cell(row['episode_share']):>6s} "
              f"{_cell(row['target_area_mean'], True):>10s} "
              f"{_cell(row['nonempty_area_mean'], True):>14s} {_cell(row['nonempty_area_median'], True):>13s} "
              f"{_cell(row['empty_query_share']):>8s} {_cell(row['coarse_share']):>7s} "
              f"{_cell(row.get('empty_support_share'), True):>10s} {_cell(row.get('nochange_query_share'), True):>9s}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--config", nargs="+", required=True)
    parser.add_argument("--episodes", type=int, default=300)
    parser.add_argument("--val_queries", type=int, default=256, help="0 skips the validation reference")
    args = parser.parse_args(argv)
    configs = [(path, trainer.load_config(path, device="cpu")) for path in args.config]
    if args.val_queries:  # the first run that already has a selection manifest
        reference = next((stats for stats in (val_stats(cfg, cfg.run_root, args.val_queries) for _, cfg in configs)
                          if stats is not None), None)
        if reference is not None:
            print_table("synthetic validation queries (selection manifest)", dict(val=reference))
    for path, cfg in configs:
        print_table(f"{path}: label_mode {cfg.label_mode} (coarse_prob {cfg.coarse_prob}), level_weights "
                    f"{list(cfg.level_weights)}", episode_stats(cfg, args.episodes))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
