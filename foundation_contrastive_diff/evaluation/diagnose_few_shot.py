"""Diagnose a few-shot run: do the heads predict anything, on training episodes and on validation?

Read-only (loads <run_root>/last.pt); safe to run on the same GPU while training continues.
Per arm and domain (training episodes by task level / validation selection entries) it reports:
  - pooled signed Dice at several prediction thresholds (0.5 is the selection threshold), which separates
    "predicts nothing" from "predicts below 0.5";
  - the fraction of pixels with |p(positive) - p(negative)| > 0.5 and the per-image max |signed|;
  - GT foreground fraction and image intensity statistics of both domains (domain gap);
and saves diagnose.png with training queries and validation pairs in the model frame (orientation check).

    python -m evaluation.diagnose_few_shot --config configs/few_shot_6_9_12.yaml --output <dir>
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from datasets.episodes import EpisodeDataset, SceneCorpus
from evaluation import few_shot_eval, few_shot_manifests
from models import signed_change_map
from models.few_shot_head import FewShotChangeHead, grid_labels
from training import train_few_shot as trainer

THRESHOLDS = (0.05, 0.1, 0.2, 0.3, 0.4, 0.5)


class Stats:
    def __init__(self):
        self.counts = {threshold: np.zeros(6, np.int64) for threshold in THRESHOLDS}
        self.active, self.peak, self.foreground = [], [], []

    def add(self, prediction, target, ignore, cutoff):
        for index in range(prediction.shape[0]):
            signed, reference, ignored = prediction[index], target[index], ignore[index]
            for threshold in THRESHOLDS:
                self.counts[threshold] += few_shot_eval.signed_counts(signed, reference, ignored, threshold, cutoff)
            self.active.append(float((signed.abs() > 0.5).float().mean()))
            self.peak.append(float(signed.abs().max()))
            self.foreground.append(float((reference.abs() > cutoff).float().mean()))

    def summary(self):
        dice = {f"{threshold:g}": few_shot_eval.pooled_dice(counts) for threshold, counts in self.counts.items()}
        return dict(images=len(self.peak),
                    dice_by_threshold={key: None if value is None else round(value, 4) for key, value in dice.items()},
                    active_fraction_mean=round(float(np.mean(self.active)), 5),
                    peak_abs_median=round(float(np.median(self.peak)), 3),
                    peak_abs_p90=round(float(np.quantile(self.peak, 0.9)), 3),
                    gt_foreground_mean=round(float(np.mean(self.foreground)), 5))


def load_heads(cfg, checkpoint, arms):
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    heads = {}
    for arm in arms:
        head = FewShotChangeHead(**trainer.head_spec(cfg, arm)["kwargs"])
        head.load_state_dict(state["branches"][arm]["head"])
        heads[arm] = head.to(cfg.device).eval()
    return heads, state.get("epoch")


@torch.no_grad()
def run_heads(heads, query, support, labels):
    predictions = {}
    for arm, head in heads.items():
        arguments = (*query,) + ((support[0], support[1], labels) if support is not None and arm != "none" else ())
        predictions[arm] = signed_change_map(head(*arguments)).float().cpu()
    return predictions


def _image_stats(images):
    flat = images.flatten(1).float()
    return flat.mean(1).tolist(), flat.std(1).tolist()


def diagnose(cfg, run_root, backbone, checkpoint=None, arms=None, episodes=24, val_n=4, val_queries=8,
             output=None, seed=0):
    run_root = Path(run_root)
    arms = list(arms or cfg.arms)
    heads, epoch = load_heads(cfg, checkpoint or run_root / "last.pt", arms)
    extractor = few_shot_eval.TokenExtractor(backbone, cfg.device, cfg.precision, cfg.extract_chunk, cache_items=0)
    stats = defaultdict(Stats)
    intensity = defaultdict(lambda: ([], []))
    examples = dict(train=[], val=[])
    shown = arms[0] if "fsdiff" not in arms else "fsdiff"

    corpus = SceneCorpus(cfg.corpus_root, tuple(cfg.corpus_tiers), cfg.corpus_store)
    dataset = EpisodeDataset(corpus, trainer.episode_config(cfg), episodes, seed=cfg.seed + 7919 + seed)
    for index in range(episodes):
        batch = dataset[index]
        query, support = trainer.episode_tokens(batch, extractor, augment=False)
        labels = (grid_labels(batch["support_gt"], batch["support_ignore"], cfg.target_threshold, cfg.grid)
                  .to(cfg.device) if support is not None else None)
        predictions = run_heads(heads, query, support, labels)
        for arm, prediction in predictions.items():
            for domain in ("train", f"train_{batch['level']}"):
                stats[(arm, domain)].add(prediction, batch["query_gt"], batch["query_ignore"], cfg.target_threshold)
        means, stds = _image_stats(batch["query_prior"])
        intensity["train"][0].extend(means)
        intensity["train"][1].extend(stds)
        if len(examples["train"]) < 3:
            examples["train"].append((f"train {batch['task']} n={batch['n']}", batch["query_prior"][0, 0],
                                      batch["query_curr"][0, 0], batch["query_gt"][0, 0],
                                      predictions[shown][0, 0]))

    manifest = few_shot_manifests.read_manifest(run_root / "val_selection_manifest.json")
    sizes = sorted({entry["n"] for entry in manifest["entries"]})
    chosen_n = max([size for size in sizes if size <= val_n] or sizes[:1])
    first = {}
    for entry in manifest["entries"]:
        if entry["n"] == chosen_n and entry["queries"] and entry["task"] not in first:
            first[entry["task"]] = entry
    source = few_shot_eval.SyntheticPairSource(cfg.val_dataset_root, "val", cfg.val_store,
                                               cfg.rotation_k, cfg.flip_horizontal)
    task_foreground = {}
    for task, entry in sorted(first.items()):
        bundle = few_shot_eval.SupportBundle(entry["support"], extractor, source.item)
        keys = entry["queries"][:val_queries]
        query = extractor.pairs(keys, source.item)
        items = [source.item(key) for key in keys]
        target = torch.stack([item[2] for item in items])
        ignore = torch.stack([item[3] for item in items])
        predictions = run_heads(heads, query, bundle.tokens, bundle.labels)
        for arm, prediction in predictions.items():
            stats[(arm, "val")].add(prediction, target, ignore, cfg.target_threshold)
        task_foreground[task] = round(float((target.abs() > cfg.target_threshold).float().mean()), 5)
        means, stds = _image_stats(torch.stack([item[0] for item in items]))
        intensity["val"][0].extend(means)
        intensity["val"][1].extend(stds)
        if len(examples["val"]) < 3:
            examples["val"].append((f"val {task} n={chosen_n}", items[0][0][0], items[0][1][0], items[0][2][0],
                                    predictions[shown][0, 0]))

    report = dict(checkpoint_epoch=epoch, arms=arms, train_episodes=episodes, val_n=chosen_n,
                  val_tasks=len(first), val_task_gt_foreground=task_foreground,
                  image_intensity={domain: dict(mean=round(float(np.mean(values[0])), 3),
                                                std=round(float(np.mean(values[1])), 3))
                                   for domain, values in intensity.items()},
                  stats={f"{arm}|{domain}": item.summary() for (arm, domain), item in sorted(stats.items())})
    if output:
        output = Path(output)
        output.mkdir(parents=True, exist_ok=True)
        (output / "diagnose.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
        plot_examples(examples["train"] + examples["val"], shown, output / "diagnose.png")
    return report


def plot_examples(examples, arm, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(len(examples), 4, figsize=(12, 3 * len(examples)), squeeze=False)
    for row, (title, prior, current, gt, prediction) in enumerate(examples):
        scale = max(float(gt.abs().max()), 1e-3)
        panels = ((prior, "gray", 0, 1, f"{title}\nprior"), (current, "gray", 0, 1, "current"),
                  (gt, "seismic", -scale, scale, f"GT (max {scale:.3f})"),
                  (prediction, "seismic", -1, 1, f"{arm} p(+)-p(-)"))
        for column, (image, cmap, low, high, label) in enumerate(panels):
            axes[row, column].imshow(image.numpy(), cmap=cmap, vmin=low, vmax=high)
            axes[row, column].set_title(label, fontsize=8)
            axes[row, column].axis("off")
    figure.tight_layout()
    figure.savefig(path, dpi=80)
    plt.close(figure)


def print_table(report):
    print(f"checkpoint epoch {report['checkpoint_epoch']}, val n={report['val_n']}, "
          f"image intensity {report['image_intensity']}")
    print("val GT foreground per task:", report["val_task_gt_foreground"])
    header = "  ".join(f"t{key:>4}" for key in (f"{threshold:g}" for threshold in THRESHOLDS))
    print(f"{'arm|domain':28s} {'imgs':>4} {'gt_fg':>7} {'act>.5':>7} {'peak50':>6} {'peak90':>6}  dice @ {header}")
    for key, row in report["stats"].items():
        dice = "  ".join("    -" if value is None else f"{value:5.3f}" for value in row["dice_by_threshold"].values())
        print(f"{key:28s} {row['images']:4d} {row['gt_foreground_mean']:7.4f} {row['active_fraction_mean']:7.4f} "
              f"{row['peak_abs_median']:6.3f} {row['peak_abs_p90']:6.3f}  {dice}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--checkpoint", help="Default: <run_root>/last.pt")
    parser.add_argument("--arms", nargs="*")
    parser.add_argument("--episodes", type=int, default=24)
    parser.add_argument("--val_n", type=int, default=4)
    parser.add_argument("--val_queries", type=int, default=8)
    parser.add_argument("--device")
    args = parser.parse_args(argv)
    cfg = trainer.load_config(args.config, device=args.device)
    report = diagnose(cfg, cfg.run_root, trainer.make_backbone(cfg), args.checkpoint, args.arms, args.episodes,
                      args.val_n, args.val_queries, args.output)
    print_table(report)
    print(f"[diagnose] {Path(args.output) / 'diagnose.json'} and diagnose.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
