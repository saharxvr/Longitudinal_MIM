"""Diagnose a few-shot run: do the heads predict anything, on training episodes and on validation?

Read-only (loads <run_root>/last.pt); safe to run on the same GPU while training continues.
Per arm and domain (training episodes by task level / validation selection entries) it reports:
  - pooled signed Dice at several prediction thresholds (0.5 is the selection threshold), which separates
    "predicts nothing" from "predicts below 0.5";
  - the fraction of pixels with |p(positive) - p(negative)| > 0.5 and the per-image max |signed|;
  - GT foreground fraction and image intensity statistics of both domains (domain gap);
and saves diagnose.png with training queries and validation pairs in the model frame (orientation check).
For the validation tasks it also breaks the Dice error down (val_errors / diagnose_val_tasks.png):
predicted vs GT area, pixel precision/recall, recall on the strong core (GT > 0.05) vs the faint rim,
wrong-sign pixels, predictions off any change, and the fraction of GT regions found at all.

    python -m evaluation.diagnose_few_shot --config configs/few_shot_6_9_12.yaml --output <dir>
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage as ndi

from datasets.episodes import EpisodeDataset, SceneCorpus
from evaluation import few_shot_eval, few_shot_manifests
from models import signed_change_map
from models.few_shot_head import FewShotChangeHead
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


class TaskErrors:
    """Why pooled Dice is low on one validation task: size, placement, sign, faint rim, whole regions."""

    def __init__(self):
        self.sums = defaultdict(float)

    def add(self, prediction, target, ignore, cutoff, threshold=0.5, strong=0.05, min_component=50):
        eight = np.ones((3, 3), int)
        sums = self.sums
        for index in range(prediction.shape[0]):
            signed, reference = prediction[index, 0].numpy(), target[index, 0].float().numpy()
            valid = ~ignore[index, 0].numpy()
            gt = {1: (reference > cutoff) & valid, -1: (reference < -cutoff) & valid}
            core = {1: (reference > strong) & valid, -1: (reference < -strong) & valid}
            predicted = {1: (signed > threshold) & valid, -1: (signed < -threshold) & valid}
            sums["pixels"] += float(valid.sum())
            for sign in (1, -1):
                rim = gt[sign] & ~core[sign]
                for key, value in (("gt", gt[sign]), ("predicted", predicted[sign]),
                                   ("hit", gt[sign] & predicted[sign]), ("core", core[sign]),
                                   ("core_hit", core[sign] & predicted[sign]), ("rim", rim),
                                   ("rim_hit", rim & predicted[sign]), ("wrong_sign", gt[sign] & predicted[-sign]),
                                   ("off_change", predicted[sign] & ~gt[1] & ~gt[-1])):
                    sums[key] += float(value.sum())
                for name, mask, other in (("gt_regions", gt[sign], predicted[sign]),
                                          ("predicted_regions", predicted[sign], gt[sign])):
                    labels, count = ndi.label(mask, eight)
                    if not count:
                        continue
                    index_range = np.arange(1, count + 1)
                    large = ndi.sum(mask, labels, index_range) > min_component
                    touched = ndi.maximum(other, labels, index_range) > 0
                    sums[name] += float(large.sum())
                    sums[f"{name}_found"] += float((large & touched).sum())

    def summary(self):
        s = self.sums

        def ratio(numerator, denominator):
            return round(s[numerator] / s[denominator], 3) if s[denominator] else None

        result = dict(gt_area=round(s["gt"] / s["pixels"], 4), predicted_area=round(s["predicted"] / s["pixels"], 4),
                      dice=round(2 * s["hit"] / (s["gt"] + s["predicted"]), 3) if s["gt"] + s["predicted"] else None,
                      precision=ratio("hit", "predicted"), recall=ratio("hit", "gt"),
                      core_recall=ratio("core_hit", "core"), rim_recall=ratio("rim_hit", "rim"),
                      faint_fraction=ratio("rim", "gt"), wrong_sign=ratio("wrong_sign", "predicted"),
                      off_change=ratio("off_change", "predicted"),
                      gt_regions_found=ratio("gt_regions_found", "gt_regions"),
                      predicted_regions_on_change=ratio("predicted_regions_found", "predicted_regions"))
        result["verdict"] = verdict(result)
        return result


def verdict(row):
    """Coarse label of the dominant error (heuristic; read the numbers)."""
    if row["recall"] is None:
        return "no GT"
    if not row["predicted_area"]:
        return "predicts nothing"
    if row["wrong_sign"] and row["wrong_sign"] > 0.2:
        return "wrong sign"
    if (row["gt_regions_found"] or 0) < 0.5 and (row["precision"] or 0) < 0.3:
        return "wrong place"
    if row["predicted_area"] < 0.6 * row["gt_area"] and (row["precision"] or 0) >= 0.5:
        return "too small"
    if row["predicted_area"] > 1.6 * row["gt_area"] and (row["precision"] or 0) < 0.5:
        return "too large"
    return "partial overlap"


def load_heads(cfg, checkpoint, names=None):
    """Heads of <run>/last.pt by branch name (arm, or arm_values in combined runs), each tagged with its
    label values; the EMA weights when the run averages them (ema_decay > 0)."""
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    heads = {}
    for name, arm, values in trainer.branch_list(cfg):
        if names and name not in names:
            continue
        head = FewShotChangeHead(**trainer.head_spec(cfg, arm, values)["kwargs"])
        saved = state["branches"][name]
        head.load_state_dict(saved["ema"] if saved.get("ema") is not None else saved["head"])  # the validated weights
        head.label_values = values
        heads[name] = head.to(cfg.device).eval()
    return heads, state.get("epoch")


@torch.no_grad()
def run_heads(heads, query, support, labels_for, magnitudes=None):
    """Signed class maps per head; labels_for(label_values) encodes the supports for a head. With a
    magnitudes dict also each head's strength output (if it has one)."""
    predictions = {}
    for name, head in heads.items():
        use = support is not None and head.matching != "none"
        arguments = (*query,) + ((support[0], support[1], labels_for(head.label_values)) if use else ())
        logits, aux = head(*arguments, return_aux=True)
        predictions[name] = signed_change_map(logits).float().cpu()
        if magnitudes is not None and "magnitude" in aux:
            magnitudes[name] = aux["magnitude"].float().cpu()
    return predictions


class MagnitudeErrors:
    """Strength output vs the continuous validation GT (gt / magnitude_scale, clipped)."""

    def __init__(self):
        self.sums = defaultdict(float)
        self.pairs = []

    def add(self, magnitude, target, ignore, threshold, scale):
        reference = (target / scale).clamp(-1, 1) * (target.abs() > threshold)
        valid = ~ignore
        changed = valid & (target.abs() > threshold)
        self.sums["error"] += float(((magnitude - reference).abs() * valid).sum())
        self.sums["pixels"] += float(valid.sum())
        self.sums["changed_error"] += float(((magnitude - reference).abs() * changed).sum())
        self.sums["changed"] += float(changed.sum())
        if changed.any():
            self.pairs.append((magnitude[changed].numpy(), reference[changed].numpy()))

    def summary(self):
        s = self.sums
        predicted = np.concatenate([item[0] for item in self.pairs]) if self.pairs else np.zeros(0)
        reference = np.concatenate([item[1] for item in self.pairs]) if self.pairs else np.zeros(0)
        correlation = (float(np.corrcoef(predicted, reference)[0, 1])
                       if predicted.size > 2 and predicted.std() > 0 and reference.std() > 0 else None)
        return dict(l1=round(s["error"] / max(s["pixels"], 1), 4),
                    l1_on_change=round(s["changed_error"] / max(s["changed"], 1), 4),
                    correlation_on_change=None if correlation is None else round(correlation, 3))


def _image_stats(images):
    flat = images.flatten(1).float()
    return flat.mean(1).tolist(), flat.std(1).tolist()


def diagnose(cfg, run_root, backbone, checkpoint=None, arms=None, episodes=24, val_n=4, val_queries=16,
             output=None, seed=0):
    run_root = Path(run_root)
    heads, epoch = load_heads(cfg, checkpoint or run_root / "last.pt", arms)
    names = list(heads)
    extractor = few_shot_eval.TokenExtractor(backbone, cfg.device, cfg.precision, cfg.extract_chunk, cache_items=0)
    stats = defaultdict(Stats)
    errors = defaultdict(TaskErrors)
    magnitude_errors = defaultdict(MagnitudeErrors)
    intensity = defaultdict(lambda: ([], []))
    examples = dict(train=[], val=[])
    task_examples = []
    shown = next((name for name in names if heads[name].matching == "fsdiff"), names[0])
    figure_arms = [name for name in names if heads[name].matching in ("fsdiff", "dcama")][:3] or names[:2]

    corpus = SceneCorpus(cfg.corpus_root, tuple(cfg.corpus_tiers), cfg.corpus_store, cfg.semantic_families)
    dataset = EpisodeDataset(corpus, trainer.episode_config(cfg), episodes, seed=cfg.seed + 7919 + seed)
    for index in range(episodes):
        batch = dataset[index]
        query, support = trainer.episode_tokens(batch, extractor, augment=False)
        encoder = trainer.SupportEncoder(cfg, batch["support_gt"], batch["support_ignore"], batch["style"], cfg.device)
        predictions = run_heads(heads, query, support, encoder.labels)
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
        encoded = {}

        def evaluation_labels(values, style=None):
            style = style or trainer.eval_support_style(values) or "boolean"
            if (values, style) not in encoded:
                encoded[(values, style)] = trainer.encode_supports(cfg, *bundle.targets, style, values)
            return encoded[(values, style)]

        predictions = run_heads(heads, query, bundle.tokens, evaluation_labels)
        value_heads = {name: head for name, head in heads.items() if trainer.value_mode(head.label_values)}
        if value_heads:  # strength output with continuous supports vs the continuous val GT
            strengths = {}
            run_heads(value_heads, query, bundle.tokens, lambda values: evaluation_labels(values, "continuous"),
                      strengths)
            for name, magnitude in strengths.items():
                magnitude_errors[name].add(magnitude, target, ignore, cfg.target_threshold, cfg.magnitude_scale)
        for arm, prediction in predictions.items():
            stats[(arm, "val")].add(prediction, target, ignore, cfg.target_threshold)
            errors[(arm, task)].add(prediction, target, ignore, cfg.target_threshold)
        task_foreground[task] = round(float((target.abs() > cfg.target_threshold).float().mean()), 5)
        means, stds = _image_stats(torch.stack([item[0] for item in items]))
        intensity["val"][0].extend(means)
        intensity["val"][1].extend(stds)
        if len(examples["val"]) < 3:
            examples["val"].append((f"val {task} n={chosen_n}", items[0][0][0], items[0][1][0], items[0][2][0],
                                    predictions[shown][0, 0]))
        task_examples.append((task, items[0][0][0], items[0][1][0], items[0][2][0],
                              [(arm, predictions[arm][0, 0]) for arm in figure_arms]))

    report = dict(checkpoint_epoch=epoch, arms=names, train_episodes=episodes, val_n=chosen_n,
                  val_tasks=len(first), val_task_gt_foreground=task_foreground,
                  image_intensity={domain: dict(mean=round(float(np.mean(values[0])), 3),
                                                std=round(float(np.mean(values[1])), 3))
                                   for domain, values in intensity.items()},
                  stats={f"{arm}|{domain}": item.summary() for (arm, domain), item in sorted(stats.items())},
                  val_errors={f"{arm}|{task}": item.summary() for (arm, task), item in sorted(errors.items())},
                  val_magnitude={arm: item.summary() for arm, item in sorted(magnitude_errors.items())})
    if output:
        output = Path(output)
        output.mkdir(parents=True, exist_ok=True)
        (output / "diagnose.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
        plot_examples(examples["train"] + examples["val"], shown, output / "diagnose.png")
        plot_tasks(task_examples, chosen_n, output / "diagnose_val_tasks.png")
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


def plot_tasks(task_examples, n, path):
    """One row per validation task: prior, current, GT, then each arm's map with the GT outline."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    columns = 3 + max((len(arms) for *_, arms in task_examples), default=0)
    figure, axes = plt.subplots(len(task_examples), columns, figsize=(3 * columns, 3 * len(task_examples)),
                                squeeze=False)
    for row, (task, prior, current, gt, arms) in enumerate(task_examples):
        scale = max(float(gt.abs().max()), 1e-3)
        panels = [(prior, "gray", 0, 1, f"{task} (n={n})\nprior"), (current, "gray", 0, 1, "current"),
                  (gt, "seismic", -scale, scale, f"GT (max {scale:.3f})")]
        panels += [(prediction, "seismic", -1, 1, f"{arm} p(+)-p(-); GT >0.001 outlined") for arm, prediction in arms]
        for column, (image, cmap, low, high, label) in enumerate(panels):
            axis = axes[row, column]
            axis.imshow(image.numpy(), cmap=cmap, vmin=low, vmax=high)
            if column >= 3:
                axis.contour((gt.abs() > 0.001).numpy(), levels=[0.5], colors="lime", linewidths=0.6)
            axis.set_title(label, fontsize=7)
            axis.axis("off")
    figure.tight_layout()
    figure.savefig(path, dpi=80)
    plt.close(figure)


ERROR_COLUMNS = (("gt_area", "gt_area"), ("predicted_area", "pred_area"), ("dice", "dice"),
                 ("precision", "prec"), ("recall", "recall"), ("core_recall", "core_rec"),
                 ("rim_recall", "rim_rec"), ("faint_fraction", "faint"), ("wrong_sign", "wrong_sgn"),
                 ("off_change", "off_chg"), ("gt_regions_found", "gt_found"),
                 ("predicted_regions_on_change", "pred_on"))


def print_errors(report, arms=("dcama", "fsdiff", "none")):
    """arms: branch names or arm names (an arm name selects all its label-value variants)."""
    print(f"\nval errors per task (n={report['val_n']}, prediction |p(+)-p(-)| > 0.5, GT > 0.001; core = GT > 0.05)")
    print(f"{'arm|task':42s}" + "".join(f"{label:>10s}" for _, label in ERROR_COLUMNS) + "  verdict")
    for key, row in report["val_errors"].items():
        name = key.split("|")[0]
        if name not in arms and name.split("_")[0] not in arms:
            continue
        cells = "".join("         -" if row[name] is None else f"{row[name]:10.3f}" for name, _ in ERROR_COLUMNS)
        print(f"{key:42s}{cells}  {row['verdict']}")
    if report.get("val_magnitude"):
        print("\nstrength output vs continuous val GT (continuous supports):")
        for arm, row in report["val_magnitude"].items():
            print(f"  {arm:10s} L1 {row['l1']:.4f}  L1 on change {row['l1_on_change']:.4f}  "
                  f"correlation on change {row['correlation_on_change']}")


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
    parser.add_argument("--val_queries", type=int, default=16)
    parser.add_argument("--error_arms", nargs="*", default=["dcama", "fsdiff", "none"],
                        help="Arms printed in the per-task error table (all arms are in diagnose.json)")
    parser.add_argument("--device")
    args = parser.parse_args(argv)
    cfg = trainer.load_config(args.config, device=args.device)
    report = diagnose(cfg, cfg.run_root, trainer.make_backbone(cfg), args.checkpoint, args.arms, args.episodes,
                      args.val_n, args.val_queries, args.output)
    print_table(report)
    print_errors(report, args.error_arms)
    print(f"[diagnose] {Path(args.output) / 'diagnose.json'}, diagnose.png and diagnose_val_tasks.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
