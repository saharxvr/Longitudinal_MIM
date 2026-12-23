"""Train few-shot change heads (FSDiff + comparators) on frozen RAD-DINO 6/9/12 tokens.

Every optimizer update consumes the same episode for all arms: one frozen extraction of
the support+query images, then each arm's head/loss/optimizer independently (sequential
backward to bound memory). Validation uses the fixed synthetic pathology selection
manifest (held-out tasks); ICU is never used for selection.

Usage (campus):
    python -u -m training.train_few_shot --config configs/few_shot_6_9_12.yaml --benchmark
    python -u -m training.train_few_shot --config configs/few_shot_6_9_12.yaml [--resume]
"""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import math
import random
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from datasets.augmentations import augment_cxr
from datasets.episodes import (LABEL_RULES, EpisodeConfig, EpisodeDataset, NoChangePairs, SceneCorpus,
                               describe_episode, fixed_episodes, materialize)
from evaluation import few_shot_eval, few_shot_manifests
from losses.few_shot_losses import masked_three_class_loss, soft_grid_loss
from models.few_shot_head import (GLOBAL_CHANGES, LABEL_CHANNELS, LABEL_VALUES, MATCHING_TYPES, PATCH_FUSIONS,
                                  VALUE_LABEL_CHANNELS, FewShotChangeHead, count_parameters, grid_labels,
                                  support_labels, value_targets)

from training.config_yaml import read_config

ROOT = Path(__file__).resolve().parents[1]
SOURCES = ("training/train_few_shot.py", "models/few_shot_head.py", "datasets/episodes.py",
           "losses/few_shot_losses.py", "evaluation/few_shot_eval.py", "evaluation/few_shot_manifests.py")
DEFAULTS = dict(
    arms=["fsdiff", "dcama", "memory", "panet", "alpnet", "tasktoken", "universeg", "none"], par_arms=["panet"],
    feature_layers=[6, 9, 12], model_id="microsoft/rad-dino", backbone_dim=768, grid=37,
    channels=96, num_heads=4, attention_depth=2, memory_layers=2, task_tokens=4, local_pool=4,
    local_threshold=0.3, token_budget=0, crossblocks=2,
    corpus_tiers=["T1", "T2"], corpus_store=None, semantic_families=[], max_support=32, queries=4,
    level_weights=[0.45, 0.25, 0.15, 0.15], empty_query_prob=0.15, distractor_query_prob=0.5,
    zero_support_prob=0.05, label_mode="tight", coarse_prob=0.3, coarse_variants=None, selection_supports="exact",
    episodes_per_epoch=2000, epochs=30, accum=1, lr=3e-4, weight_decay=0.01, warmup_epochs=2.0,
    grad_clip=1.0, w_ce=1.0, w_dice=0.0, w_change=0.1, w_par=1.0, target_threshold=0.001,
    label_values="boolean", continuous_prob=0.5, w_magnitude=1.0, magnitude_scale=0.25,
    eval_threshold=0.5, photometric_augmentation=True, rotation_k=3, flip_horizontal=True,
    precision="bf16", extract_chunk=32, num_workers=4, seed=42, device="cuda",
    val_dataset_root=None, val_store=None, val_cache_pairs=1200, val_shuffle_check=True, val_ellipse_check=True,
    benchmark_support=[64, 32, 16], benchmark_episodes=12, benchmark_memory_gb=21.0,
    benchmark_train_episodes=24, budget_hours=24.0, branches=None, ema_decay=0.0,
    extra_corpus_roots=[], nochange_root=None, nochange_store=None, empty_support_prob=0.0, nochange_query_share=0.0,
    label_rule="semantic", heldout_root=None, heldout_episodes=48, heldout_n=[1, 4, 16],
    patch_fusion="delta_streams", global_change="difference")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def json_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def load_config(path=None, **overrides):
    values = dict(DEFAULTS)
    if path:
        values.update(read_config(path))
    values.update({key: value for key, value in overrides.items() if value is not None})
    cfg = SimpleNamespace(**values)
    validate(cfg)
    return cfg


def validate(cfg):
    for key in ("corpus_root", "run_root"):
        if not getattr(cfg, key, None):
            raise ValueError(f"Config requires {key}")
    if not cfg.arms or any(arm not in MATCHING_TYPES for arm in cfg.arms) or len(set(cfg.arms)) != len(cfg.arms):
        raise ValueError(f"Arms must be unique members of {MATCHING_TYPES}")
    if cfg.precision not in ("fp32", "bf16") or cfg.accum < 1 or cfg.epochs < 1:
        raise ValueError("Invalid precision/accumulation/epochs")
    if cfg.label_mode not in ("tight", "coarse_support", "coarse_both"):
        raise ValueError("Invalid label_mode")
    if cfg.selection_supports not in ("exact", "ellipse") or (cfg.selection_supports == "ellipse"
                                                              and not cfg.val_ellipse_check):
        raise ValueError("selection_supports must be 'exact' or 'ellipse' (the latter needs val_ellipse_check)")
    if cfg.label_values not in LABEL_VALUES or cfg.magnitude_scale <= 0:
        raise ValueError(f"label_values must be one of {LABEL_VALUES} and magnitude_scale positive")
    if not 0 <= cfg.ema_decay < 1:
        raise ValueError("ema_decay must be in [0, 1) (0 = no weight averaging)")
    if (cfg.empty_support_prob or cfg.nochange_query_share) and not cfg.nochange_root:
        raise ValueError("empty_support_prob / nochange_query_share need nochange_root (the pathology pair set)")
    if cfg.label_rule not in LABEL_RULES or (cfg.label_rule == "pure" and cfg.semantic_families):
        raise ValueError(f"label_rule must be one of {LABEL_RULES}; 'pure' needs semantic_families: []")
    if cfg.heldout_root and (not cfg.heldout_n or min(cfg.heldout_n) < 1 or cfg.heldout_episodes < 1):
        raise ValueError("heldout_n must be positive support sizes and heldout_episodes positive")
    if cfg.patch_fusion not in PATCH_FUSIONS or cfg.global_change not in GLOBAL_CHANGES:
        raise ValueError(f"patch_fusion must be one of {sorted(PATCH_FUSIONS)} and global_change one of "
                         f"{GLOBAL_CHANGES}")
    branches = branch_list(cfg)
    if (any(arm not in MATCHING_TYPES or values not in LABEL_VALUES for _, arm, values in branches)
            or len({name for name, _, _ in branches}) != len(branches)):
        raise ValueError(f"branches must be unique 'arm:label_values' with arm in {MATCHING_TYPES} "
                         f"and label_values in {LABEL_VALUES}")


def branch_list(cfg):
    """[(name, arm, label_values)]. Default: every arm with cfg.label_values, named by the arm. With
    `branches: [dcama:boolean, dcama:mixed, ...]` several label-value variants train side by side on the
    same episodes (one frozen extraction), named arm_values (e.g. dcama_mixed)."""
    if not getattr(cfg, "branches", None):
        return [(arm, arm, cfg.label_values) for arm in cfg.arms]
    result = []
    for item in cfg.branches:
        arm, _, values = str(item).partition(":")
        values = values or cfg.label_values
        result.append((f"{arm}_{values}", arm, values))
    return result


def value_mode(values):
    """V1 boolean: 3-channel class labels, no strength output. V2 continuous / V3 mixed: 6-channel labels
    (class fractions + strength + style flag) and a strength output."""
    return values != "boolean"


def branch_style(values, episode_style):
    """Label style one branch trains on in an episode: fixed for boolean / continuous, drawn for mixed."""
    return episode_style if values == "mixed" else values


def eval_support_style(values):
    """Support style at evaluation: V2 knows only continuous supports; V3 is evaluated with boolean
    supports, the style of the ICU annotations (masks / ellipses)."""
    if not value_mode(values):
        return None
    return "continuous" if values == "continuous" else "boolean"


def encode_supports(cfg, gt, ignore, style, values):
    return support_labels(gt, ignore, cfg.target_threshold, cfg.grid, style if value_mode(values) else None,
                          cfg.magnitude_scale)


def head_spec(cfg, arm, values=None):
    values = values or cfg.label_values
    spec = dict(type="few_shot", label_values=values, kwargs=dict(
        matching=arm, backbone_dim=cfg.backbone_dim, feature_layers=list(cfg.feature_layers), grid=cfg.grid,
        channels=cfg.channels, num_heads=cfg.num_heads, attention_depth=cfg.attention_depth,
        memory_layers=cfg.memory_layers, task_tokens=cfg.task_tokens, local_pool=cfg.local_pool,
        local_threshold=cfg.local_threshold, token_budget=cfg.token_budget, crossblocks=cfg.crossblocks,
        label_channels=VALUE_LABEL_CHANNELS if value_mode(values) else LABEL_CHANNELS,
        magnitude_output=value_mode(values)))
    # Temporal fusion only when not the original head, so earlier specs and checkpoints stay unchanged.
    for key, default in (("patch_fusion", "delta_streams"), ("global_change", "difference")):
        if getattr(cfg, key, default) != default:
            spec["kwargs"][key] = getattr(cfg, key)
    return spec


def cosine_warmup(optimizer, warmup, total):
    def factor(step):
        if step < warmup:
            return (step + 1) / max(1, warmup)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, (step - warmup) / max(1, total - warmup))))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_backbone(cfg):
    from models import FrozenCXRBackbone

    backbone = FrozenCXRBackbone(model_id=cfg.model_id, selected_layers=list(cfg.feature_layers), freeze=True)
    return backbone.to(cfg.device).eval()


def build_branches(cfg, updates_per_epoch):
    branches = {}
    total = updates_per_epoch * cfg.epochs
    for name, arm, values in branch_list(cfg):
        torch.manual_seed(cfg.seed)
        spec = head_spec(cfg, arm, values)
        head = FewShotChangeHead(**spec["kwargs"]).to(cfg.device)
        optimizer = torch.optim.AdamW([p for p in head.parameters() if p.requires_grad],
                                      lr=cfg.lr, weight_decay=cfg.weight_decay)
        scheduler = cosine_warmup(optimizer, int(cfg.warmup_epochs * updates_per_epoch), total)
        branches[name] = dict(head=head, spec=spec, arm=arm, label_values=values, optimizer=optimizer,
                              scheduler=scheduler, best_score=-1.0, best_epoch=0, history=[],
                              parameters=count_parameters(head), ema=make_ema(head) if cfg.ema_decay else None,
                              ema_updates=0)
    return branches


def make_ema(head):
    ema = copy.deepcopy(head).eval()
    for parameter in ema.parameters():
        parameter.requires_grad_(False)
    return ema


@torch.no_grad()
def update_ema(branch, decay):
    """Exponential moving average of the head weights after an optimizer update; the decay is warmed up as
    min(decay, (1 + t) / (10 + t)) so early averages are not dominated by the random initialization."""
    branch["ema_updates"] += 1
    step = branch["ema_updates"]
    weight = 1 - min(decay, (1 + step) / (10 + step))
    for averaged, current in zip(branch["ema"].parameters(), branch["head"].parameters()):
        averaged.lerp_(current.detach(), weight)
    for averaged, current in zip(branch["ema"].buffers(), branch["head"].buffers()):
        averaged.copy_(current)


def evaluated(branch):
    """The weights that are validated and saved as best_<name>.pt: the EMA copy when ema_decay > 0."""
    return branch["ema"] if branch.get("ema") is not None else branch["head"]


def episode_config(cfg, **overrides):
    # Episodes only need a drawn style when some branch trains on mixed labels; the style is drawn last,
    # so every variant sees the same supports and queries.
    mixed = any(values == "mixed" for _, _, values in branch_list(cfg))
    values = dict(max_support=cfg.max_support, queries=cfg.queries, level_weights=tuple(cfg.level_weights),
                  empty_query_prob=cfg.empty_query_prob, distractor_query_prob=cfg.distractor_query_prob,
                  zero_support_prob=cfg.zero_support_prob, label_mode=cfg.label_mode,
                  coarse_prob=cfg.coarse_prob,
                  coarse_variants=dict(cfg.coarse_variants) if cfg.coarse_variants else None,
                  target_threshold=cfg.target_threshold,
                  rotation_k=cfg.rotation_k, flip_horizontal=cfg.flip_horizontal,
                  label_values="mixed" if mixed else "boolean", continuous_prob=cfg.continuous_prob,
                  empty_support_prob=cfg.empty_support_prob, nochange_query_share=cfg.nochange_query_share)
    values.update(overrides)
    return EpisodeConfig(**values)


def make_corpus(cfg):
    return SceneCorpus(cfg.corpus_root, tuple(cfg.corpus_tiers), cfg.corpus_store, cfg.semantic_families,
                       cfg.extra_corpus_roots, cfg.label_rule)


def make_nochange(cfg):
    """Train-split no-change pairs of the pathology set (empty supports / queries), or None."""
    return NoChangePairs(cfg.nochange_root, cfg.nochange_store) if cfg.nochange_root else None


def heldout_corpus(cfg, root=None, tiers=None):
    """Scenes of validation-split CTs (generate_supervoxel_corpus --split val) with the run's tiers and labels."""
    return SceneCorpus(root or cfg.heldout_root, tuple(tiers or cfg.corpus_tiers), None, cfg.semantic_families, (),
                       cfg.label_rule, split="val")


def mission_episodes(cfg, corpus, n_values, per_n, seed):
    """Fixed episodes of the training missions on a corpus: the run's sampler settings (mission levels, queries,
    distractors) with tight labels and real supports only."""
    config = episode_config(cfg, label_mode="tight", label_values="boolean", empty_support_prob=0.0,
                            nochange_query_share=0.0, max_support=max(n_values))
    items = fixed_episodes(corpus, config, tuple(n_values), per_n, seed)
    return dict(corpus=corpus, config=config, items=items,
                sha256=json_hash([describe_episode(corpus, item) for item in items]))


def episode_tokens(batch, extractor, augment):
    """One frozen extraction for supports and queries; photometric augmentation per image."""
    n, queries = batch["n"], batch["query_prior"].shape[0]
    images = torch.cat([batch["support_prior"], batch["query_prior"], batch["support_curr"], batch["query_curr"]])
    if augment:
        images = augment_cxr(images.clamp(0, 1))
    patches, classes = extractor.images(images)
    half = n + queries
    prior, current = patches[:half], patches[half:]
    cls_prior, cls_current = classes[:half], classes[half:]
    query = (prior[n:], current[n:], cls_prior[n:], cls_current[n:])
    support = (prior[:n], current[:n]) if n else None
    return query, support


class SupportEncoder:
    """Support labels / strength targets per (branch label values, episode style), built once per episode."""

    def __init__(self, cfg, gt, ignore, episode_style, device):
        self.cfg, self.gt, self.ignore, self.style, self.device = cfg, gt, ignore, episode_style, device
        self.cache = {}

    def labels(self, values):
        style = branch_style(values, self.style) if value_mode(values) else None
        if ("labels", style) not in self.cache:
            self.cache[("labels", style)] = encode_supports(self.cfg, self.gt, self.ignore, style, values).to(self.device)
        return self.cache[("labels", style)]


def train_step(branches, batch, query, support, cfg, training=True, update=True):
    device = cfg.device
    style = batch.get("style", "boolean")
    supports = SupportEncoder(cfg, batch["support_gt"], batch["support_ignore"], style, device)
    query_gt, query_ignore = batch["query_gt"].to(device), batch["query_ignore"].to(device)
    targets = {}
    all_labels = None
    if cfg.w_change:
        all_labels = grid_labels(batch["query_all_gt"], batch["query_all_ignore"], cfg.target_threshold,
                                 cfg.grid).to(device)
    results = {}
    for name, branch in branches.items():
        head, arm, values = branch["head"], branch["arm"], branch["label_values"]
        labels = supports.labels(values) if support is not None else None
        magnitude_target = None
        if value_mode(values):
            target_style = branch_style(values, style)
            if target_style not in targets:
                targets[target_style] = value_targets(query_gt, target_style, cfg.target_threshold,
                                                      cfg.magnitude_scale)
            magnitude_target = targets[target_style]
        head.train(training)
        with torch.set_grad_enabled(training):
            arguments = (*query,) + ((support[0], support[1], labels) if support is not None else ())
            logits, aux = head(*arguments, return_aux=True)
            loss, components = masked_three_class_loss(logits, query_gt, query_ignore, cfg.target_threshold,
                                                       cfg.w_ce, cfg.w_dice)
            if all_labels is not None:
                change = soft_grid_loss(aux["change_logits"], all_labels)
                loss = loss + cfg.w_change * change
                components["change"] = float(change.detach())
            if magnitude_target is not None:
                valid = ~query_ignore
                magnitude = ((aux["magnitude"].float() - magnitude_target).abs() * valid).sum() / valid.sum().clamp_min(1)
                loss = loss + cfg.w_magnitude * magnitude
                components["magnitude"] = float(magnitude.detach())
            if arm in cfg.par_arms and support is not None and cfg.w_par:
                alignment = head.alignment_loss(aux["query_tokens"], logits, aux["support_tokens"], labels)
                loss = loss + cfg.w_par * alignment
                components["par"] = float(alignment.detach())
            components["total"] = float(loss.detach())
            if not torch.isfinite(loss) or not torch.isfinite(logits).all():
                raise ValueError(f"Nonfinite {name} loss/output")
            if training:
                (loss / cfg.accum).backward()
                if update:
                    norm = torch.nn.utils.clip_grad_norm_(head.parameters(), cfg.grad_clip)
                    if not torch.isfinite(norm):
                        raise ValueError(f"Nonfinite {name} gradient")
                    branch["optimizer"].step()
                    branch["optimizer"].zero_grad(set_to_none=True)
                    branch["scheduler"].step()
                    if branch.get("ema") is not None:
                        update_ema(branch, cfg.ema_decay)
        prediction = few_shot_eval.signed_change_map(logits.detach()).cpu()
        counts = np.zeros(6, np.int64)
        for index in range(prediction.shape[0]):
            counts += few_shot_eval.signed_counts(prediction[index], batch["query_gt"][index],
                                                  batch["query_ignore"][index], cfg.eval_threshold,
                                                  cfg.target_threshold)
        results[name] = (components, counts)
        del logits, aux, loss
    return results


def make_loader(dataset, cfg):
    return torch.utils.data.DataLoader(dataset, batch_size=None, shuffle=False, num_workers=cfg.num_workers,
                                       persistent_workers=False)


def run_epoch(branches, dataset, extractor, cfg, epoch):
    dataset.set_epoch(epoch)
    torch.manual_seed(cfg.seed * 1000 + epoch)
    totals = {arm: dict(loss={}, counts=np.zeros(6, np.int64)) for arm in branches}
    for branch in branches.values():
        branch["optimizer"].zero_grad(set_to_none=True)
    started, episodes = time.perf_counter(), 0
    for index, batch in enumerate(make_loader(dataset, cfg)):
        query, support = episode_tokens(batch, extractor, cfg.photometric_augmentation)
        update = (index + 1) % cfg.accum == 0
        for arm, (components, counts) in train_step(branches, batch, query, support, cfg, True, update).items():
            for key, value in components.items():
                totals[arm]["loss"][key] = totals[arm]["loss"].get(key, 0.0) + value
            totals[arm]["counts"] += counts
        episodes += 1
        if episodes == 1 or episodes % 100 == 0:
            print(f"[epoch {epoch} episode {episodes}] n={batch['n']} level={batch['level']} " + " ".join(
                f"{arm}={totals[arm]['loss']['total'] / episodes:.4f}" for arm in branches), flush=True)
    return {arm: dict(**{f"train_{key}": value / max(1, episodes) for key, value in values["loss"].items()},
                      train_pooled_signed_dice=few_shot_eval.pooled_dice(values["counts"]),
                      episodes=episodes, seconds=time.perf_counter() - started)
            for arm, values in totals.items()}


def validation_setup(cfg, run_root):
    path = Path(run_root) / "val_selection_manifest.json"
    if path.is_file():
        manifest = few_shot_manifests.read_manifest(path)
    else:
        manifest = few_shot_manifests.synthetic_manifest(cfg.val_dataset_root, "val", selection=True, seed=cfg.seed)
        few_shot_manifests.write_manifest(manifest, path)
    source = few_shot_eval.SyntheticPairSource(cfg.val_dataset_root, "val", cfg.val_store,
                                               cfg.rotation_k, cfg.flip_horizontal)
    return manifest, source


def eval_predictors(branches, cfg):
    """The evaluated (EMA) weights of every branch as predictors."""
    return {name: few_shot_eval.HeadPredictor(evaluated(branch), branch["arm"] != "none", cfg.device,
                                              support_style=eval_support_style(branch["label_values"]),
                                              threshold=cfg.target_threshold, scale=cfg.magnitude_scale)
            for name, branch in branches.items()}


def validate_branches(branches, manifest, source, extractor, cfg):
    predictors = eval_predictors(branches, cfg)
    result = few_shot_eval.run_synthetic(manifest, source, extractor, predictors, cfg.eval_threshold,
                                         query_chunk=8, shuffle_check=cfg.val_shuffle_check, seed=cfg.seed,
                                         ellipse_check=cfg.val_ellipse_check)
    for branch in branches.values():
        branch["head"].train()
    return result


def validate_heldout(branches, heldout, extractor, cfg):
    """Held-out training missions: the fixed episodes on validation-split CTs, pooled signed Dice per branch."""
    rows = few_shot_eval.run_episodes(heldout["items"], heldout["corpus"], heldout["config"], extractor,
                                      eval_predictors(branches, cfg), (cfg.eval_threshold,), cfg.target_threshold,
                                      tag="heldout")
    for branch in branches.values():
        branch["head"].train()
    return few_shot_eval.summarize_episodes(rows, (cfg.eval_threshold,))


def provenance(cfg, corpus, manifest, nochange=None, heldout=None):
    hashed = {key: value for key, value in vars(cfg).items()
              if key not in ("device", "num_workers", "val_cache_pairs", "extract_chunk")}
    identity = dict(code_sha256={name: sha256(ROOT / name) for name in SOURCES},
                    corpus_manifest_sha256=sha256(Path(cfg.corpus_root) / "manifest_scenes.jsonl"),
                    corpus_scenes=len(corpus.records), corpus_tiers=list(cfg.corpus_tiers),
                    val_manifest_sha256=manifest["meta"]["sha256"] if manifest else None,
                    config_hash=json_hash(hashed))
    if cfg.extra_corpus_roots:
        identity["extra_corpus_manifests_sha256"] = [sha256(Path(root) / "manifest_scenes.jsonl")
                                                     for root in cfg.extra_corpus_roots]
    if nochange is not None:
        identity["nochange_pairs"] = dict(count=len(nochange), keys_sha256=json_hash(nochange.keys))
    if heldout is not None:
        identity["heldout"] = dict(corpus_manifest_sha256=sha256(Path(cfg.heldout_root) / "manifest_scenes.jsonl"),
                                   scenes=len(heldout["corpus"].records), episodes_sha256=heldout["sha256"])
    return identity


def save_state(path, branches, epoch, cfg, identity):
    state = dict(epoch=epoch, config=vars(cfg), identity=identity, torch_rng=torch.get_rng_state(),
                 branches={arm: dict(head=branch["head"].state_dict(), optimizer=branch["optimizer"].state_dict(),
                                     scheduler=branch["scheduler"].state_dict(), best_score=branch["best_score"],
                                     best_epoch=branch["best_epoch"], history=branch["history"],
                                     ema=branch["ema"].state_dict() if branch.get("ema") is not None else None,
                                     ema_updates=branch.get("ema_updates", 0))
                           for arm, branch in branches.items()})
    temporary = Path(path).with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def load_state(path, branches, identity):
    state = torch.load(path, map_location="cpu", weights_only=False)
    if state["identity"] != identity:
        raise ValueError("Checkpoint identity (config/code/data) differs; use a new run root")
    for arm, saved in state["branches"].items():
        branch = branches[arm]
        branch["head"].load_state_dict(saved["head"])
        branch["optimizer"].load_state_dict(saved["optimizer"])
        branch["scheduler"].load_state_dict(saved["scheduler"])
        for key in ("best_score", "best_epoch", "history"):
            branch[key] = saved[key]
        if branch.get("ema") is not None:
            branch["ema"].load_state_dict(saved["ema"])
            branch["ema_updates"] = saved["ema_updates"]
    torch.set_rng_state(state["torch_rng"])
    return state["epoch"]


def write_metrics(run_root, branches):
    rows = [dict(arm=arm, **{key: value for key, value in record.items() if not isinstance(value, dict)})
            for arm, branch in branches.items() for record in branch["history"]]
    if not rows:
        return
    keys = sorted({key for row in rows for key in row})
    with (Path(run_root) / "metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def prepare(cfg, backbone=None):
    seed_everything(cfg.seed)
    run_root = Path(cfg.run_root)
    run_root.mkdir(parents=True, exist_ok=True)
    corpus, nochange = make_corpus(cfg), make_nochange(cfg)
    dataset = EpisodeDataset(corpus, episode_config(cfg), cfg.episodes_per_epoch, cfg.seed, nochange)
    backbone = backbone if backbone is not None else make_backbone(cfg)
    extractor = few_shot_eval.TokenExtractor(backbone, cfg.device, cfg.precision, cfg.extract_chunk,
                                             cache_items=cfg.val_cache_pairs)
    manifest, source = validation_setup(cfg, run_root) if cfg.val_dataset_root else (None, None)
    heldout = (mission_episodes(cfg, heldout_corpus(cfg), cfg.heldout_n, cfg.heldout_episodes, cfg.seed)
               if cfg.heldout_root else None)
    updates = cfg.episodes_per_epoch // cfg.accum
    branches = build_branches(cfg, updates)
    identity = provenance(cfg, corpus, manifest, nochange, heldout)
    return dict(run_root=run_root, corpus=corpus, nochange=nochange, dataset=dataset, extractor=extractor,
                manifest=manifest, source=source, branches=branches, identity=identity, heldout=heldout)


def train(cfg, context, resume=False):
    run_root, branches = context["run_root"], context["branches"]
    last = run_root / "last.pt"
    start = 0
    if last.is_file():
        if not resume:
            raise ValueError("Run root has a checkpoint; pass --resume or use a new run root")
        start = load_state(last, branches, context["identity"])
    (run_root / "identity.json").write_text(json.dumps(context["identity"], indent=1) + "\n", encoding="utf-8")
    for epoch in range(start, cfg.epochs):
        train_metrics = run_epoch(branches, context["dataset"], context["extractor"], cfg, epoch)
        validation = (validate_branches(branches, context["manifest"], context["source"], context["extractor"], cfg)
                      if context["manifest"] else None)
        heldout = (validate_heldout(branches, context["heldout"], context["extractor"], cfg)
                   if context.get("heldout") else None)
        for arm, branch in branches.items():
            record = dict(epoch=epoch + 1, lr=branch["optimizer"].param_groups[0]["lr"], **train_metrics[arm])
            if validation:
                summary = validation["summary"].get(arm, {})
                record["val_selection_score"] = summary.get("selection_score")
                shuffled = validation["summary"].get(f"shuffled:{arm}", {})
                record["val_shuffled_selection_score"] = shuffled.get("selection_score")
                record["val_ellipse_selection_score"] = validation["summary"].get(
                    f"ellipse:{arm}", {}).get("selection_score")
                # selection_supports "ellipse": epochs chosen with the supports redrawn as ellipses (a head trained
                # on ellipse labels); a head without supports has nothing to redraw and keeps its own score.
                ellipse = cfg.selection_supports == "ellipse" and branch["arm"] != "none"
                score = record["val_ellipse_selection_score"] if ellipse else record["val_selection_score"]
                record["selection_score"] = score
                if score is not None and score > branch["best_score"]:
                    branch["best_score"], branch["best_epoch"] = score, epoch + 1
                    torch.save(dict(spec=branch["spec"], state_dict=evaluated(branch).state_dict(), epoch=epoch + 1,
                                    score=score, ema=branch.get("ema") is not None, config=vars(cfg),
                                    identity=context["identity"]),
                               run_root / f"best_{arm}.pt")
            if heldout:
                label, result = f"{cfg.eval_threshold:g}", heldout.get(arm, {})
                record["heldout_dice"] = result.get("score", {}).get(label)
                for level, entry in result.get("by_level", {}).items():
                    record[f"heldout_dice_{level}"] = (entry["dice"] or {}).get(label)
            branch["history"].append(record)
        if validation:
            (run_root / f"validation_epoch{epoch + 1:03d}.json").write_text(
                json.dumps(dict(summary=validation["summary"], nuisance_fp_area=validation["nuisance_fp_area"]),
                           indent=1) + "\n", encoding="utf-8")
        if heldout:
            (run_root / f"heldout_epoch{epoch + 1:03d}.json").write_text(json.dumps(heldout, indent=1) + "\n",
                                                                          encoding="utf-8")
        save_state(last, branches, epoch + 1, cfg, context["identity"])
        write_metrics(run_root, branches)
        print(f"[epoch {epoch + 1}] " + " ".join(
            f"{arm}: train_dice={branch['history'][-1]['train_pooled_signed_dice']} "
            f"val={branch['history'][-1].get('val_selection_score')} "
            f"val_ellipse={branch['history'][-1].get('val_ellipse_selection_score')}"
            + (f" heldout={branch['history'][-1].get('heldout_dice')}" if heldout else "")
            for arm, branch in branches.items()), flush=True)
    summary = {arm: dict(best_epoch=branch["best_epoch"], best_score=branch["best_score"],
                         parameters=branch["parameters"]) for arm, branch in branches.items()}
    (run_root / "summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    return summary


def benchmark(cfg, context):
    """Memory/time per forced support size for all arms; choose the largest that fits."""
    results = []
    for size in sorted(cfg.benchmark_support, reverse=True):
        local = copy.copy(cfg)
        local.max_support = size
        dataset = EpisodeDataset(context["corpus"], episode_config(local, zero_support_prob=0.0),
                                 cfg.benchmark_episodes, cfg.seed, context.get("nochange"))
        branches = build_branches(local, cfg.benchmark_episodes)
        if str(cfg.device).startswith("cuda"):
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        status = "ok"
        try:
            for index in range(cfg.benchmark_episodes):
                rng = np.random.default_rng([cfg.seed, 999, index])
                episode = dataset.sampler.sample(rng, support_size=size)
                batch = materialize(context["corpus"], episode, dataset.config, rng, dataset.nochange)
                query, support = episode_tokens(batch, context["extractor"], cfg.photometric_augmentation)
                train_step(branches, batch, query, support, local, True, True)
        except torch.cuda.OutOfMemoryError:
            status = "oom"
        if str(cfg.device).startswith("cuda"):
            torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated() / 2 ** 30 if str(cfg.device).startswith("cuda") else None
        seconds = time.perf_counter() - started
        results.append(dict(max_support=size, status=status, peak_allocated_gb=peak,
                            seconds_per_episode=seconds / cfg.benchmark_episodes,
                            fits=status == "ok" and (peak is None or peak <= cfg.benchmark_memory_gb)))
        del branches
        if str(cfg.device).startswith("cuda"):
            torch.cuda.empty_cache()
    chosen = max([row["max_support"] for row in results if row["fits"]], default=None)
    report = dict(results=results, chosen_max_support=chosen, arms=[name for name, _, _ in branch_list(cfg)],
                  timing=time_run(cfg, context, chosen) if chosen is not None else None,
                  parameters={name: count_parameters(FewShotChangeHead(**head_spec(cfg, arm, values)["kwargs"]))
                              for name, arm, values in branch_list(cfg)}, identity=context["identity"])
    (Path(cfg.run_root) / "benchmark.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    return report


def _synchronize(device):
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()


def time_run(cfg, context, size):
    """Seconds per training episode with the real sampler (all arms, n log-uniform up to size) and per
    validation pass, projected onto epochs x episodes_per_epoch and checked against budget_hours."""
    local = copy.copy(cfg)
    local.max_support = size
    episodes = max(2, cfg.benchmark_train_episodes)
    dataset = EpisodeDataset(context["corpus"], episode_config(local), episodes, cfg.seed + 7, context.get("nochange"))
    branches = build_branches(local, episodes)
    started = None
    for index, batch in enumerate(make_loader(dataset, local)):
        query, support = episode_tokens(batch, context["extractor"], cfg.photometric_augmentation)
        train_step(branches, batch, query, support, local, True, True)
        if index == 0:  # excludes loader start-up and kernel warm-up
            _synchronize(cfg.device)
            started = time.perf_counter()
    _synchronize(cfg.device)
    episode_s = (time.perf_counter() - started) / (episodes - 1)
    result = dict(max_support=size, train_s_per_episode=round(episode_s, 3))
    extract_s = validation_s = 0.0
    if context["manifest"]:
        manifest, source, extractor = context["manifest"], context["source"], context["extractor"]
        keys = list(dict.fromkeys(key for entry in manifest["entries"]
                                  for key in (*entry["support"], *entry["queries"], *entry["nuisance"])))
        started = time.perf_counter()
        for start in range(0, len(keys), cfg.extract_chunk):
            extractor.pairs(keys[start:start + cfg.extract_chunk], source.item)
        extract_s = time.perf_counter() - started
        started = time.perf_counter()
        validate_branches(branches, manifest, source, extractor, local)
        validation_s = time.perf_counter() - started  # re-extracts by itself when the pairs exceed the cache
        result.update(val_pairs=len(keys), val_cache_pairs=cfg.val_cache_pairs, val_first_extract_s=round(extract_s),
                      validation_s_per_epoch=round(validation_s))
    per_epoch = cfg.episodes_per_epoch * episode_s + validation_s
    result.update(epoch_hours=round(per_epoch / 3600, 2), epochs=cfg.epochs,
                  projected_hours=round((cfg.epochs * per_epoch + extract_s) / 3600, 1),
                  budget_hours=cfg.budget_hours,
                  epochs_within_budget=int((cfg.budget_hours * 3600 - extract_s) // per_epoch))
    del branches
    if str(cfg.device).startswith("cuda"):
        torch.cuda.empty_cache()
    return result


def precision_parity(extractor, corpus, cfg, samples=4):
    """Cosine similarity between bf16 and fp32 frozen tokens on a few corpus images."""
    images = torch.cat([torch.stack(corpus.images(row)) for row in range(min(samples, len(corpus.records)))])
    reference = copy.copy(extractor)
    reference.precision = "fp32"
    low, high = extractor.images(images)[0], reference.images(images)[0]
    return float(torch.nn.functional.cosine_similarity(low.flatten(1), high.flatten(1)).min())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--max_support", type=int)
    parser.add_argument("--device")
    args = parser.parse_args(argv)
    cfg = load_config(args.config, max_support=args.max_support, device=args.device)
    context = prepare(cfg)
    if args.benchmark:
        parity = precision_parity(context["extractor"], context["corpus"], cfg) if cfg.precision == "bf16" else 1.0
        report = benchmark(cfg, context)
        report["bf16_min_token_cosine"] = parity
        (Path(cfg.run_root) / "benchmark.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
        print(json.dumps({key: report[key] for key in ("results", "chosen_max_support", "timing",
                                                       "bf16_min_token_cosine")}, indent=1))
        return 0
    if not (Path(cfg.run_root) / "benchmark.json").is_file():
        raise ValueError("Run --benchmark first and set max_support to the chosen value")
    chosen = json.loads((Path(cfg.run_root) / "benchmark.json").read_text())["chosen_max_support"]
    if chosen is None or cfg.max_support > chosen:
        raise ValueError(f"max_support={cfg.max_support} exceeds the benchmarked limit {chosen}")
    print(json.dumps(train(cfg, context, args.resume), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
