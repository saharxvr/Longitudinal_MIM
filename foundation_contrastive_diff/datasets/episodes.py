"""Selective few-shot episodes over the supervoxel scene corpus.

An episode = one task tau + n support scenes + B query scenes (all from different patients
than the supports). Targets mark ONLY the query changes that match tau; other changes in
the same scene are unlabeled distractors. Opposite-sign overlaps between tau and distractor
changes (or within tau) are ignored. Supports always contain >=1 tau change; a fraction of
queries contain none (empty target).

Task levels (granularity sampled per episode):
    fine         family + GT sign             (e.g. heart_resize, positive)
    family       family, either sign
    compartment  compartment + GT sign
    any          every realized change        (the ICU-like generic mission; allows n = 0)

Support label styles (decision deferred, see FEW_SHOT_DIFF_PLAN.md 4.2):
    tight            exact per-change GT
    coarse_support   with probability p the whole support set uses coarse labels
    coarse_both      ... and so do the query targets of that episode
Coarse variants: stored ellipses (default), bbox, dilate, erode, drop-one-component.

No-change pairs (NoChangePairs, optional): train-split pathology-set pairs without any pathology. With
empty_support_prob each support (but always at least one) is independently replaced by one: a support
whose label is empty, like an ICU pair a clinician left unmarked. nochange_query_share of the empty
queries are such pairs instead of corpus scenes without the task. Patients stay disjoint between the
supports and the queries across both sources.

Extra corpora (SceneCorpus extra_roots): scene folders generated later (e.g. the T1wide / T2near scenes),
each with its own manifest and store, read together with the main corpus; tier filtering is per scene.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
from scipy import ndimage as ndi

from data_generation.supervoxel_render import EIGHT_CONNECTED, rasterize_ellipses
from datasets.image_store import ArrayStore, is_no_change
from datasets.pair_dataset import _load_nii_2d, _norm01, _read_manifest, _to_chw, orient_tensor, record_patient
from models.few_shot_head import LABEL_VALUES

LEVELS = ("fine", "family", "compartment", "any")
LABEL_MODES = ("tight", "coarse_support", "coarse_both")
LABEL_RULES = ("semantic", "pure")  # semantic: semantic_families by meaning, the rest by density; pure: pure_label
COARSE_VARIANTS = dict(ellipse=0.6, bbox=0.15, dilate=0.1, erode=0.05, drop=0.1)
SIZE = 512
NO_CHANGE = "nochange"  # episode item (NO_CHANGE, index into NoChangePairs)
# Timepoint modes whose finding is larger in the current image (semantic sign +1); resolve/regress -1.
SEMANTIC_POSITIVE_MODES = ("appear", "progress", "current")
SEMANTIC_NEGATIVE_MODES = ("resolve", "regress", "prior")
# Families whose edit can create or undo the pathology: +1 when the edit creates it.
PATHOLOGY_DIRECTION = dict(
    heart_resize=lambda params: 1 if params["scale"] >= 1 else -1,  # enlargement = cardiomegaly
    diaphragm_shift=lambda params: 1 if params["elevate"] else -1,  # elevation; depression = elevation resolving
)


@dataclass(frozen=True)
class Task:
    level: str
    family: Optional[str] = None
    compartment: Optional[str] = None
    sign: Optional[str] = None
    direction: Optional[str] = None  # label_rule "pure": appearance direction of the mission (dense / lucent)

    def matches(self, change):
        if not change.get("realized") or change.get("mission") is False:
            return False
        if self.direction is not None and change.get("appearance_direction") != self.direction:
            return False
        if self.level == "any":
            return True
        if self.level == "fine":
            return change["family"] == self.family and change["gt_sign"] == self.sign
        if self.level == "family":
            return change["family"] == self.family
        if self.level == "compartment":
            return change["compartment"] == self.compartment and change["gt_sign"] == self.sign
        raise ValueError(f"Unknown task level {self.level}")

    @property
    def key(self):
        parts = (self.level, self.family, self.compartment, self.sign) + ((self.direction,) if self.direction else ())
        return "|".join(str(value) for value in parts)

    @staticmethod
    def from_change(level, change):
        direction = change.get("appearance_direction")
        if level == "fine":
            return Task("fine", family=change["family"], sign=change["gt_sign"], direction=direction)
        if level == "family":
            return Task("family", family=change["family"], direction=direction)
        if level == "compartment":
            return Task("compartment", compartment=change["compartment"], sign=change["gt_sign"], direction=direction)
        return Task("any", direction=direction)


@dataclass
class EpisodeConfig:
    max_support: int = 32
    queries: int = 4
    level_weights: tuple = (0.45, 0.25, 0.15, 0.15)
    empty_query_prob: float = 0.15
    distractor_query_prob: float = 0.5
    zero_support_prob: float = 0.05
    label_mode: str = "tight"
    coarse_prob: float = 0.3
    coarse_variants: Optional[dict] = None  # {variant: weight} over COARSE_VARIANTS; None = COARSE_VARIANTS
    target_threshold: float = 0.001
    rotation_k: int = 3
    flip_horizontal: bool = True
    label_values: str = "boolean"   # boolean | continuous | mixed (per episode, continuous_prob)
    continuous_prob: float = 0.5
    empty_support_prob: float = 0.0     # each support -> a no-change pair (>= 1 real support kept)
    nochange_query_share: float = 0.0   # share of the empty queries taken from the no-change pairs

    def validate(self):
        if self.label_mode not in LABEL_MODES:
            raise ValueError(f"label_mode must be one of {LABEL_MODES}")
        if self.label_values not in LABEL_VALUES:
            raise ValueError(f"label_values must be one of {LABEL_VALUES}")
        if self.coarse_variants is not None and (
                not self.coarse_variants or set(self.coarse_variants) - set(COARSE_VARIANTS)
                or any(weight < 0 for weight in self.coarse_variants.values())
                or sum(self.coarse_variants.values()) <= 0):
            raise ValueError(f"coarse_variants must weight some of {sorted(COARSE_VARIANTS)}")
        if (self.max_support < 1 or self.queries < 1 or len(self.level_weights) != len(LEVELS)
                or not all(0 <= value <= 1 for value in (self.empty_query_prob, self.distractor_query_prob,
                                                         self.zero_support_prob, self.coarse_prob,
                                                         self.continuous_prob, self.empty_support_prob,
                                                         self.nochange_query_share))):
            raise ValueError("Invalid episode configuration")


class SceneCorpus:
    """Scene manifest + optional float16 store; restricted to allowed corpus tiers.

    semantic_families: families labeled by pathology meaning instead of density (as the clinicians'
    Appearance / Disappearance and the synthetic pathology GT do): a change whose pathology appears or
    progresses is positive over its whole extent, one that resolves or regresses is negative, whatever the
    density does (a new bulla darkens the image but is an appearance). PATHOLOGY_DIRECTION flips families
    whose edit can undo the pathology (a shrinking heart = cardiomegaly resolving).

    label_rule "pure" (pure missions): every change is labeled by appearance (+) / disappearance (-) of its own
    change and gets the image direction of its appearance ("dense": appearing brightens, "lucent": appearing
    darkens); every mission carries that direction, so no mission mixes the two (pure_label). Two-sided changes
    (density "mixed": a shift brightens one side and darkens the other) are never a mission, only distractors.

    split: the scenes loaded, "train" (training corpora) or "val" (a held-out corpus of validation-split CTs,
    generate_supervoxel_corpus --split val, for validating the training missions).
    """

    def __init__(self, root, allowed_tiers=("T1", "T2"), store=None, semantic_families=(), extra_roots=(),
                 label_rule="semantic", split="train"):
        if label_rule not in LABEL_RULES:
            raise ValueError(f"label_rule must be one of {LABEL_RULES}")
        if label_rule == "pure" and semantic_families:
            raise ValueError("label_rule 'pure' labels every family by appearance; leave semantic_families empty")
        self.root = Path(root)
        allowed = set(allowed_tiers)
        sources = [(self.root, store if store is not None else self.root / "_store")]
        sources += [(Path(extra), Path(extra) / "_store") for extra in (extra_roots or ())]
        self.records, self._source, self._roots, self._stores = [], [], [], []
        for index, (folder, store_path) in enumerate(sources):
            lines = (folder / "manifest_scenes.jsonl").read_text(encoding="utf-8").splitlines()
            selected = [record for record in (json.loads(line) for line in lines if line.strip())
                        if set(record["corpus_tiers"]) <= allowed and record.get("split") == split]
            self.records += selected
            self._source += [index] * len(selected)
            self._roots.append(folder)
            self._stores.append(ArrayStore(store_path) if Path(store_path).is_dir() else None)
        if not self.records:
            raise ValueError(f"No {split} scenes for the allowed tiers")
        if len({record["scene_id"] for record in self.records}) != len(self.records):
            raise ValueError("Scene ids repeat across corpora (generate extra corpora with --first_scene)")
        self.store = self._stores[0]
        self.label_rule = label_rule
        self.semantic_families = frozenset(semantic_families)
        self._semantic: Dict[int, List[tuple]] = {}
        for row, record in enumerate(self.records):
            for position, change in enumerate(record["changes"]):
                if not change.get("realized"):
                    continue
                if label_rule == "pure":
                    mission, sign, direction = pure_label(change)
                    change["density_gt_sign"], change["mission"] = change["gt_sign"], mission
                    if not mission:
                        continue  # two-sided: keeps its density map, never a target
                    change["appearance_direction"] = direction
                elif change["family"] in self.semantic_families:
                    sign = _semantic_sign(change)
                    change["density_gt_sign"] = change["gt_sign"]
                else:
                    continue
                change["gt_sign"] = "positive" if sign > 0 else "negative"
                self._semantic.setdefault(row, []).append((position, sign))
        self.patients = [record["patient_key"] for record in self.records]
        self._ellipses: Dict[int, list] = {}
        self.index: Dict[str, Dict[str, List[int]]] = {level: {} for level in LEVELS}
        self.tasks: Dict[str, Task] = {}
        for row, record in enumerate(self.records):
            for change in record["changes"]:
                if not change.get("realized") or change.get("mission") is False:
                    continue
                for level in LEVELS:
                    task = Task.from_change(level, change)
                    scenes = self.index[level].setdefault(task.key, [])
                    if not scenes or scenes[-1] != row:
                        scenes.append(row)
                    self.tasks[task.key] = task

    def images(self, row):
        record, store = self.records[row], self._stores[self._source[row]]
        if store is not None:
            return store.pair(record["scene_id"])
        folder = self._roots[self._source[row]] / record["scene_dir"]
        return tuple(_norm01(_to_chw(_load_nii_2d(str(folder / record["files"][name])), SIZE))
                     for name in ("prior", "current"))

    def maps(self, row):
        record, store = self.records[row], self._stores[self._source[row]]
        if store is not None:
            maps = store.scene_maps(record["scene_id"])
        else:
            folder = self._roots[self._source[row]] / record["scene_dir"]
            maps = torch.from_numpy(np.load(folder / record["files"]["changes"])["maps"].astype(np.float32))
        if row in self._semantic:
            maps = maps.clone()
            for position, sign in self._semantic[row]:
                maps[position] = sign * maps[position].abs()
        return maps

    def ellipses(self, row):
        if row not in self._ellipses:
            record = self.records[row]
            path = self._roots[self._source[row]] / record["scene_dir"] / record["files"]["ellipses"]
            groups = json.loads(path.read_text(encoding="utf-8"))
            for position, sign in self._semantic.get(row, ()):
                label = "Appearance" if sign > 0 else "Disappearance"
                groups[position] = [dict(item, label=label) for item in groups[position]]
            self._ellipses[row] = groups
        return self._ellipses[row]


class NoChangePairs:
    """Train-split pathology-set pairs without any pathology (devices, positioning, inspiration only; the
    validation image style). Their target is zero everywhere. Train split only, so their patients never
    appear in the validation or test pairs."""

    def __init__(self, dataset_root, store=None):
        self.root = Path(dataset_root)
        self.records = [record for record in _read_manifest(str(dataset_root))
                        if record.get("split") == "train" and is_no_change(record)]
        if not self.records:
            raise ValueError(f"No train-split no-change pairs in {dataset_root}")
        self.keys = [record["pair_id"] for record in self.records]
        self.patients = [record_patient(record) for record in self.records]
        self.store = ArrayStore(store) if store and Path(store).is_dir() else None
        if self.store is not None:
            missing = [key for key in self.keys if key not in self.store.index]
            if missing:
                raise ValueError(f"{len(missing)} no-change pairs are missing from {store}; rebuild it")

    def __len__(self):
        return len(self.keys)

    def images(self, index):
        if self.store is not None:
            return self.store.pair(self.keys[index])
        record, folder = self.records[index], self.root / self.keys[index]

        def path(key, name):
            value = record.get(key)
            return value if value and Path(value).is_file() else folder / name

        return tuple(_norm01(_to_chw(_load_nii_2d(str(path(key, name))), SIZE))
                     for key, name in (("prior_path", "prior.nii.gz"), ("current_path", "current.nii.gz")))


def _semantic_sign(change):
    mode = change.get("timepoint")
    if mode in SEMANTIC_POSITIVE_MODES:
        sign = 1
    elif mode in SEMANTIC_NEGATIVE_MODES:
        sign = -1
    else:
        raise ValueError(f"{change['family']}: semantic sign needs an appear/resolve/progress/regress timepoint, "
                         f"got {mode!r}")
    direction = PATHOLOGY_DIRECTION.get(change["family"])
    return sign * (direction(change.get("params") or {}) if direction else 1)


def pure_label(change):
    """label_rule "pure": (is a mission, appearance sign, appearance direction). The appearance sign is the
    change's timepoint mode (x PATHOLOGY_DIRECTION); the direction is what the image does when the change
    appears: "dense" (brightens) or "lucent" (darkens), from the density footprint and the mode (a resolving
    densification darkens the current image but is a dense change). Two-sided changes (density "mixed")
    are no mission."""
    density = change.get("density_gt_sign", change["gt_sign"])
    if density not in ("positive", "negative"):
        return False, None, None
    sign = _semantic_sign(change)
    return True, sign, "dense" if (density == "positive") == (sign > 0) else "lucent"


def task_target(maps, changes, task, threshold=0.001):
    """Signed target of tau, ignore mask (opposite-sign overlaps), and the all-change target."""
    if len(changes) != maps.shape[0]:
        raise ValueError("Change records and maps disagree")
    selected = torch.tensor([task.matches(change) for change in changes], dtype=torch.bool)
    realized = torch.tensor([bool(change.get("realized")) for change in changes], dtype=torch.bool)
    shape = maps.shape[1:]

    def combine(mask):
        if not bool(mask.any()):
            return torch.zeros(shape), torch.zeros(shape, dtype=torch.bool)
        chosen = maps[mask]
        positive, negative = (chosen > threshold).any(0), (chosen < -threshold).any(0)
        return chosen.sum(0).clamp(-1, 1), positive & negative

    target, conflict = combine(selected)
    others, _ = combine(realized & ~selected)
    everything, all_conflict = combine(realized)
    opposite = (((target > threshold) & (others < -threshold))
                | ((target < -threshold) & (others > threshold)))
    return target, conflict | opposite, everything, all_conflict


def coarse_target(target, ellipses, changes, task, variant, rng, shape=(SIZE, SIZE)):
    """Coarse signed label (+-0.5) in the saved frame; ignore marks pixels with both signs."""
    if variant == "ellipse" or variant == "drop":
        items = [ellipse for change, group in zip(changes, ellipses) if task.matches(change)
                 for ellipse in group]
        if variant == "drop" and len(items) > 1:
            items.pop(int(rng.integers(len(items))))
        positive, negative = rasterize_ellipses(items, shape)
    else:
        positive, negative = (target > 0).numpy(), (target < 0).numpy()
        if variant == "bbox":
            positive, negative = (_boxes(mask) for mask in (positive, negative))
        elif variant == "dilate":
            radius = int(rng.integers(5, 16))
            positive, negative = (ndi.binary_dilation(mask, iterations=radius) if mask.any() else mask
                                  for mask in (positive, negative))
        elif variant == "erode":
            radius = int(rng.integers(2, 7))
            positive, negative = (ndi.binary_erosion(mask, iterations=radius) for mask in (positive, negative))
        else:
            raise ValueError(f"Unknown coarse variant {variant}")
    signed = torch.from_numpy(positive.astype(np.float32) * 0.5 - negative.astype(np.float32) * 0.5)
    return signed, torch.from_numpy(positive & negative)


def _boxes(mask):
    labels, count = ndi.label(mask, EIGHT_CONNECTED)
    output = np.zeros_like(mask)
    for region in ndi.find_objects(labels):
        if region is not None:
            output[region] = True
    return output


def log_uniform_int(rng, maximum):
    return min(maximum, max(1, int(math.floor(math.exp(rng.uniform(0, math.log(maximum + 1)))))))


class EpisodeSampler:
    def __init__(self, corpus: SceneCorpus, config: EpisodeConfig, nochange: Optional[NoChangePairs] = None):
        config.validate()
        if (config.empty_support_prob or config.nochange_query_share) and nochange is None:
            raise ValueError("empty_support_prob / nochange_query_share need the no-change pairs (NoChangePairs)")
        self.corpus, self.config, self.nochange = corpus, config, nochange
        self.eligible = {level: [key for key, rows in corpus.index[level].items()
                                 if len({corpus.patients[row] for row in rows}) >= 2]
                         for level in LEVELS}
        if not any(self.eligible.values()):
            raise ValueError("No task has positives from at least two patients")
        self.distractor_rows = [row for row, record in enumerate(corpus.records)
                                if record.get("realized_changes", 0) >= 2]

    def patient(self, item):
        if isinstance(item, tuple):
            return self.nochange.patients[item[1]]
        return self.corpus.patients[item]

    def _no_change_item(self, rng, excluded=frozenset()):
        """A random no-change pair whose patient is not in excluded; None if there is none."""
        for _ in range(64):
            index = int(rng.integers(len(self.nochange)))
            if self.nochange.patients[index] not in excluded:
                return (NO_CHANGE, index)
        allowed = [index for index, patient in enumerate(self.nochange.patients) if patient not in excluded]
        return (NO_CHANGE, allowed[int(rng.integers(len(allowed)))]) if allowed else None

    def sample(self, rng, support_size=None, _depth=0):
        corpus, config = self.corpus, self.config
        requested = support_size  # a forced size survives a resample (fixed_episodes); training passes None
        weights = np.array([w if self.eligible[level] else 0 for w, level in zip(config.level_weights, LEVELS)])
        level = LEVELS[int(rng.choice(len(LEVELS), p=weights / weights.sum()))]
        key = self.eligible[level][int(rng.integers(len(self.eligible[level])))]
        task = corpus.tasks[key]
        positives = corpus.index[level][key]
        positive_set = set(positives)
        queries = []
        for _ in range(config.queries):
            if rng.random() < config.empty_query_prob:
                if config.nochange_query_share and rng.random() < config.nochange_query_share:
                    queries.append(self._no_change_item(rng))
                    continue
                row = None
                for _attempt in range(20):
                    candidate = int(rng.integers(len(corpus.records)))
                    if candidate not in positive_set:
                        row = candidate
                        break
                if row is None:
                    row = positives[int(rng.integers(len(positives)))]
            elif self.distractor_rows and rng.random() < config.distractor_query_prob:
                candidates = [row for row in positives if row in self._distractor_set()]
                row = (candidates[int(rng.integers(len(candidates)))] if candidates
                       else positives[int(rng.integers(len(positives)))])
            else:
                row = positives[int(rng.integers(len(positives)))]
            queries.append(row)
        query_patients = {self.patient(item) for item in queries}
        pool = [row for row in positives if corpus.patients[row] not in query_patients]
        if support_size is None:
            # Without supports a pure mission's direction is unknown: zero supports only for dense (or undirected) tasks.
            zero = level == "any" and task.direction in (None, "dense") and rng.random() < config.zero_support_prob
            support_size = 0 if zero else log_uniform_int(rng, config.max_support)
        support_size = min(support_size, len(pool))
        if support_size == 0 and level != "any":
            if _depth > 50:
                raise ValueError("Could not sample supports from patients disjoint from the queries")
            return self.sample(rng, requested, _depth + 1)
        supports = [pool[index] for index in rng.permutation(len(pool))[:support_size]]
        if config.empty_support_prob and len(supports) > 1:  # >= 1 real support keeps the mission defined
            empty = rng.random(len(supports)) < config.empty_support_prob
            if empty.all():
                empty[int(rng.integers(len(supports)))] = False
            supports = [(self._no_change_item(rng, query_patients) or row) if flag else row
                        for row, flag in zip(supports, empty)]
        coarse = config.label_mode != "tight" and rng.random() < config.coarse_prob
        episode = dict(task=task, supports=supports, queries=queries, coarse=coarse,
                       coarse_variant=_choice(rng, config.coarse_variants or COARSE_VARIANTS) if coarse else None)
        # Drawn last and only for mixed, so boolean / continuous runs sample exactly the same episodes.
        if config.label_values == "mixed":
            continuous = rng.random() < config.continuous_prob
        else:
            continuous = config.label_values == "continuous"
        episode["style"] = "continuous" if continuous and not coarse else "boolean"  # ellipses are boolean
        return episode

    def _distractor_set(self):
        if not hasattr(self, "_distractors"):
            self._distractors = set(self.distractor_rows)
        return self._distractors


def _choice(rng, weights):
    names = list(weights)
    probabilities = np.array([weights[name] for name in names], np.float64)
    return names[int(rng.choice(len(names), p=probabilities / probabilities.sum()))]


def orient(config, tensor):
    return orient_tensor(tensor, config.rotation_k, config.flip_horizontal)


def materialize(corpus: SceneCorpus, episode, config: EpisodeConfig, rng, nochange: Optional[NoChangePairs] = None):
    """Load and orient tensors; returns the dict consumed by the few-shot trainer."""
    task = episode["task"]
    none_mask = torch.zeros((1, SIZE, SIZE), dtype=torch.bool)

    def item(row, role):
        if isinstance(row, tuple):  # no-change pair: empty target, nothing ignored
            if nochange is None:
                raise ValueError("The episode has no-change pairs but no NoChangePairs was given")
            prior, current = nochange.images(row[1])
            zero = torch.zeros((1, SIZE, SIZE))
            return [orient(config, tensor) for tensor in (prior, current, zero, none_mask, zero, none_mask)]
        record = corpus.records[row]
        prior, current = corpus.images(row)
        maps = corpus.maps(row)
        target, ignore, everything, all_ignore = task_target(maps, record["changes"], task,
                                                             config.target_threshold)
        coarse = episode["coarse"] and (role == "support" or config.label_mode == "coarse_both")
        if coarse:
            target, ignore = coarse_target(target, corpus.ellipses(row), record["changes"], task,
                                           episode["coarse_variant"], rng)
        tensors = [prior, current, target[None], ignore[None], everything[None], all_ignore[None]]
        return [orient(config, tensor) for tensor in tensors]

    supports = [item(row, "support") for row in episode["supports"]]
    queries = [item(row, "query") for row in episode["queries"]]

    def stack(items, position, dtype=torch.float32):
        if not items:
            return torch.zeros((0, 1, SIZE, SIZE), dtype=dtype)
        return torch.stack([entry[position] for entry in items]).to(dtype)

    def identifier(row):
        return f"{NO_CHANGE}:{nochange.keys[row[1]]}" if isinstance(row, tuple) else corpus.records[row]["scene_id"]

    return dict(
        task=task.key, level=task.level, n=len(supports), coarse=bool(episode["coarse"]),
        coarse_variant=episode["coarse_variant"] or "", style=episode.get("style", "boolean"),
        support_prior=stack(supports, 0), support_curr=stack(supports, 1),
        support_gt=stack(supports, 2), support_ignore=stack(supports, 3, torch.bool),
        query_prior=stack(queries, 0), query_curr=stack(queries, 1),
        query_gt=stack(queries, 2), query_ignore=stack(queries, 3, torch.bool),
        query_all_gt=stack(queries, 4), query_all_ignore=stack(queries, 5, torch.bool),
        support_ids=[identifier(row) for row in episode["supports"]],
        query_ids=[identifier(row) for row in episode["queries"]],
        empty_supports=sum(isinstance(row, tuple) for row in episode["supports"]),
        nochange_queries=sum(isinstance(row, tuple) for row in episode["queries"]))


class EpisodeDataset(torch.utils.data.Dataset):
    """Deterministic episodes: (seed, epoch, index) -> one task batch. Use batch_size=None."""

    def __init__(self, corpus, config, episodes_per_epoch, seed=42, nochange=None):
        self.sampler = EpisodeSampler(corpus, config, nochange)
        self.corpus, self.config, self.nochange = corpus, config, nochange
        self.episodes_per_epoch, self.seed, self.epoch = int(episodes_per_epoch), int(seed), 0

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def __len__(self):
        return self.episodes_per_epoch

    def __getitem__(self, index):
        rng = np.random.default_rng([self.seed, self.epoch, int(index)])
        return materialize(self.corpus, self.sampler.sample(rng), self.config, rng, self.nochange)


def fixed_episodes(corpus, config, n_values=(1, 4, 16), per_n=64, seed=0, nochange=None):
    """Fixed validation episodes drawn by the training sampler (missions, queries, distractors as in training):
    per support size n, per_n episodes with n supports (fewer when a task has fewer scenes of other patients).
    Deterministic in (seed, n, index); items dict(n, index, episode)."""
    sampler = EpisodeSampler(corpus, config, nochange)
    return [dict(n=n, index=index, episode=sampler.sample(np.random.default_rng([seed, n, index]), support_size=n))
            for n in n_values for index in range(per_n)]


def describe_episode(corpus, item):
    """A fixed episode by its task and scene ids (for hashes and reports)."""
    def identifier(row):
        return f"{NO_CHANGE}:{row[1]}" if isinstance(row, tuple) else corpus.records[row]["scene_id"]

    episode = item["episode"]
    return dict(n=item["n"], index=item["index"], task=episode["task"].key,
                supports=[identifier(row) for row in episode["supports"]],
                queries=[identifier(row) for row in episode["queries"]])
