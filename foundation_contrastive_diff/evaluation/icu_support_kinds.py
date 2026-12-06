"""ICU support-kind study (FEW_SHOT_DIFF_PLAN.md section 6): how the kind of clinician labels given to the supports
changes the ICU-100 result, for heads of several runs side by side. Support kinds:

    consensus_k   pixels marked by >= k of the 5 clinicians (k = 1..5; consensus_1 = union, the reference kind)
    votes         every label, 1/5 per clinician (continuous)
    majority_1    union; where the clinicians disagree on the sign, the majority sign (a tie: half each)
    split_1       union; both signs in the clinicians' vote share
    mixed         every support pair labelled by one clinician, drawn anew for every support set (each clinician
                  labels about n / 5 of the supports)
    reader:X      one clinician's labels for every support (a pair X left empty is a no-change support)
    without:X     union of the other clinicians (leave one clinician out), scored against X only

Queries: all 100 pairs; supports from other patients (patient groups); n 1/4/16/64, 5 draws; kinds with the same
support pool use the same support pairs. Every map is scored at every threshold of the grid: |score| > t,
components > 250 px, one-to-many region terms against each clinician (the review's F1), pixel counts (signed
Dice) and scored area. Support kinds change how strong and how large the maps are, so every number is at a threshold
chosen by cross-validation: chosen on the other patient groups, applied to the held-out group, pooled. The bootstrap
resamples patients and repeats the choice. Reported per head: F1 by kind and n (vs union supports); the clinician's
own labels vs the other clinicians' (with leave-one-clinician-out); the setting (kind, n, threshold) chosen on ICU and
the F1 to expect from that choice; paired head comparisons (--compare).

    python -m evaluation.icu_support_kinds --runs_root RUNS --clinical_root CLIN --arm_a_checkpoint A \
        --heads r7_fsdiff=run_few_shot_6_9_12_run7_wide_empty:fsdiff ... --output OUT --work_dir W --workers 16

--work_dir keeps the scored terms of every finished kind, so a stopped study resumes there. Writes index.md,
summary.json and figures (publishable).
"""

from __future__ import annotations

import argparse
import importlib
import json
import multiprocessing
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import binary_dilation, label

from evaluation import evaluate_few_shot, few_shot_eval, few_shot_manifests
from evaluation.evaluate_clinical import icu_patients, restore_prediction
from evaluation.icu_breakdown import load_heads, parse_heads, reference_components
from evaluation.icu_support_study import UNION_SIGN_MODES, SupportModes, VotePredictor
from evaluation.sweep_clinical_postprocessing import STRUCTURE

THRESHOLDS = (0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.75, 0.9)
REFERENCE_KIND = "consensus_1"
PRIMARY_N = 16
LEGACY_THRESHOLD = "0.75"
FREE = "support-free"
DESCRIPTIONS = dict(votes="every label, 1/5 per clinician (continuous)",
                    majority_1="union; sign disagreements: majority sign, a tie half each",
                    split_1="union; both signs in the clinicians' vote share",
                    mixed="each support pair labelled by one clinician, drawn per support set")


# ---------------------------------------------------------------------------- support kinds
def default_kinds(readers):
    return ([f"consensus_{k}" for k in range(1, len(readers) + 1)] + ["votes", *UNION_SIGN_MODES, "mixed"]
            + [f"reader:{reader}" for reader in readers] + [f"without:{reader}" for reader in readers])


def describe(kind, count):
    if kind.startswith("consensus_"):
        k = int(kind.rsplit("_", 1)[1])
        return f"pixels marked by >= {k} of {count}" + (" (union, reference)" if k == 1 else "")
    if kind.startswith("reader:"):
        return f"{kind.split(':', 1)[1]}'s labels only"
    if kind.startswith("without:"):
        return f"union of the other clinicians; scored against {kind.split(':', 1)[1]} only"
    return DESCRIPTIONS.get(kind, kind)


def scored_readers(kind, readers):
    """Reader indices a kind is scored against: without:X only against X (whose labels are not in the supports)."""
    if kind.startswith("without:"):
        return [list(readers).index(kind.split(":", 1)[1])]
    return list(range(len(readers)))


def kind_pool(source, pairs, kind):
    """One clinician's labels: every pair (an empty label is a no-change support); other kinds: labelled pairs."""
    if kind.startswith("reader:"):
        return list(pairs)
    return [key for key in pairs if source.nonempty(key, kind)]


def mixed_manifest(manifest, readers, seed):
    """Every support of every support set labelled by one clinician: the clinicians in turn over the shuffled
    supports from a random start, so each labels n / len(readers) of them (+-1); keys become '<pair>@<clinician>'."""
    entries = []
    for entry in manifest["entries"]:
        rng = np.random.default_rng([seed, entry["n"], entry["draw"], entry["group"]])
        order, offset = rng.permutation(len(entry["support"])), int(rng.integers(len(readers)))
        assigned = {entry["support"][index]: readers[(offset + position) % len(readers)]
                    for position, index in enumerate(order)}
        entries.append(dict(entry, support=[f"{key}@{assigned[key]}" for key in entry["support"]]))
    mixed = dict(manifest, entries=entries)
    mixed["meta"] = dict(manifest["meta"], sha256=few_shot_manifests.manifest_hash(mixed))
    return mixed


# ---------------------------------------------------------------------------- scoring
def score_native(native, references, masks, thresholds, cc_cutoff=250):
    """One native-geometry signed map against every clinician at every threshold: region terms [T, readers, 4]
    (predicted, reference, matched predicted, matched reference regions; both signs summed; the review's one-to-many
    rules), pixel counts [T, readers, 3] (predicted with the clinician's sign, predicted, reference) and the scored
    area [T]. references: reference_components per clinician; masks: (positive, negative) per clinician."""
    from evaluation import evaluate_subset_clinical_ov as original

    cutoff = cc_cutoff * native.size / (512 * 512)
    terms = np.zeros((len(thresholds), len(references), 4), np.int64)
    pixels = np.zeros((len(thresholds), len(references), 3), np.int64)
    area = np.zeros(len(thresholds))
    reference_pixels = [[int(mask.sum()) for mask in pair] for pair in masks]
    for index, threshold in enumerate(thresholds):
        scored = np.zeros(native.shape, bool)
        for sign, mask in enumerate((native > threshold, native < -threshold)):
            labels, _ = label(mask, STRUCTURE)
            keep = np.bincount(labels.ravel()) > cutoff
            keep[0] = False
            labels = np.where(keep[labels], labels, 0)
            kept = labels > 0
            scored |= kept
            near = binary_dilation(kept, structure=original.STRUCTURE)
            count, total = int(keep.sum()), int(kept.sum())
            for reader, reference in enumerate(references):
                part = reference[sign]
                terms[index, reader] += (count, part["count"], np.unique(labels[part["near"] & kept]).size,
                                         np.unique(part["labels"][near & (part["labels"] > 0)]).size)
                pixels[index, reader] += (int((kept & masks[reader][sign]).sum()), total, reference_pixels[reader][sign])
        area[index] = scored.mean()
    return terms, pixels, area


class MapScorer:
    """Scores 512 x 512 model-frame maps of an ICU source (clinicians' regions labelled once per pair)."""

    def __init__(self, source, thresholds, cc_cutoff=250):
        self.source, self.thresholds, self.cc_cutoff, self.cache = source, tuple(thresholds), cc_cutoff, {}

    def __call__(self, key, signed):
        if key not in self.cache:
            loaded = self.source.load(key)
            masks = [tuple(np.asarray(mask, bool) for mask in loaded["annotations"][reader])
                     for reader in self.source.readers]
            self.cache[key] = (loaded["shape"], reference_components(masks), masks)
        shape, references, masks = self.cache[key]
        native = restore_prediction(signed, shape, self.source.rotation_k, self.source.flip)
        return score_native(native, references, masks, self.thresholds, self.cc_cutoff)


_WORKER = {}


def _init_worker(clinical_root, rotation_k, flip, thresholds, cc_cutoff):
    torch.set_num_threads(1)
    _WORKER["scorer"] = MapScorer(few_shot_eval.ICUPairSource(clinical_root, rotation_k, flip, 1), thresholds,
                                  cc_cutoff)


def _score_in_worker(key, signed):
    return _WORKER["scorer"](key, signed)


class Scorer:
    """Scores maps in the calling process (workers = 0) or in a spawned process pool, with a bound on the maps
    waiting to be scored; collect() returns [(tag, (terms, pixels, area))] in submission order."""

    def __init__(self, source, thresholds, cc_cutoff=250, workers=0, clinical_root=None, max_pending=None):
        self.pool, self.items, self.running = None, [], set()
        self.max_pending = max_pending or 8 * max(workers, 1)
        if workers:
            module = importlib.import_module("evaluation.icu_support_kinds")  # picklable by module name
            self.job = module._score_in_worker
            self.pool = ProcessPoolExecutor(
                workers, mp_context=multiprocessing.get_context("spawn"), initializer=module._init_worker,
                initargs=(clinical_root, source.rotation_k, source.flip, tuple(thresholds), cc_cutoff))
        else:
            self.local = MapScorer(source, thresholds, cc_cutoff)

    def submit(self, tag, key, signed):
        array = np.ascontiguousarray(signed.reshape(signed.shape[-2:]).float().cpu().numpy())
        if self.pool is None:
            self.items.append((tag, self.local(key, array)))
            return
        future = self.pool.submit(self.job, key, array)
        self.items.append((tag, future))
        self.running.add(future)
        while len(self.running) > self.max_pending:
            _, self.running = wait(self.running, return_when=FIRST_COMPLETED)

    def collect(self):
        items, self.items, self.running = self.items, [], set()
        return [(tag, value.result() if self.pool is not None else value) for tag, value in items]

    def close(self):
        if self.pool is not None:
            self.pool.shutdown()


def run_kind(manifest, source, extractor, predictors, kind, scorer, query_chunk=8):
    """Every (support set, query) of the manifest, supports labelled as `kind`; maps go to the scorer."""
    def loader(key):
        return source.item(key, kind)

    for number, entry in enumerate(manifest["entries"], 1):
        bundle = few_shot_eval.SupportBundle(entry["support"], extractor, loader)
        for start in range(0, len(entry["queries"]), query_chunk):
            chunk = entry["queries"][start:start + query_chunk]
            query = extractor.pairs(chunk, loader)
            for name, predictor in predictors.items():
                prediction = few_shot_eval.predict(predictor, query, bundle.tokens, bundle.labels, bundle.targets)
                for index, key in enumerate(chunk):
                    scorer.submit((name, entry["n"], entry["draw"], key), key, prediction[index])
        if number % 20 == 0:
            print(f"[support kinds] {kind}: {number}/{len(manifest['entries'])} support sets", flush=True)
    return scorer.collect()


def run_free(pairs, source, extractor, predictors, scorer, query_chunk=8):
    def loader(key):
        return source.item(key, REFERENCE_KIND)

    for start in range(0, len(pairs), query_chunk):
        chunk = pairs[start:start + query_chunk]
        query = extractor.pairs(chunk, loader)
        for name, predictor in predictors.items():
            prediction = few_shot_eval.predict(predictor, query, None, None, None)
            for index, key in enumerate(chunk):
                scorer.submit((name, 0, 0, key), key, prediction[index])
    return scorer.collect()


def assemble(scored, pairs, draws):
    """{name: {n: dict(terms [draws, pairs, T, readers, 4], pixels [.., 3], area [draws, pairs, T])}}; n = 0 is
    support-free (one draw)."""
    position = {key: index for index, key in enumerate(pairs)}
    output, filled = {}, {}
    for (name, n, draw, key), (terms, pixels, area) in scored:
        slot = output.setdefault(name, {}).get(n)
        if slot is None:
            count = draws if n else 1
            slot = output[name][n] = dict(terms=np.zeros((count, len(pairs)) + terms.shape, np.int32),
                                          pixels=np.zeros((count, len(pairs)) + pixels.shape, np.int32),
                                          area=np.zeros((count, len(pairs)) + area.shape, np.float32))
            filled[(name, n)] = np.zeros((count, len(pairs)), bool)
        slot["terms"][draw, position[key]], slot["pixels"][draw, position[key]] = terms, pixels
        slot["area"][draw, position[key]] = area
        filled[(name, n)][draw, position[key]] = True
    for (name, n), mask in filled.items():
        if not mask.all():
            raise ValueError(f"{name} n={n}: not every (draw, pair) was scored")
    return output


def _work_path(work_dir, kind):
    return Path(work_dir) / kind.replace(":", "_")


def save_kind(work_dir, kind, meta, results):
    path = _work_path(work_dir, kind)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path.with_suffix(".npz"), **{f"{name}|{n}|{part}": value for name, by_n in results.items()
                                                     for n, slot in by_n.items() for part, value in slot.items()})
    path.with_suffix(".json").write_text(json.dumps(meta, indent=1, sort_keys=True) + "\n", encoding="utf-8")


def load_kind(work_dir, kind, meta):
    path = _work_path(work_dir, kind)
    if not (path.with_suffix(".json").is_file() and path.with_suffix(".npz").is_file()):
        return None
    if json.loads(path.with_suffix(".json").read_text(encoding="utf-8")) != json.loads(json.dumps(meta, sort_keys=True)):
        print(f"[support kinds] {path.with_suffix('.json')} is from another setting; scoring {kind} again", flush=True)
        return None
    results = {}
    with np.load(path.with_suffix(".npz")) as stored:
        for name in stored.files:
            head, n, part = name.rsplit("|", 2)
            results.setdefault(head, {}).setdefault(int(n), {})[part] = stored[name]
    return results


# ---------------------------------------------------------------------------- statistics
def region_f1(counts, refs=None):
    """counts [..., draws, readers, 4] -> one-to-many F1 per reader (empty: 1), mean over refs, then over draws."""
    counts = np.asarray(counts, np.float64)
    if refs is not None:
        counts = counts[..., refs, :]
    predicted, reference, matched_predicted, matched_reference = np.moveaxis(counts, -1, 0)
    total = predicted + reference
    return np.where(total > 0, (matched_predicted + matched_reference) / np.maximum(total, 1), 1.0).mean(-1).mean(-1)


def pixel_dice(counts, refs=None):
    """counts [..., draws, readers, 3] -> signed Dice per reader (empty: 1), mean over refs, then over draws."""
    counts = np.asarray(counts, np.float64)
    if refs is not None:
        counts = counts[..., refs, :]
    agree, predicted, reference = np.moveaxis(counts, -1, 0)
    total = predicted + reference
    return np.where(total > 0, 2 * agree / np.maximum(total, 1), 1.0).mean(-1).mean(-1)


def patient_weights(pairs, patients, count, seed):
    """Bootstrap weights [count, pairs]: patients resampled with replacement, each pair weighted by its patient."""
    codes = sorted({patients[key] for key in pairs})
    member = np.array([codes.index(patients[key]) for key in pairs])
    draws = np.random.default_rng(seed).integers(0, len(codes), size=(count, len(codes)))
    return np.stack([np.bincount(draw, minlength=len(codes)) for draw in draws])[:, member].astype(np.float64)


def _ci(samples):
    return [float(np.quantile(samples, .025)), float(np.quantile(samples, .975))]


def cross_validate(terms, group, refs, weights=None, pixels=None, area=None, chunk=100):
    """terms [C, draws, pairs, readers, 4] of C candidates: for each query group the candidate with the best F1 on
    the other groups is applied to that group, and the held-out counts are pooled (F1, pixel Dice and mean scored
    area of the held-out choices). Ties go to the first candidate. With bootstrap weights [B, pairs] the choice is
    repeated on every resample ('samples')."""
    terms = np.asarray(terms, np.float64)[..., refs, :]
    group = np.asarray(group)
    folds = np.unique(group)
    held = np.zeros(terms.shape[1:2] + terms.shape[3:])
    held_pixels = None if pixels is None else np.zeros(held.shape[:-1] + (3,))
    choices, held_area = [], 0.0
    for fold in folds:
        inside = group == fold
        best = int(np.argmax(region_f1(terms[:, :, ~inside].sum(2))))
        choices.append(best)
        held += terms[best][:, inside].sum(1)
        if pixels is not None:
            held_pixels += np.asarray(pixels[best], np.float64)[:, inside][..., refs, :].sum(1)
        if area is not None:
            held_area += float(np.asarray(area[best], np.float64)[:, inside].sum(1).mean())
    apparent = region_f1(terms.sum(2))
    result = dict(f1=float(region_f1(held)), choices=choices, apparent=apparent, in_sample=int(apparent.argmax()))
    if pixels is not None:
        result["dice"] = float(pixel_dice(held_pixels))
    if area is not None:
        result["area"] = held_area / terms.shape[2]
    if weights is None:
        return result
    count, draws, pairs = terms.shape[:3]
    shape = (count, draws) + terms.shape[3:]
    flat = terms.transpose(2, 0, 1, 3, 4).reshape(pairs, -1)
    samples = []
    for start in range(0, len(weights), chunk):
        block = weights[start:start + chunk]
        rows, held = np.arange(len(block)), np.zeros((len(block), draws) + terms.shape[3:])
        for fold in folds:
            inside = group == fold
            best = region_f1((block[:, ~inside] @ flat[~inside]).reshape(len(block), *shape)).argmax(1)
            held += (block[:, inside] @ flat[inside]).reshape(len(block), *shape)[rows, best]
        samples.append(region_f1(held))
    result["samples"] = np.concatenate(samples)
    result["ci95"] = _ci(result["samples"])
    return result


def by_threshold(slot):
    """[T, draws, pairs, readers, k] views of one (head, kind, n) slot."""
    return (np.moveaxis(slot["terms"], 2, 0), np.moveaxis(slot["pixels"], 2, 0), np.moveaxis(slot["area"], 2, 0))


def kind_row(slot, group, refs, weights, thresholds):
    terms, pixels, area = by_threshold(slot)
    cv = cross_validate(terms, group, refs, weights, pixels, area)
    labels = [f"{threshold:g}" for threshold in thresholds]
    row = dict(f1=cv["f1"], dice=cv["dice"], area=cv["area"],
               thresholds=dict(Counter(labels[choice] for choice in cv["choices"])),
               by_threshold=dict(zip(labels, map(float, cv["apparent"]))),
               area_by_threshold=dict(zip(labels, map(float, area.mean((1, 2))))),
               best=dict(threshold=labels[cv["in_sample"]], f1=float(cv["apparent"].max())))
    if "ci95" in cv:
        row["ci95"] = cv["ci95"]
    return row, cv.get("samples")


def _difference(first, second, samples_first, samples_second):
    row = dict(difference=float(first - second))
    if samples_first is not None and samples_second is not None:
        row["ci95"] = _ci(samples_first - samples_second)
    return row


# ---------------------------------------------------------------------------- the study
def study(source, extractor, predictors, kinds, scorer, n_values=(1, 4, 16, 64), draws=5, groups=10,
          thresholds=THRESHOLDS, cc_cutoff=250, bootstrap=1000, seed=20261127, query_chunk=8, work_dir=None,
          heads_meta=None, target_threshold=0.001, magnitude_scale=0.25, compare=()):
    pairs = sorted(source.cases)
    readers = list(source.readers)
    patients = icu_patients(source.cases) or {key: key for key in pairs}
    supported = {name: predictor for name, predictor in predictors.items() if predictor.uses_support}
    free = {name: predictor for name, predictor in predictors.items() if not predictor.uses_support}
    setting = dict(heads=heads_meta or {}, thresholds=list(thresholds), cc_cutoff=cc_cutoff, pairs=pairs)
    results, info, group_of = {}, {}, None
    for kind in kinds:
        pool = kind_pool(source, pairs, kind)
        manifest = few_shot_manifests.icu_manifest(pairs, pool, patients=patients, n_values=tuple(n_values),
                                                   draws=draws, groups=groups, seed=seed)
        assigned = {key: entry["group"] for entry in manifest["entries"] for key in entry["queries"]}
        if group_of is not None and assigned != group_of:
            raise ValueError(f"Query groups of {kind} differ from those of {kinds[0]}")
        group_of = assigned
        dropped = sorted({item["n"] for item in manifest["unavailable"]})
        manifest = dict(manifest, entries=[entry for entry in manifest["entries"] if entry["n"] not in dropped])
        if kind == "mixed":
            manifest = mixed_manifest(manifest, readers, seed)
        meta = dict(setting, kind=kind, manifest_sha256=few_shot_manifests.manifest_hash(manifest))
        cached = load_kind(work_dir, kind, meta) if work_dir else None
        if cached is None:
            print(f"[support kinds] {kind}: pool {len(pool)}, n {[n for n in n_values if n not in dropped]}",
                  flush=True)
            chosen = {name: (VotePredictor(predictor, target_threshold, magnitude_scale)
                             if kind == "votes" and isinstance(predictor, few_shot_eval.HeadPredictor) else predictor)
                      for name, predictor in supported.items()}
            cached = assemble(run_kind(manifest, source, extractor, chosen, kind, scorer, query_chunk), pairs, draws)
            if work_dir:
                save_kind(work_dir, kind, meta, cached)
        results[kind] = cached
        slots = [key for entry in manifest["entries"] for key in entry["support"]]
        empty = sum(not any(np.asarray(mask).any() for mask in source.load(key.split("@")[0])["annotations"][
            key.split("@")[1]]) for key in slots if "@" in key)
        info[kind] = dict(pool=len(pool), empty_labels=sum(not source.nonempty(key, kind) for key in pool)
                          if kind.startswith("reader:") else 0,
                          empty_support_share=empty / len(slots) if kind == "mixed" and slots else None,
                          n_values=[n for n in n_values if n not in dropped], dropped_n=dropped,
                          manifest_sha256=manifest["meta"]["sha256"])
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
    for kind, by_name in results.items():
        for name, by_n in by_name.items():
            for n, slot in by_n.items():
                refs = scored_readers(kind, readers) if kind != FREE else everyone
                row, sample = kind_row(slot, group, refs, weights, thresholds)
                table.setdefault(name, {}).setdefault(kind, {})[f"n{n}"] = row
                samples[(name, kind, n)] = sample
    for name, by_kind in table.items():
        for kind, by_n in by_kind.items():
            if kind in (REFERENCE_KIND, FREE) or kind.startswith("without:"):
                continue
            for size, row in by_n.items():
                reference = by_kind.get(REFERENCE_KIND, {}).get(size)
                n = int(size[1:])
                if reference:
                    row["vs_union"] = _difference(row["f1"], reference["f1"], samples[(name, kind, n)],
                                                  samples[(name, REFERENCE_KIND, n)])
    adaptation = {name: adaptation_report(results, name, readers, group, weights) for name in supported}
    main_kinds = [kind for kind in kinds if not kind.startswith("without:")]
    selection = {name: selection_report(results, table, samples, name, main_kinds, readers, group, weights,
                                        thresholds, list(free)) for name in supported}
    comparisons = [comparison_report(table, samples, selection, first, second) for first, second in compare]
    return dict(kinds=list(kinds), info=info, readers=readers, pairs=len(pairs),
                patients=len(set(patients.values())), n_values=list(n_values), draws=draws, groups=groups,
                thresholds=[f"{threshold:g}" for threshold in thresholds], cc_cutoff=cc_cutoff, bootstrap=bootstrap,
                bootstrap_unit="patient", table=table, adaptation=adaptation, selection=selection,
                comparisons=comparisons)


def adaptation_report(results, name, readers, group, weights):
    """Per n, scored against each clinician X (threshold chosen against X): X's own labels, the other clinicians'
    single labels (mean), the union without X, the union, the consensus of a majority, mixed clinicians."""
    majority = f"consensus_{len(readers) // 2 + 1}"
    report = {}
    sizes = sorted(set.intersection(*[set(results[f"reader:{reader}"].get(name, {})) for reader in readers])
                   if all(f"reader:{reader}" in results for reader in readers) else set())
    for n in sizes:
        def cv(kind, reader):
            slot = results.get(kind, {}).get(name, {}).get(n)
            return None if slot is None else cross_validate(by_threshold(slot)[0], group, [reader], weights)

        matrix, columns = {}, {label: [] for label in ("own", "others", "without", "union", "majority", "mixed")}
        for index, reader in enumerate(readers):
            singles = {other: cv(f"reader:{other}", index) for other in readers}
            for other, result in singles.items():
                matrix.setdefault(f"reader:{other}", {})[reader] = result["f1"]
            entries = dict(own=[singles[reader]], others=[singles[other] for other in readers if other != reader],
                           without=[cv(f"without:{reader}", index)], union=[cv(REFERENCE_KIND, index)],
                           majority=[cv(majority, index)], mixed=[cv("mixed", index)])
            for label, found in entries.items():
                if all(found):
                    columns[label].append((np.mean([item["f1"] for item in found]),
                                           np.mean([item["samples"] for item in found], 0) if weights is not None
                                           else None))
                    if label not in ("own", "others"):
                        matrix.setdefault(label, {})[reader] = float(columns[label][-1][0])
        means = {label: (float(np.mean([value for value, _ in rows])),
                         np.mean([sample for _, sample in rows], 0) if weights is not None else None)
                 for label, rows in columns.items() if len(rows) == len(readers)}
        entry = dict(matrix=matrix, majority_kind=majority,
                     mean={label: dict(f1=value, **({"ci95": _ci(sample)} if sample is not None else {}))
                           for label, (value, sample) in means.items()})
        pairs_of = (("own", "others"), ("own", "union"), ("union", "without"), ("without", "own"),
                    ("mixed", "union"), ("majority", "union"))
        entry["differences"] = {f"{first} - {second}": _difference(means[first][0], means[second][0],
                                                                   means[first][1], means[second][1])
                                for first, second in pairs_of if first in means and second in means}
        report[f"n{n}"] = entry
    return report


def selection_report(results, table, samples, name, kinds, readers, group, weights, thresholds, free):
    """The setting chosen on ICU: (kind, n, threshold) by cross-validation over the patient groups, overall and
    per n, with the F1 to expect; paired with union supports at n = 16 and the support-free predictors."""
    everyone = list(range(len(readers)))

    def candidates(sizes):
        labels, stacks = [], []
        for kind in kinds:
            for n, slot in sorted(results.get(kind, {}).get(name, {}).items()):
                if n in sizes:
                    for index, threshold in enumerate(thresholds):
                        labels.append(f"{kind} n{n} @{threshold:g}")
                        stacks.append(slot["terms"][:, :, index])
        return labels, stacks

    report = {}
    all_sizes = sorted({n for kind in kinds for n in results.get(kind, {}).get(name, {})})
    for scope, sizes in [("any n", all_sizes)] + [(f"n{n}", [n]) for n in all_sizes]:
        labels, stacks = candidates(sizes)
        if not labels:
            continue
        cv = cross_validate(np.stack(stacks), group, everyone, weights)
        entry = dict(f1=cv["f1"], candidates=len(labels), chosen=dict(Counter(labels[c] for c in cv["choices"])),
                     in_sample_best=labels[cv["in_sample"]], in_sample_f1=float(cv["apparent"].max()))
        entry["optimism"] = entry["in_sample_f1"] - entry["f1"]
        if "ci95" in cv:
            entry["ci95"] = cv["ci95"]
        compared = {}
        union = table[name].get(REFERENCE_KIND, {}).get(f"n{PRIMARY_N}")
        if union:
            compared[f"{REFERENCE_KIND} n{PRIMARY_N}"] = (union["f1"], samples[(name, REFERENCE_KIND, PRIMARY_N)])
        for other in free:
            row = table.get(other, {}).get(FREE, {}).get("n0")
            if row:
                compared[other] = (row["f1"], samples[(other, FREE, 0)])
        entry["vs"] = {label: _difference(cv["f1"], value, cv.get("samples"), sample)
                       for label, (value, sample) in compared.items()}
        entry["samples"] = cv.get("samples")
        report[scope] = entry
    return report


def comparison_report(table, samples, selection, first, second):
    """Paired head comparison (same supports, same bootstrap resamples) per kind and n, and of the chosen settings."""
    rows = {}
    for kind, by_n in table.get(first, {}).items():
        for size, row in by_n.items():
            other = table.get(second, {}).get(kind, {}).get(size)
            if other:
                n = int(size[1:])
                rows.setdefault(kind, {})[size] = dict(first=row["f1"], second=other["f1"], **_difference(
                    row["f1"], other["f1"], samples[(first, kind, n)], samples[(second, kind, n)]))
    chosen = {}
    for scope, entry in selection.get(first, {}).items():
        other = selection.get(second, {}).get(scope)
        if other:
            chosen[scope] = dict(first=entry["f1"], second=other["f1"], **_difference(
                entry["f1"], other["f1"], entry.get("samples"), other.get("samples")))
    return dict(first=first, second=second, kinds=rows, selection=chosen)


# ---------------------------------------------------------------------------- outputs
def _f(value, digits=3):
    return "-" if value is None else f"{value:.{digits}f}"


def _diff(item):
    if not item:
        return "-"
    text = f"{item['difference']:+.3f}"
    return text + (f" ({item['ci95'][0]:+.3f} to {item['ci95'][1]:+.3f})" if "ci95" in item else "")


def _with_ci(row):
    return f"{row['f1']:.3f}" + (f" ({row['ci95'][0]:.3f}-{row['ci95'][1]:.3f})" if "ci95" in row else "")


def figures(report, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    table, heads = report["table"], list(report["selection"])
    if not heads:
        return
    main = [kind for kind in report["kinds"] if not kind.startswith("without:")]
    columns = min(2, len(heads))
    rows = -(-len(heads) // columns)
    size = f"n{PRIMARY_N}" if any(f"n{PRIMARY_N}" in table[h].get(REFERENCE_KIND, {}) for h in heads) else None
    free_rows = {name: by_kind[FREE]["n0"] for name, by_kind in table.items() if FREE in by_kind}

    def grid(width=7.5, height=3.6):
        figure, axes = plt.subplots(rows, columns, figsize=(width * columns, height * rows), squeeze=False)
        for axis in axes.ravel()[len(heads):]:
            axis.axis("off")
        return figure, axes.ravel()

    sizes_label = size or "largest n"
    figure, axes = grid()
    for axis, head in zip(axes, heads):
        shown = [(kind, table[head][kind].get(size or max(table[head][kind], key=lambda s: int(s[1:]))))
                 for kind in main if kind in table[head]]
        shown = [(kind, row) for kind, row in shown if row]
        values = [row["f1"] for _, row in shown]
        errors = np.array([[row["f1"] - row["ci95"][0], row["ci95"][1] - row["f1"]] if "ci95" in row else [0, 0]
                           for _, row in shown]).T
        axis.bar(range(len(shown)), values, yerr=errors, capsize=2,
                 color=["C1" if kind == REFERENCE_KIND else "C0" for kind, _ in shown])
        for index, (name, row) in enumerate(sorted(free_rows.items())):
            axis.axhline(row["f1"], linestyle="--", color=f"C{index + 2}", linewidth=1, label=name)
        axis.set_xticks(range(len(shown)))
        axis.set_xticklabels([kind for kind, _ in shown], rotation=40, ha="right", fontsize=7)
        axis.set_title(f"{head}: F1 by support kind ({sizes_label}, threshold cross-validated)", fontsize=9)
        axis.set_ylim(0, max(values + [0.1]) * 1.25)
        axis.legend(fontsize=6, loc="upper right")
    figure.tight_layout()
    figure.savefig(output / "kinds.png", dpi=110)
    plt.close(figure)

    figure, axes = grid()
    lines = [kind for kind in main if not kind.startswith("reader:")]
    for axis, head in zip(axes, heads):
        for index, kind in enumerate(lines + ["reader (mean of clinicians)"]):
            if kind.startswith("reader ("):
                singles = [table[head][k] for k in main if k.startswith("reader:") and k in table[head]]
                sizes = sorted(set.intersection(*[set(s) for s in singles]), key=lambda s: int(s[1:])) if singles else []
                values = [np.mean([s[n]["f1"] for s in singles]) for n in sizes]
            else:
                sizes = sorted(table[head].get(kind, {}), key=lambda s: int(s[1:]))
                values = [table[head][kind][n]["f1"] for n in sizes]
            if sizes:
                axis.plot([int(n[1:]) for n in sizes], values, marker="o", label=kind,
                          linewidth=2.2 if kind == REFERENCE_KIND else 1.2, color=f"C{index % 10}",
                          linestyle="-" if index < 10 else "--")
        axis.set_xscale("log", base=2)
        axis.set_xlabel("support size n")
        axis.set_ylabel("F1 (cross-validated threshold)")
        axis.set_title(head, fontsize=9)
        axis.legend(fontsize=6, ncol=2)
    figure.tight_layout()
    figure.savefig(output / "n_curves.png", dpi=110)
    plt.close(figure)

    figure, axes = grid(height=3.4)
    order = ("own", "others", "without", "union", "majority", "mixed")
    for axis, head in zip(axes, heads):
        entry = report["adaptation"].get(head, {}).get(size or "", None) or next(
            iter(report["adaptation"].get(head, {}).values()), None)
        if not entry:
            axis.axis("off")
            continue
        shown = [label for label in order if label in entry["mean"]]
        values = [entry["mean"][label]["f1"] for label in shown]
        errors = np.array([[entry["mean"][l]["f1"] - entry["mean"][l]["ci95"][0],
                            entry["mean"][l]["ci95"][1] - entry["mean"][l]["f1"]] if "ci95" in entry["mean"][l]
                           else [0, 0] for l in shown]).T
        axis.bar(range(len(shown)), values, yerr=errors, capsize=3, color="C0")
        axis.set_xticks(range(len(shown)))
        axis.set_xticklabels(shown, fontsize=8)
        axis.set_title(f"{head}: scored against each clinician X (mean over X)", fontsize=9)
        axis.set_ylim(0, max(values + [0.1]) * 1.25)
    figure.tight_layout()
    figure.savefig(output / "adaptation.png", dpi=110)
    plt.close(figure)

    figure, axes = grid(height=3.8)
    for axis, head in zip(axes, heads):
        for kind in main:
            row = table[head].get(kind, {}).get(size) if size else None
            if row:
                axis.scatter(100 * row["area"], row["f1"], color="C1" if kind == REFERENCE_KIND else "C0", s=18)
                axis.annotate(kind, (100 * row["area"], row["f1"]), fontsize=6, xytext=(2, 2),
                              textcoords="offset points")
        axis.set_xlabel("scored image area at the chosen threshold (%)")
        axis.set_ylabel("F1")
        axis.set_title(f"{head}: F1 against scored area ({sizes_label})", fontsize=9)
    figure.tight_layout()
    figure.savefig(output / "area_f1.png", dpi=110)
    plt.close(figure)


def write_index(report, output, provenance):
    table, readers = report["table"], report["readers"]
    heads = list(report["selection"])
    size = f"n{PRIMARY_N}"
    lines = ["# ICU support-kind study", "",
             f"Queries: all {report['pairs']} pairs ({report['patients']} patients); supports from other patients "
             f"({report['groups']} patient groups), n {', '.join(map(str, report['n_values']))}, {report['draws']} "
             f"draws. Every map scored at |score| > t for t in {', '.join(report['thresholds'])}, components > "
             f"{report['cc_cutoff']} px; F1 = the review's one-to-many F1 (region counts pooled over the pairs, mean "
             "of the clinicians). Every F1 is at a threshold chosen by cross-validation (chosen on the other patient "
             "groups, applied to the held-out group); 95% CIs resample patients "
             f"({report['bootstrap']} samples) and repeat the choice. Pixel Dice: signed Dice against each "
             "clinician's ellipses at the same chosen thresholds (does not reward large regions).", "",
             "Heads: " + "; ".join(f"{label} = {row['head']} of {Path(row['run_root']).name} (epoch {row['epoch']})"
                                   for label, row in provenance.items()), "",
             "## Support kinds", "", "| kind | labels given to the supports | pool pairs | n not possible | note |",
             "|---|---|---|---|---|"]
    for kind in report["kinds"]:
        info = report["info"][kind]
        note = (f"{info['empty_labels']} pairs without a label (no-change supports)" if info["empty_labels"] else
                f"{100 * info['empty_support_share']:.0f}% of supports without a label"
                if info.get("empty_support_share") else "")
        lines.append(f"| {kind} | {describe(kind, len(readers))} | {info['pool']} | "
                     f"{', '.join(map(str, info['dropped_n'])) or '-'} | {note} |")
    lines += ["", f"## F1 by support kind at n = {PRIMARY_N} (difference vs `{REFERENCE_KIND}`, union supports)", "",
              "| kind | " + " | ".join(heads) + " |", "|---|" + "---|" * len(heads)]
    for kind in report["kinds"]:
        cells = []
        for head in heads:
            row = table[head].get(kind, {}).get(size)
            cells.append("-" if not row else f"{row['f1']:.3f}" + (
                f" ({row['vs_union']['difference']:+.3f})" if "vs_union" in row else ""))
        lines.append(f"| {kind} | " + " | ".join(cells) + " |")
    free_rows = {name: by_kind[FREE]["n0"] for name, by_kind in table.items() if FREE in by_kind}
    for name, row in sorted(free_rows.items()):
        lines.append(f"| {name} (no support) | " + " | ".join([_with_ci(row)] * len(heads)) + " |")
    lines += ["", "without:X rows are scored against X only. ![F1 by kind](kinds.png)", "",
              "![F1 by support size](n_curves.png)", ""]
    for head in heads:
        lines += [f"## {head}", "", "| kind | " + " | ".join(f"n = {n}" for n in report["n_values"])
                  + f" | n = {PRIMARY_N}: vs union (95% CI) | threshold chosen | scored area | pixel Dice | "
                    f"F1 at 0.75 |", "|---|" + "---|" * (len(report["n_values"]) + 5)]
        for kind in report["kinds"]:
            by_n = table[head].get(kind, {})
            if not by_n:
                continue
            row = by_n.get(size, {})
            chosen = ", ".join(f"{t} x{c}" for t, c in sorted(row.get("thresholds", {}).items(), key=lambda i: -i[1]))
            lines.append(f"| {kind} | " + " | ".join(_with_ci(by_n[f"n{n}"]) if f"n{n}" in by_n else "-"
                                                    for n in report["n_values"])
                         + f" | {_diff(row.get('vs_union'))} | {chosen or '-'} | "
                           f"{_f(100 * row['area'], 1) + '%' if row else '-'} | {_f(row.get('dice'))} | "
                           f"{_f(row.get('by_threshold', {}).get(LEGACY_THRESHOLD))} |")
        lines.append("")
    lines += ["## Whose labels: own clinician, others, union with and without that clinician", "",
              "Scored against each clinician X with the threshold chosen against X; mean over X. own = X's labels; "
              "others = another single clinician's labels (mean); without = union of the others (X's labels left "
              "out); union = all clinicians; majority = the consensus of a majority; mixed = each support "
              "labelled by one clinician. ![adaptation](adaptation.png)", ""]
    for head in heads:
        entry = report["adaptation"].get(head, {}).get(size)
        if not entry:
            continue
        shown = [label for label in ("own", "others", "without", "union", "majority", "mixed") if label in entry["mean"]]
        lines += [f"### {head} (n = {PRIMARY_N})", "", "| " + " | ".join(shown) + " |", "|" + "---|" * len(shown),
                  "| " + " | ".join(_with_ci(entry["mean"][label]) for label in shown) + " |", "",
                  "Differences: " + "; ".join(f"{label} {_diff(item)}" for label, item in entry["differences"].items()),
                  "", "| supports \\ scored against | " + " | ".join(readers) + " |", "|---|" + "---|" * len(readers)]
        for label, values in entry["matrix"].items():
            lines.append(f"| {label} | " + " | ".join(
                f"**{values[r]:.3f}**" if label == f"reader:{r}" else _f(values.get(r)) for r in readers) + " |")
        lines.append("")
    lines += ["## The setting chosen on ICU", "",
              "Per head, the (kind, n, threshold) with the best F1 on the other patient groups, applied to the "
              "held-out group: the F1 to expect from choosing the support kind on ICU (without:X kinds excluded).", "",
              "| head | scope | expected F1 (95% CI) | candidates | chosen in the folds | in-sample best | optimism | "
              f"vs {REFERENCE_KIND} n{PRIMARY_N} | vs support-free |", "|---|---|---|---|---|---|---|---|---|"]
    for head in heads:
        for scope, entry in report["selection"][head].items():
            chosen = ", ".join(f"{label} x{count}" for label, count in sorted(entry["chosen"].items(),
                                                                                key=lambda item: -item[1]))
            union = entry["vs"].get(f"{REFERENCE_KIND} n{PRIMARY_N}")
            others = "; ".join(f"{label} {_diff(item)}" for label, item in entry["vs"].items()
                               if label != f"{REFERENCE_KIND} n{PRIMARY_N}")
            lines.append(f"| {head} | {scope} | {_with_ci(entry)} | {entry['candidates']} | {chosen} | "
                         f"{entry['in_sample_best']} ({entry['in_sample_f1']:.3f}) | {entry['optimism']:+.3f} | "
                         f"{_diff(union)} | {others or '-'} |")
    if report["comparisons"]:
        lines += ["", "## Paired head comparisons", ""]
        for comparison in report["comparisons"]:
            first, second = comparison["first"], comparison["second"]
            lines += [f"### {first} - {second}", "", f"| kind | {first} | {second} | difference (95% CI) |",
                      "|---|---|---|---|"]
            for kind, by_n in comparison["kinds"].items():
                if size in by_n:
                    lines.append(f"| {kind} (n = {PRIMARY_N}) | {by_n[size]['first']:.3f} | "
                                 f"{by_n[size]['second']:.3f} | {_diff(by_n[size])} |")
            for scope, item in comparison["selection"].items():
                lines.append(f"| chosen setting ({scope}) | {item['first']:.3f} | {item['second']:.3f} | "
                             f"{_diff(item)} |")
            lines.append("")
    lines += ["![F1 against scored area](area_f1.png)", ""]
    (output / "index.md").write_text("\n".join(lines), encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--heads", nargs="+", required=True, help="label=<run folder or name>:<head>")
    parser.add_argument("--runs_root", default=".")
    parser.add_argument("--clinical_root", required=True)
    parser.add_argument("--arm_a_checkpoint")
    parser.add_argument("--output", required=True)
    parser.add_argument("--kinds", nargs="+", help="Default: every kind (see above)")
    parser.add_argument("--n_values", nargs="+", type=int, default=[1, 4, 16, 64])
    parser.add_argument("--draws", type=int, default=5)
    parser.add_argument("--groups", type=int, default=10)
    parser.add_argument("--thresholds", nargs="+", type=float, default=list(THRESHOLDS))
    parser.add_argument("--cc_cutoff", type=int, default=250)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--compare", nargs=2, action="append", default=[], metavar=("A", "B"),
                        help="Paired comparison of two heads (e.g. the same head of two runs)")
    parser.add_argument("--workers", type=int, default=16, help="Scoring processes (0: score in this process)")
    parser.add_argument("--work_dir", help="Keeps every finished kind's scores; a rerun resumes there")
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
    kinds = args.kinds or default_kinds(source.readers)
    names = {name for pair in args.compare for name in pair}
    if names - set(predictors):
        raise ValueError(f"--compare names not among the predictors: {sorted(names - set(predictors))}")
    heads_meta = {label: row["sha256"] for label, row in provenance.items()}
    heads_meta.update({name: row["sha256"] for name, row in extra.items()})
    scorer = Scorer(source, args.thresholds, args.cc_cutoff, args.workers, args.clinical_root)
    try:
        report = study(source, extractor, predictors, kinds, scorer, args.n_values, args.draws, args.groups,
                       args.thresholds, args.cc_cutoff, args.bootstrap, args.seed, args.query_chunk, args.work_dir,
                       heads_meta, config.get("target_threshold", 0.001), config.get("magnitude_scale", 0.25),
                       [tuple(pair) for pair in args.compare])
    finally:
        scorer.close()
    for entries in report["selection"].values():
        for entry in entries.values():
            entry.pop("samples", None)
    report.update(heads=provenance, **extra)
    figures(report, output)
    (output / "summary.json").write_text(json.dumps(report, indent=1, default=float) + "\n", encoding="utf-8")
    write_index(report, output, provenance)
    print(f"[support kinds] {output / 'index.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
