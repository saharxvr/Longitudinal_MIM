"""FSDiff on CheXTemporal gold (CheXpert images first): few-shot supports from other patients' expert boxes, scored
with the paper's localization measures (CHEXTEMPORAL_EVALUATION_REVIEW.md section 3; FEW_SHOT_DIFF_PLAN.md section 6).

Data. Rows of `prepare_chextemporal audit` (examples.jsonl and reversed_resolved_as_new.jsonl) whose two images are in
`chextemporal_images` images.jsonl. A query item is one pair and one finding; its scorable rows are the label rows with
current-image boxes and a direction: New / Worse +1, Improved / Resolved -1 (Stable rows are not scored: a signed
change map is zero on a stable finding). Reversed rows (prior-only Resolved, images swapped, now New) are their own
items, reported as a separate subset.

Geometry. Boxes are in the annotation canvas: the image resized so its shorter side is 512 px (`--frame short512`,
verified by chextemporal_images: every box inside, boxes reach both edges). Images enter the model upright, resized to
512 x 512 like the ICU pairs; supports' box masks take the same path; maps are resized back to the canvas, where every
measure is computed.

Missions.
    main        the finding, both directions: supports are other patients' items of the finding with their boxes
                signed (+ New / Worse, - Improved / Resolved; Stable boxes unmarked; opposite-sign overlap ignored).
                Every scorable row of the query is scored with the evidence of its own direction.
    direction   the finding and one direction: supports carry only that direction's boxes, from items that have it;
                the query's rows of that direction are scored.
    any         hint-free: supports are whole pairs of any finding (original order), labelled with every finding's
                boxes signed; every finding item is a query and each of its rows is scored against its own boxes.
    pair        hint-free and ICU-like: the same supports; queries are whole pairs, scored per direction against all
                of the pair's boxes of that direction (every finding), so other findings' changes are not false
                positives. 'any' and 'pair' share one support set per (fold, n, draw).
The finding missions give FSDiff a hint the supervised arm does not get (the query's finding, and for 'direction' its
progression); 'any' and 'pair' do not.
Supports come from the other patient folds (5 folds of the audit, original and reversed items of a patient in the same
fold), at most one item per support patient; n in --n_values, --draws support sets per (mission, fold, n), shared by
every predictor. Support-free predictors (FSDiff n = 0, the supervised arm A) give one map per query.
Controls at --control_n (main mission): wrong_finding (supports of other findings) and shuffled_masks (the real
supports' images with each other's box masks).

Measures (chextemporal_metrics, provisional, not a reproduction of the paper's numbers): evidence = max(+S, 0) for a
+ row and max(-S, 0) for a - row (S = p(+) - p(-)); reference = union of that row's current boxes. Pixel AUROC,
pointing accuracy (random baseline = box share of the image), area-matched IoU, CNR, energy in box; and the share of
the image where the evidence exceeds the head's fixed threshold (--fixed, synthetic validation; default 0.5).
Our ICU region F1 at the same threshold: evidence regions > 250 px (scaled to the canvas) against the connected
regions of the row's boxes, one-to-many with the ICU review's matching; region counts pooled over the rows per draw.
Aggregate: per row the mean over support draws, then the mean over rows (annotation-weighted); 95% CIs resample
patients; paired differences on the same rows.

    python -m evaluation.evaluate_chextemporal --audit AUDIT --images WORK/images/images.jsonl --runs_root RUNS \
        --heads r7_fsdiff=run_few_shot_6_9_12_run7_wide_empty:fsdiff ... --arm_a_checkpoint A --output OUT \
        [--panels 12 --panels_dir WORK/panels]
Writes index.md, summary.json and figures (aggregates only). Panels show CheXpert X-rays and go to --panels_dir,
outside the repository only.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import zlib
from collections import Counter, defaultdict
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

import numpy as np
import torch

from evaluation import evaluate_few_shot, few_shot_eval, few_shot_manifests
from evaluation.chextemporal_images import FRAMES, inside_repository, load_pixels, read_examples

SIZE = 512
MEASURES = ("pixel_auroc", "pointing_accuracy", "area_matched_iou", "cnr", "energy_in_box", "area_above_threshold")
HEADLINE = ("pixel_auroc", "pointing_accuracy", "area_matched_iou", "cnr", "energy_in_box")
DIRECTIONS = {1: "+", -1: "-"}
PAPER_CONTEXT = dict(pixel_auroc=0.540, pointing_accuracy=0.251, area_matched_iou=0.158, cnr=0.507)


# ---------------------------------------------------------------------------- geometry
def canvas_shape(width, height, frame="short512"):
    """(height, width) of the annotation canvas."""
    side = FRAMES[frame]
    if side is None:
        return int(height), int(width)
    short = min(width, height)
    return int(round(height * side / short)), int(round(width * side / short))


def box_mask(boxes, shape):
    mask = np.zeros(shape, bool)
    for box in boxes:
        x1, y1 = max(0, int(np.floor(box["x1"]))), max(0, int(np.floor(box["y1"])))
        x2, y2 = min(shape[1], int(np.ceil(box["x2"]))), min(shape[0], int(np.ceil(box["y2"])))
        if x2 > x1 and y2 > y1:
            mask[y1:y2, x1:x2] = True
    return mask


def to_model_image(upright, rotation_k, flip):
    """Upright [H, W] pixels -> the model frame, exactly as ICU arrays (stored transposed) are prepared."""
    from evaluation.evaluate_clinical import prepare_image

    return prepare_image(np.ascontiguousarray(upright.T), SIZE, rotation_k, flip)


def to_model_mask(mask, rotation_k, flip):
    from datasets.pair_dataset import _to_chw, orient_tensor

    return orient_tensor(_to_chw(np.ascontiguousarray(mask.T).astype(np.float32), SIZE) > 0.5, rotation_k, flip)


def to_canvas(signed, shape, rotation_k, flip):
    """Model-frame map -> upright canvas [H, W] (inverse of to_model_image)."""
    from evaluation.evaluate_clinical import restore_prediction

    return np.ascontiguousarray(restore_prediction(signed, (shape[1], shape[0]), rotation_k, flip).T)


# ---------------------------------------------------------------------------- items
def build_items(rows, located, frame="short512"):
    """{item_id: item} of pair-findings whose two images are available, with scorable rows and signed boxes."""
    items = {}
    for row in rows:
        prior, current = located.get((row["source"], row["prior_image"])), located.get((row["source"],
                                                                                         row["current_image"]))
        if prior is None or current is None:
            continue
        key = f"{row['pair_id']}|{row['finding']}"
        item = items.setdefault(key, dict(
            id=key, pair_id=row["pair_id"], finding=row["finding"], source=row["source"], patient=row["patient"],
            fold=int(row["patient_fold"]), subset=row["temporal_order"], prior=prior, current=current,
            canvas=canvas_shape(current["width"], current["height"], frame), rows=[], boxes={1: [], -1: []}))
        if row["sign"] in DIRECTIONS and row["current_bboxes"]:
            item["rows"].append(dict(id=row["label_id"], progression=row["progression"], sign=row["sign"],
                                     boxes=row["current_bboxes"], patient=row["patient"], finding=row["finding"],
                                     subset=row["temporal_order"], source=row["source"]))
            item["boxes"][row["sign"]] += row["current_bboxes"]
    return {key: item for key, item in items.items() if item["rows"]}


def item_label(item, mission):
    """Signed canvas label and ignore mask: mission 'main' both directions, '+' / '-' one direction."""
    shape = item["canvas"]
    positive = box_mask(item["boxes"][1], shape) if mission in ("main", "+") else np.zeros(shape, bool)
    negative = box_mask(item["boxes"][-1], shape) if mission in ("main", "-") else np.zeros(shape, bool)
    ignore = positive & negative
    return positive & ~ignore, negative & ~ignore, ignore


ALL_CHANGES = "all changes"
HINT_FREE = ("any", "pair")  # examples of every finding and both directions: no hint from the query's labels
PAIR_PROGRESSION = {1: "New/Worse", -1: "Improved/Resolved"}


def build_pair_items(items):
    """{id: item} of whole image pairs: every finding's boxes of the pair, signed (+ New / Worse, - Improved /
    Resolved); one row per direction whose reference is all of the pair's boxes of that direction. Supports of the
    hint-free missions and the queries of mission 'pair'."""
    groups = defaultdict(list)
    for item in items.values():
        groups[(item["pair_id"], item["subset"])].append(item)
    output = {}
    for (pair_id, subset), members in sorted(groups.items()):
        first = members[0]
        if any(member["prior"]["path"] != first["prior"]["path"] or member["current"]["path"] != first["current"]["path"]
               for member in members):
            raise ValueError(f"{pair_id} ({subset}): findings of one pair with different images")
        key = f"{pair_id}|{subset}|{ALL_CHANGES}"
        boxes = {sign: [box for member in members for box in member["boxes"][sign]] for sign in DIRECTIONS}
        rows = [dict(id=f"{key}|{DIRECTIONS[sign]}", progression=PAIR_PROGRESSION[sign], sign=sign, boxes=found,
                     patient=first["patient"], finding=ALL_CHANGES, subset=subset, source=first["source"])
                for sign, found in boxes.items() if found]
        output[key] = dict(first, id=key, finding=ALL_CHANGES, pair_level=True, boxes=boxes, rows=rows,
                           findings=sorted(member["finding"] for member in members))
    return output


class GoldSource:
    """Loader for keys q:<item> (query), s:<item>:<mission> (support) and x:<image item>:<mask item>:<mission>
    (shuffled-mask control): (prior, current, signed label +-0.5, ignore) in the model frame."""

    def __init__(self, items, rotation_k=3, flip=True):
        self.items, self.rotation_k, self.flip = items, rotation_k, flip
        self.images, self.masks = {}, {}
        self.by_pair = {self.pair_key(item): item for item in items.values()}

    @staticmethod
    def pair_key(item):
        return f"{item['prior']['path']}|{item['current']['path']}"

    def pair_of(self, key):
        """The image pair a loader key shows (several findings and label kinds share one pair's tokens)."""
        kind, _, rest = key.partition(":")
        image_id = rest if kind == "q" else (rest.rsplit(":", 1)[0] if kind == "s" else rest.rsplit(":", 2)[0])
        return self.pair_key(self.items[image_id])

    def pair_images(self, pair):
        item = self.by_pair[pair]
        empty = torch.zeros((1, SIZE, SIZE))
        return self.image(item["prior"]), self.image(item["current"]), empty, empty.bool()

    def image(self, reference):
        key = reference["path"]
        if key not in self.images:
            self.images[key] = to_model_image(load_pixels(Path(reference["path"]), reference["kind"]),
                                              self.rotation_k, self.flip).to(torch.float16)
        return self.images[key].float()

    def mask(self, item_id, mission):
        key = (item_id, mission)
        if key not in self.masks:
            positive, negative, ignore = item_label(self.items[item_id], mission)
            frame = [to_model_mask(mask, self.rotation_k, self.flip) for mask in (positive, negative, ignore)]
            self.masks[key] = (frame[0].float() * 0.5 - frame[1].float() * 0.5, frame[2])
        return self.masks[key]

    def __call__(self, key):
        kind, _, rest = key.partition(":")
        if kind == "q":
            image_id, mask_id, mission = rest, rest, "main"
        elif kind == "s":
            image_id, mission = rest.rsplit(":", 1)
            mask_id = image_id
        elif kind == "x":
            image_id, mask_id, mission = rest.rsplit(":", 2)
        else:
            raise ValueError(f"Unknown key {key}")
        item = self.items[image_id]
        signed, ignore = self.mask(mask_id, mission)
        return self.image(item["prior"]), self.image(item["current"]), signed, ignore


class PairTokens:
    """TokenExtractor front that caches backbone tokens per image pair instead of per loader key."""

    def __init__(self, extractor, source):
        self.extractor, self.source, self.device = extractor, source, extractor.device

    def pairs(self, keys, loader):
        return self.extractor.pairs([self.source.pair_of(key) for key in keys], self.source.pair_images)


# ---------------------------------------------------------------------------- episodes
def pools(items):
    """{(mission, finding): [item ids]}: main = items with any direction, '+' / '-' = items with that direction."""
    output = defaultdict(list)
    for key, item in sorted(items.items()):
        output[("main", item["finding"])].append(key)
        for sign, name in DIRECTIONS.items():
            if item["boxes"][sign]:
                output[(name, item["finding"])].append(key)
    return dict(output)


def draw_supports(candidates, items, n, rng):
    """n items of n different patients (one random item per drawn patient), or None if too few patients."""
    by_patient = defaultdict(list)
    for key in candidates:
        by_patient[items[key]["patient"]].append(key)
    if len(by_patient) < n:
        return None
    patients = sorted(by_patient)
    chosen = [patients[index] for index in rng.choice(len(patients), n, replace=False)]
    return [by_patient[patient][int(rng.integers(len(by_patient[patient])))] for patient in chosen]


def build_manifest(items, n_values=(1, 2, 4, 8), draws=10, control_n=4, seed=20261217, folds=5, pair_items=None):
    """Entries (mission, finding, control, n, draw, fold, queries, support keys); 'unavailable' lists the
    (mission, finding, n, fold) with too few support patients. With pair_items, the hint-free missions 'any' (queries:
    every finding item of the fold) and 'pair' (queries: the fold's pair items) share one support set per (fold, n,
    draw): original-order pair items of other folds labelled with all their changes."""
    entries, unavailable = [], []
    task_pools = pools(items)
    for (mission, finding), pool in sorted(task_pools.items()):
        for fold in range(folds):
            queries = [key for key in pool if items[key]["fold"] == fold]
            if not queries:
                continue
            candidates = [key for key in pool if items[key]["fold"] != fold]
            wrong = sorted({key for (other_mission, other), keys in task_pools.items()
                            if other_mission == "main" and other != finding for key in keys
                            if items[key]["fold"] != fold})
            for n in n_values:
                for draw in range(draws):
                    rng = np.random.default_rng([seed, zlib.crc32(f"{mission}|{finding}".encode()), n, draw, fold])
                    chosen = draw_supports(candidates, items, n, rng)
                    if chosen is None:
                        unavailable.append(dict(mission=mission, finding=finding, n=n, fold=fold))
                        break
                    base = dict(mission=mission, finding=finding, n=n, draw=draw, fold=fold, queries=queries)
                    label = "main" if mission == "main" else mission
                    entries.append(dict(base, control="none", support=[f"s:{key}:{label}" for key in chosen]))
                    if mission != "main" or n != control_n:
                        continue
                    wrong_chosen = draw_supports(wrong, items, n, rng)
                    if wrong_chosen is not None:
                        entries.append(dict(base, control="wrong_finding",
                                            support=[f"s:{key}:main" for key in wrong_chosen]))
                    if n > 1:
                        masks = chosen[1:] + chosen[:1]
                    else:
                        others = [key for key in candidates if items[key]["patient"] != items[chosen[0]]["patient"]]
                        masks = [others[int(rng.integers(len(others)))]] if others else None
                    if masks:
                        entries.append(dict(base, control="shuffled_masks",
                                            support=[f"x:{image}:{mask}:main" for image, mask in zip(chosen, masks)]))
    for fold in range(folds) if pair_items else ():
        candidates = sorted(key for key, item in pair_items.items()
                            if item["fold"] != fold and item["subset"] == "original")
        queries = {"any": sorted(key for key, item in items.items() if item["fold"] == fold),
                   "pair": sorted(key for key, item in pair_items.items() if item["fold"] == fold)}
        for n in n_values:
            for draw in range(draws):
                rng = np.random.default_rng([seed, zlib.crc32(ALL_CHANGES.encode()), n, draw, fold])
                chosen = draw_supports(candidates, pair_items, n, rng)
                if chosen is None:
                    unavailable.append(dict(mission="any / pair", finding=ALL_CHANGES, n=n, fold=fold))
                    break
                for mission in HINT_FREE:
                    if queries[mission]:
                        entries.append(dict(mission=mission, finding=ALL_CHANGES, n=n, draw=draw, fold=fold,
                                            queries=queries[mission], control="none",
                                            support=[f"s:{key}:main" for key in chosen]))
    manifest = dict(meta=dict(kind="chextemporal", n_values=list(n_values), draws=draws, control_n=control_n,
                              seed=seed), entries=entries, unavailable=unavailable)
    manifest["meta"]["sha256"] = few_shot_manifests.manifest_hash(manifest)
    return manifest


# ---------------------------------------------------------------------------- scoring
CC_CUTOFF = 250  # the ICU review's minimum region size (px at 512 x 512, scaled to the canvas)


def region_counts(evidence, reference, threshold, cc_cutoff=CC_CUTOFF):
    """Our ICU F1 terms for one row: (predicted, reference, matched predicted, matched reference) regions of the
    evidence above the threshold against the boxes' connected regions (one-to-many, the review's 'near' rule), and
    pixel counts (overlap, predicted, reference)."""
    from evaluation.icu_breakdown import reference_components
    from evaluation.icu_support_kinds import score_native

    empty = np.zeros_like(reference)
    terms, pixels, _ = score_native(np.asarray(evidence, np.float32), reference_components([(reference, empty)]),
                                    [(reference, empty)], (threshold,), cc_cutoff)
    return terms[0, 0].tolist(), pixels[0, 0].tolist()


def score_rows(signed_canvas, rows, threshold):
    """Measures of every row against one canvas map; evidence of the row's own direction."""
    from evaluation.chextemporal_metrics import grounding_metrics

    signed_canvas = np.asarray(signed_canvas, np.float32)
    output = []
    for row in rows:
        evidence = np.maximum(row["sign"] * signed_canvas, 0.0)
        reference = box_mask(row["boxes"], signed_canvas.shape)
        if not 0 < reference.sum() < reference.size:
            continue
        metrics = grounding_metrics(evidence, reference)
        region_terms, pixel_terms = region_counts(evidence, reference, threshold)
        output.append(dict(row=row["id"], **{name: metrics[name] for name in HEADLINE},
                           random_pointing=metrics["random_pointing_baseline"],
                           area_above_threshold=float((evidence > threshold).mean()),
                           region_terms=region_terms, pixel_terms=pixel_terms))
    return output


class RowScorer:
    """Scores in this process (workers 0) or in a spawned pool with bounded pending maps."""

    def __init__(self, workers=0):
        self.pool, self.pending, self.items = None, set(), []
        if workers:
            self.pool = ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn"))
        self.limit = 8 * max(workers, 1)

    def submit(self, tag, signed_canvas, rows, threshold):
        if self.pool is None:
            self.items.append((tag, score_rows(signed_canvas, rows, threshold)))
            return
        future = self.pool.submit(score_rows, signed_canvas.astype(np.float16), rows, threshold)
        self.items.append((tag, future))
        self.pending.add(future)
        while len(self.pending) > self.limit:
            _, self.pending = wait(self.pending, return_when=FIRST_COMPLETED)

    def collect(self):
        items, self.items, self.pending = self.items, [], set()
        return [(tag, value.result() if self.pool is not None else value) for tag, value in items]

    def close(self):
        if self.pool is not None:
            self.pool.shutdown()


def run(manifest, items, source, extractor, predictors, thresholds, scorer, query_chunk=8, panel_rows=(),
        panel_n=4, missions=None):
    """records: one dict per (predictor, mission, control, n, draw, row) with the measures; missions limits the
    support-free predictors' scoring to those missions (the manifest is filtered by the caller)."""
    """records: one dict per (predictor, mission, control, n, draw, row) with the measures."""
    supported = {name: predictor for name, predictor in predictors.items() if predictor.uses_support}
    free = {name: predictor for name, predictor in predictors.items() if not predictor.uses_support}
    row_meta = {row["id"]: dict(row, item=key, fold=item["fold"]) for key, item in items.items()
                for row in item["rows"]}
    panels, wanted = {}, set(panel_rows)
    extractor = PairTokens(extractor, source)

    def scored(name, item, signed, mission, control, n, draw):
        if missions and mission not in missions:
            return
        canvas = to_canvas(signed, item["canvas"], source.rotation_k, source.flip)
        rows = [row for row in item["rows"]
                if mission in ("main",) + HINT_FREE or DIRECTIONS[row["sign"]] == mission]
        scorer.submit((name, mission, control, n, draw), canvas, rows, thresholds.get(name, 0.5))
        for row in rows:
            if (row["id"] in wanted and draw == 0 and control == "none" and mission == "main"
                    and n in (0, panel_n)):
                panels.setdefault(row["id"], {})[(name, n)] = canvas.astype(np.float16)

    for number, entry in enumerate(manifest["entries"], 1):
        bundle = few_shot_eval.SupportBundle(entry["support"], extractor, source)
        for start in range(0, len(entry["queries"]), query_chunk):
            chunk = entry["queries"][start:start + query_chunk]
            query = extractor.pairs([f"q:{key}" for key in chunk], source)
            for name, predictor in supported.items():
                prediction = few_shot_eval.predict(predictor, query, bundle.tokens, bundle.labels, bundle.targets)
                for index, key in enumerate(chunk):
                    scored(name, items[key], prediction[index], entry["mission"], entry["control"], entry["n"],
                           entry["draw"])
        if number % 50 == 0:
            print(f"[chextemporal] {number}/{len(manifest['entries'])} support sets", flush=True)
    keys = sorted(items)
    hint_free = any(item.get("pair_level") for item in items.values())
    for start in range(0, len(keys), query_chunk):
        chunk = keys[start:start + query_chunk]
        query = extractor.pairs([f"q:{key}" for key in chunk], source)
        for name, predictor in free.items():
            prediction = few_shot_eval.predict(predictor, query, None, None, None)
            for index, key in enumerate(chunk):
                if items[key].get("pair_level"):
                    scored(name, items[key], prediction[index], "pair", "none", 0, 0)
                    continue
                scored(name, items[key], prediction[index], "main", "none", 0, 0)
                if hint_free:  # the same map: a support-free predictor gets no hint in any mission
                    scored(name, items[key], prediction[index], "any", "none", 0, 0)
                for mission in DIRECTIONS.values():
                    if items[key]["boxes"][1 if mission == "+" else -1]:
                        scored(name, items[key], prediction[index], mission, "none", 0, 0)
    records = []
    for (name, mission, control, n, draw), rows in scorer.collect():
        for row in rows:
            meta = row_meta[row["row"]]
            records.append(dict(row, predictor=name, mission=mission, control=control, n=n, draw=draw,
                                patient=meta["patient"], finding=meta["finding"], progression=meta["progression"],
                                subset=meta["subset"]))
    return records, panels


# ---------------------------------------------------------------------------- statistics
def row_means(records, measure):
    """{row: (mean over draws, patient, finding, progression, subset)} of the records' defined values."""
    values = defaultdict(list)
    meta = {}
    for record in records:
        value = record.get(measure)
        if value is not None:
            values[record["row"]].append(value)
        meta[record["row"]] = (record["patient"], record["finding"], record["progression"], record["subset"])
    return {row: (float(np.mean(found)),) + meta[row] for row, found in values.items()}


def patient_bootstrap(rows, patients, count, seed):
    """[count] index arrays into rows (patients resampled, every row of a drawn patient kept)."""
    members = defaultdict(list)
    for index, row in enumerate(rows):
        members[patients[row]].append(index)
    groups = list(members.values())
    rng = np.random.default_rng(seed)
    return [np.concatenate([groups[pick] for pick in rng.integers(0, len(groups), len(groups))])
            for _ in range(count)]


def summarize(records, measure, bootstrap=1000, seed=0, other=None):
    """Mean over rows (95% patient CI); with `other` records also the paired difference on shared rows."""
    first = row_means(records, measure)
    if not first:
        return None
    rows = sorted(first)
    patients = {row: first[row][1] for row in rows}
    values = np.array([first[row][0] for row in rows])
    result = dict(mean=float(values.mean()), rows=len(rows), patients=len(set(patients.values())))
    resamples = patient_bootstrap(rows, patients, bootstrap, seed) if bootstrap else []
    if resamples:
        means = [values[indices].mean() for indices in resamples]
        result["ci95"] = [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]
    if other is not None:
        second = row_means(other, measure)
        shared = [row for row in rows if row in second]
        if shared:
            difference = np.array([first[row][0] - second[row][0] for row in shared])
            paired = dict(difference=float(difference.mean()), rows=len(shared))
            if bootstrap:
                means = [difference[indices].mean() for indices in
                         patient_bootstrap(shared, patients, bootstrap, seed)]
                paired["ci95"] = [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]
            result["vs"] = paired
    return result


def _region_f1(counts):
    """[..., 4] region counts -> one-to-many F1 (no regions on either side: 1)."""
    total = counts[..., 0] + counts[..., 1]
    return np.where(total > 0, (counts[..., 2] + counts[..., 3]) / np.maximum(total, 1), 1.0)


def _pixel_dice(counts):
    total = counts[..., 1] + counts[..., 2]
    return np.where(total > 0, 2 * counts[..., 0] / np.maximum(total, 1), 1.0)


def _stacked(records, rows):
    """Region [draws, rows, 4] and pixel [draws, rows, 3] counts of the given rows."""
    draws = sorted({record["draw"] for record in records})
    index, slot = {row: i for i, row in enumerate(rows)}, {draw: i for i, draw in enumerate(draws)}
    regions, pixels = np.zeros((len(draws), len(rows), 4)), np.zeros((len(draws), len(rows), 3))
    for record in records:
        if record.get("region_terms") is not None and record["row"] in index:
            regions[slot[record["draw"]], index[record["row"]]] = record["region_terms"]
            pixels[slot[record["draw"]], index[record["row"]]] = record["pixel_terms"]
    return regions, pixels


def pooled_f1(records, bootstrap=1000, seed=0, other=None):
    """Our ICU region F1 at the head's fixed threshold: region counts summed over the rows per support draw,
    one-to-many F1, mean over draws (mean = F1, 'dice' = pixel Dice the same way); 95% CI resampling patients. With
    `other` records also the paired F1 difference on the shared rows (same resamples)."""
    patients = {record["row"]: record["patient"] for record in records if record.get("region_terms") is not None}
    rows = sorted(patients)
    if not rows:
        return None
    regions, pixels = _stacked(records, rows)
    result = dict(mean=float(_region_f1(regions.sum(1)).mean()), dice=float(_pixel_dice(pixels.sum(1)).mean()),
                  rows=len(rows), patients=len(set(patients.values())))

    def resampled(row_list, stacked):
        weights = np.stack([np.bincount(indices, minlength=len(row_list)) for indices in
                            patient_bootstrap(row_list, patients, bootstrap, seed)]).astype(np.float64)
        return _region_f1(np.einsum("br,drk->bdk", weights, stacked)).mean(1)

    if bootstrap:
        result["ci95"] = [float(value) for value in np.quantile(resampled(rows, regions), [0.025, 0.975])]
    if other is not None:
        theirs = {record["row"] for record in other if record.get("region_terms") is not None}
        shared = [row for row in rows if row in theirs]
        if shared:
            mine, second = _stacked(records, shared)[0], _stacked(other, shared)[0]
            paired = dict(difference=float(_region_f1(mine.sum(1)).mean() - _region_f1(second.sum(1)).mean()),
                          rows=len(shared))
            if bootstrap:
                delta = resampled(shared, mine) - resampled(shared, second)
                paired["ci95"] = [float(value) for value in np.quantile(delta, [0.025, 0.975])]
            result["vs"] = paired
    return result


def draw_spread(records, measure):
    """SD over support draws of the row-mean (each draw's mean over rows)."""
    by_draw = defaultdict(list)
    for record in records:
        if record.get(measure) is not None:
            by_draw[record["draw"]].append(record[measure])
    means = [np.mean(values) for values in by_draw.values()]
    return float(np.std(means, ddof=1)) if len(means) > 1 else None


def select(records, **conditions):
    return [record for record in records if all(record[key] == value for key, value in conditions.items())]


def report(records, predictors, n_values, control_n, primary, primary_n, bootstrap, seed, compare=()):
    supported = [name for name, predictor in predictors.items() if predictor.uses_support]
    free = [name for name, predictor in predictors.items() if not predictor.uses_support]
    output = dict(tables={}, paired={}, controls={}, breakdown={}, breakdown_any={}, compare={}, undefined={})
    original = dict(subset="original", control="none")
    for first, second in compare:  # heads of two runs on the same rows and support draws (a support-free one at n0)
        sizes = [0] if first in free and second in free else list(n_values)
        for mission in ("main", "+", "-") + HINT_FREE:
            for n in sizes:
                mine = select(records, predictor=first, mission=mission, n=0 if first in free else n, **original)
                theirs = select(records, predictor=second, mission=mission, n=0 if second in free else n, **original)
                if mine and theirs:
                    output["compare"][f"{first} - {second}|{mission}|n{n}"] = {
                        **{measure: (summarize(mine, measure, bootstrap, seed, theirs) or {}).get("vs")
                           for measure in HEADLINE},
                        "region_f1": (pooled_f1(mine, bootstrap, seed, theirs) or {}).get("vs")}
    for subset in ("original", "reversed"):
        for mission in ("main", "+", "-") + HINT_FREE:
            table = {}
            for name in supported:
                for n in n_values:
                    chosen = select(records, predictor=name, mission=mission, control="none", n=n, subset=subset)
                    if chosen:
                        table[f"{name}|n{n}"] = {measure: summarize(chosen, measure, bootstrap, seed)
                                                 for measure in MEASURES}
                        table[f"{name}|n{n}"]["draw_sd_auroc"] = draw_spread(chosen, "pixel_auroc")
                        table[f"{name}|n{n}"]["region_f1"] = pooled_f1(chosen, bootstrap, seed)
            for name in free:
                chosen = select(records, predictor=name, mission=mission, control="none", n=0, subset=subset)
                if chosen:
                    table[f"{name}|n0"] = {measure: summarize(chosen, measure, bootstrap, seed) for measure in MEASURES}
                    table[f"{name}|n0"]["region_f1"] = pooled_f1(chosen, bootstrap, seed)
            baseline = select(records, mission=mission, control="none", subset=subset)
            if baseline:
                table["random_pointing"] = summarize(baseline, "random_pointing", 0, seed)
            output["tables"][f"{subset}|{mission}"] = table
    original = dict(subset="original", control="none")
    for name in supported:
        for n in n_values:
            mine = select(records, predictor=name, mission="main", n=n, **original)
            for other in free:
                theirs = select(records, predictor=other, mission="main", n=0, **original)
                if mine and theirs:
                    output["paired"][f"{name}|n{n} - {other}"] = {
                        measure: (summarize(mine, measure, bootstrap, seed, theirs) or {}).get("vs")
                        for measure in HEADLINE}
                    output["paired"][f"{name}|n{n} - {other}"]["region_f1"] = (
                        pooled_f1(mine, bootstrap, seed, theirs) or {}).get("vs")
            directional = select(records, predictor=name, n=n, **original)
            directional = [record for record in directional if record["mission"] in DIRECTIONS.values()]
            if mine and directional:
                output["paired"][f"{name}|n{n}: direction - main"] = {
                    measure: (summarize(directional, measure, bootstrap, seed, mine) or {}).get("vs")
                    for measure in HEADLINE}
                output["paired"][f"{name}|n{n}: direction - main"]["region_f1"] = (
                    pooled_f1(directional, bootstrap, seed, mine) or {}).get("vs")
            for mission in HINT_FREE:
                hinted = select(records, predictor=name, mission=mission, n=n, **original)
                if not hinted:
                    continue
                for other in free:
                    theirs = select(records, predictor=other, mission=mission, n=0, **original)
                    if theirs:
                        output["paired"][f"{name}|n{n} - {other} [{mission}]"] = {
                            **{measure: (summarize(hinted, measure, bootstrap, seed, theirs) or {}).get("vs")
                               for measure in HEADLINE},
                            "region_f1": (pooled_f1(hinted, bootstrap, seed, theirs) or {}).get("vs")}
                if mission == "any" and mine:  # what the finding hint is worth: same rows, same-finding examples
                    output["paired"][f"{name}|n{n}: main - any"] = {
                        **{measure: (summarize(mine, measure, bootstrap, seed, hinted) or {}).get("vs")
                           for measure in HEADLINE},
                        "region_f1": (pooled_f1(mine, bootstrap, seed, hinted) or {}).get("vs")}
        real = select(records, predictor=name, mission="main", n=control_n, **original)
        for control in ("wrong_finding", "shuffled_masks"):
            chosen = select(records, predictor=name, mission="main", control=control, n=control_n, subset="original")
            if chosen and real:
                output["controls"][f"{name}|{control}"] = {
                    measure: summarize(chosen, measure, bootstrap, seed, real) for measure in HEADLINE}
                output["controls"][f"{name}|{control}"]["region_f1"] = pooled_f1(chosen, bootstrap, seed, real)
    shown = [f"{name}|n{primary_n}" for name in supported] + [f"{name}|n0" for name in free]
    for label in shown:
        name, n = label.split("|n")
        chosen = select(records, predictor=name, mission="main", n=int(n), **original)
        if chosen:
            output["breakdown"][label] = group_breakdown(chosen, 0, seed)
    for label in [f"{name}|n{n}" for name in supported for n in n_values] + [f"{name}|n0" for name in free]:
        name, n = label.split("|n")
        chosen = select(records, predictor=name, mission="any", n=int(n), **original)
        if chosen:  # hint-free: examples of every finding, the per-finding view with patient CIs
            output["breakdown_any"][label] = group_breakdown(chosen, bootstrap, seed)
    for measure in ("cnr", "energy_in_box"):
        output["undefined"][measure] = sum(record.get(measure) is None for record in records)
    return output


def group_breakdown(chosen, bootstrap, seed):
    """Measures by finding and by progression of one predictor's records, and the finding macro-average."""
    by = {}
    for field in ("finding", "progression"):
        groups = defaultdict(list)
        for record in chosen:
            groups[record[field]].append(record)
        by[field] = {group: {**{measure: summarize(values, measure, bootstrap, seed) for measure in
                                ("pixel_auroc", "pointing_accuracy", "area_matched_iou")},
                             "region_f1": pooled_f1(values, bootstrap, seed)}
                     for group, values in sorted(groups.items())}
        by[field + "_random_pointing"] = {group: summarize(values, "random_pointing", 0, seed)
                                          for group, values in sorted(groups.items())}
    macro = {measure: float(np.mean([row[measure]["mean"] for row in by["finding"].values() if row[measure]]))
             for measure in ("pixel_auroc", "pointing_accuracy", "area_matched_iou")}
    return dict(by, finding_macro=macro)


# ---------------------------------------------------------------------------- outputs
def _cell(item, digits=3):
    if not item:
        return "-"
    text = f"{item['mean']:.{digits}f}"
    return text + (f" ({item['ci95'][0]:.{digits}f}-{item['ci95'][1]:.{digits}f})" if "ci95" in item else "")


def _shown(label):
    """Table-safe label: 'copy|n4' -> 'copy, n=4' (a pipe would split the Markdown cell)."""
    return label.replace("|n", ", n=").replace("|", ", ")


def _diff(item):
    if not item:
        return "-"
    text = f"{item['difference']:+.3f}"
    return text + (f" ({item['ci95'][0]:+.3f} to {item['ci95'][1]:+.3f})" if "ci95" in item else "")


def figures(summary, output, primary):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    table = summary["results"]["tables"].get("original|main", {})
    figure, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for axis, measure in zip(axes, ("pixel_auroc", "pointing_accuracy")):
        heads = sorted({label.split("|")[0] for label in table if "|n" in label and not label.endswith("|n0")})
        for head in heads:
            sizes = sorted(int(label.split("|n")[1]) for label in table if label.startswith(head + "|n"))
            values = [table[f"{head}|n{n}"][measure]["mean"] for n in sizes]
            axis.plot(sizes, values, marker="o", label=head, linewidth=2.2 if head == primary else 1.2)
        for label, row in table.items():
            if label.endswith("|n0") and row.get(measure):
                axis.axhline(row[measure]["mean"], linestyle="--", linewidth=0.9, color="gray")
                axis.annotate(label, (1, row[measure]["mean"]), fontsize=7)
        if measure == "pointing_accuracy" and table.get("random_pointing"):
            axis.axhline(table["random_pointing"]["mean"], linestyle=":", color="black", linewidth=0.9)
            axis.annotate("random point", (1, table["random_pointing"]["mean"]), fontsize=7)
        if measure == "pixel_auroc":
            axis.axhline(0.5, linestyle=":", color="black", linewidth=0.9)
        axis.set_xscale("log", base=2)
        axis.set_xlabel("support size n")
        axis.set_title(f"{measure} (original order, finding with both directions)", fontsize=9)
        axis.legend(fontsize=7)
    figure.tight_layout()
    figure.savefig(output / "by_n.png", dpi=110)
    plt.close(figure)


def write_panels(panels, items, rows_by_id, source, folder, thresholds=None):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    from evaluation.chextemporal_metrics import grounding_metrics
    from evaluation.sweep_clinical_postprocessing import masks_for

    thresholds = thresholds or {}
    folder.mkdir(parents=True, exist_ok=True)
    written = []
    for number, (row_id, maps) in enumerate(sorted(panels.items()), 1):
        row = rows_by_id[row_id]
        item = items[row["item"]]
        shape = item["canvas"]
        reference = box_mask(row["boxes"], shape)
        images = []
        for image_reference in (item["prior"], item["current"]):
            pixels = load_pixels(Path(image_reference["path"]), image_reference["kind"])
            images.append(torch.nn.functional.interpolate(torch.from_numpy(pixels.astype(np.float32))[None, None],
                                                          size=shape, mode="bilinear")[0, 0].numpy())
        columns = 2 + len(maps)
        figure, axes = plt.subplots(1, columns, figsize=(3.2 * columns, 3.8))
        for axis, image, title in zip(axes, images, ("prior", "current + expert boxes")):
            axis.imshow(image, cmap="gray")
            axis.set_title(title, fontsize=8)
        for box in row["boxes"]:
            axes[1].add_patch(Rectangle((box["x1"], box["y1"]), box["x2"] - box["x1"], box["y2"] - box["y1"],
                                        fill=False, edgecolor="lime", linewidth=1.2))
        scores = []
        for axis, ((name, n), canvas) in zip(axes[2:], sorted(maps.items())):
            canvas = np.asarray(canvas, np.float32)
            threshold = thresholds.get(name, 0.5)
            evidence = np.maximum(row["sign"] * canvas, 0.0)
            region_terms, pixel_terms = region_counts(evidence, reference, threshold)
            auroc = grounding_metrics(evidence, reference)["pixel_auroc"]
            scored = masks_for(evidence, f"components_{CC_CUTOFF}", threshold)[0]
            axis.imshow(images[1], cmap="gray")
            axis.imshow(np.ma.masked_where(np.abs(canvas) < 0.1, canvas), cmap="bwr", vmin=-1, vmax=1, alpha=0.55)
            if scored.any():
                axis.contour(scored, levels=[0.5], colors="yellow", linewidths=0.9)
            for box in row["boxes"]:
                axis.add_patch(Rectangle((box["x1"], box["y1"]), box["x2"] - box["x1"], box["y2"] - box["y1"],
                                         fill=False, edgecolor="lime", linewidth=1.0))
            f1 = float(_region_f1(np.asarray(region_terms, np.float64)))
            scores.append(dict(name=name, n=n, threshold=threshold, f1=f1, auroc=float(auroc),
                               dice=float(_pixel_dice(np.asarray(pixel_terms, np.float64)))))
            axis.set_title(f"{name} n={n}" if n else name, fontsize=8)
            axis.set_xlabel(f"F1 {f1:.2f}, AUROC {auroc:.2f} (threshold {threshold:g})", fontsize=7)
            axis.set_xticks([])
            axis.set_yticks([])
        for axis in axes[:2]:
            axis.axis("off")
        figure.suptitle(f"{row['finding']} | {row['progression']} ({'+' if row['sign'] > 0 else '-'}) | "
                        f"{row['subset']} | red = appeared / worse, blue = improved; yellow = scored regions of the "
                        "row's direction; lime = expert boxes", fontsize=9)
        figure.tight_layout()
        file_name = f"{number:02d}_{row['finding'].replace(' ', '-')}_{row['progression']}.png"
        figure.savefig(folder / file_name, dpi=90)
        plt.close(figure)
        written.append(dict(file=file_name, finding=row["finding"], progression=row["progression"], sign=row["sign"],
                            subset=row["subset"], maps=scores))
    (folder / "panels.json").write_text(json.dumps(written, indent=1) + "\n", encoding="utf-8")


def write_index(summary, output, provenance):
    results, meta = summary["results"], summary["meta"]
    lines = ["# FSDiff on CheXTemporal gold (CheXpert images)", "",
             f"Setting: {meta['rows']} scorable label rows ({meta['rows_original']} original order, "
             f"{meta['rows_reversed']} reversed Resolved-as-New) in {meta['items']} pair-findings, {meta['patients']} "
             f"patients, sources {meta['sources']}. Boxes on the {meta['frame']} canvas (verified by "
             "chextemporal_images). Supports: other patient folds (5 folds), one item per support patient, "
             f"{meta['draws']} support sets per (mission, fold, n), shared by every predictor. Measures per row on the "
             "evidence of the row's direction (max(+S, 0) for New / Worse, max(-S, 0) for Improved / Resolved) "
             "against the union of the row's current boxes; per row the mean over support draws, then the mean over "
             f"rows; 95% CIs resample patients ({meta['bootstrap']}). area = share of the image whose evidence exceeds "
             "the head's fixed threshold (" + ", ".join(f"{name} {value:g}" for name, value in
                                                        meta["thresholds"].items()) + "). Region F1 = our ICU F1 at "
             "that threshold: evidence regions > 250 px (at 512 x 512, scaled to the canvas) against the connected "
             "regions of the row's boxes, one-to-many with the ICU review's matching, region counts pooled over the "
             "rows per support draw, then the mean over draws (pixel Dice the same way); regions on other findings' "
             "changes count as false positives.", "",
             f"Hint-free missions: 'any' and 'pair' take their examples from other folds' whole pairs of every finding "
             f"({meta.get('pairs', '-')} original-order pairs, {meta.get('pair_rows', '-')} pair-direction rows), "
             "labelled with all their changed boxes, so FSDiff is told neither the query's finding nor its direction; "
             "the finding missions are given the finding (and the direction missions the progression) through their "
             "examples. Support-free predictors get the same map in every mission.", "",
             "The measures follow the paper's grounding family but are provisional implementations "
             "(chextemporal_metrics) on progression-specific boxes and CheXpert images only: not a reproduction of "
             "the paper's numbers. For context only, fine-tuned Prog-JEPA (paper protocol, all sources, text "
             "prompts): " + ", ".join(f"{name} {value:.3f}" for name, value in PAPER_CONTEXT.items()) + ".", "",
             "Heads: " + "; ".join(f"{label} = {Path(row.get('run_root', '')).name}:{row.get('head', '')} "
                                   f"(epoch {row.get('epoch')})" for label, row in provenance.items()), ""]
    titles = {"main": "the finding, both directions", "+": "the finding, New / Worse only",
              "-": "the finding, Improved / Resolved only",
              "any": "any finding (hint-free): examples of every finding and both directions, each row scored "
                     "against its own boxes",
              "pair": "all changes (hint-free, ICU-like): examples of every finding and both directions, each pair "
                      "and direction scored against all of the pair's changed boxes"}
    for key, table in results["tables"].items():
        subset, mission = key.split("|")
        if not table:
            continue
        lines += [f"## {subset.capitalize()} order, mission: {titles[mission]}", "",
                  "| predictor | pixel AUROC | pointing | area-matched IoU | CNR | energy in box | area | region F1 | "
                  "pixel Dice | rows | draw SD (AUROC) |", "|---|---|---|---|---|---|---|---|---|---|---|"]
        for label, row in table.items():
            if label == "random_pointing":
                continue
            rows = (row.get("pixel_auroc") or {}).get("rows", "-")
            sd = row.get("draw_sd_auroc")
            f1 = row.get("region_f1")
            lines.append(f"| {_shown(label)} | " + " | ".join(_cell(row.get(measure)) for measure in HEADLINE) +
                         f" | {_cell(row.get('area_above_threshold'))} | {_cell(f1)} | "
                         f"{'-' if not f1 else format(f1['dice'], '.3f')} | {rows} | "
                         f"{'-' if sd is None else f'{sd:.3f}'} |")
        if table.get("random_pointing"):
            lines.append(f"| random point (box share) | 0.5 | {table['random_pointing']['mean']:.3f} | | | | | | | | |")
        lines.append("")
    if results["paired"]:
        lines += ["## Paired differences (original order, same rows, 95% CI)", "",
                  "| comparison | " + " | ".join(HEADLINE) + " | region F1 |", "|---|" + "---|" * (len(HEADLINE) + 1)]
        for label, row in results["paired"].items():
            lines.append(f"| {_shown(label)} | " + " | ".join(_diff(row.get(measure)) for measure in HEADLINE) +
                         f" | {_diff(row.get('region_f1'))} |")
        lines.append("")
    if results.get("compare"):
        lines += ["## Head comparisons (paired: same rows and support draws, 95% CI)", "",
                  "| comparison | mission | n | " + " | ".join(HEADLINE) + " | region F1 |",
                  "|---|---|---|" + "---|" * (len(HEADLINE) + 1)]
        for label, row in results["compare"].items():
            pair, mission, size = label.split("|")
            lines.append(f"| {pair} | {mission} | {size[1:]} | " + " | ".join(
                _diff(row.get(measure)) for measure in HEADLINE) + f" | {_diff(row.get('region_f1'))} |")
        lines.append("")
    if results["controls"]:
        lines += [f"## Controls at n = {meta['control_n']} (control - real supports, same rows)", "",
                  "| head and control | " + " | ".join(HEADLINE) + " | region F1 |",
                  "|---|" + "---|" * (len(HEADLINE) + 1)]
        for label, row in results["controls"].items():
            lines.append(f"| {label} | " + " | ".join(
                f"{_cell(row[measure])}; {_diff(row[measure].get('vs'))}" if row.get(measure) else "-"
                for measure in HEADLINE + ("region_f1",)) + " |")
        lines.append("")
    for key, title in (("breakdown", "original order, both directions"),
                       ("breakdown_any", "original order, hint-free: examples of every finding and both directions")):
        for label, by in results.get(key, {}).items():
            lines += [f"## {_shown(label)}: by finding and by progression ({title})", "",
                      "| group | pixel AUROC | pointing (random) | area-matched IoU | region F1 | rows |",
                      "|---|---|---|---|---|---|"]
            for field in ("finding", "progression"):
                for group, row in by[field].items():
                    random = by[field + "_random_pointing"].get(group) or {}
                    lines.append(f"| {group} | {_cell(row['pixel_auroc'])} | {_cell(row['pointing_accuracy'])} "
                                 f"({random.get('mean', float('nan')):.3f}) | {_cell(row['area_matched_iou'])} | "
                                 f"{_cell(row.get('region_f1'))} | {(row['pixel_auroc'] or {}).get('rows', '-')} |")
            macro = by["finding_macro"]
            lines += [f"| finding macro | {macro['pixel_auroc']:.3f} | {macro['pointing_accuracy']:.3f} | "
                      f"{macro['area_matched_iou']:.3f} | | |", ""]
    unavailable = Counter((item["mission"], item["finding"], item["n"]) for item in meta["unavailable"])
    if unavailable:
        lines += ["## Support sizes not available", "", "(mission, finding, n): number of query folds without enough "
                  "support patients: " + "; ".join(f"{key} x{count}" for key, count in sorted(unavailable.items())), ""]
    lines += [f"Undefined CNR / energy-in-box (zero variance or constant map): {results['undefined']}", "",
              "![By support size](by_n.png)", ""]
    (output / "index.md").write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------------- main
def load_located(path, sources):
    located = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            image = json.loads(line)
            if image["source"] in sources:
                located[(image["source"], image["reference"])] = image
    return located


def panel_selection(items, count, seed):
    """Rows spread over findings and progressions (deterministic)."""
    rows = [row for item in items.values() if item["subset"] == "original" for row in item["rows"]]
    groups = defaultdict(list)
    for row in sorted(rows, key=lambda row: row["id"]):
        groups[(row["finding"], row["progression"])].append(row["id"])
    rng = np.random.default_rng(seed)
    order = sorted(groups)
    rng.shuffle(order)
    chosen = []
    while len(chosen) < count and any(groups.values()):
        for key in order:
            if groups[key] and len(chosen) < count:
                chosen.append(groups[key].pop(int(rng.integers(len(groups[key])))))
    return chosen


def best_panel_rows(records, primary, n, count):
    """Rows where `primary` with n supports scores best (both-directions mission, example set 0, original order):
    the best row of every (finding, progression) first, by our F1 then pixel Dice, groups with the best rows first."""
    groups = defaultdict(list)
    for record in records:
        if (record["predictor"] == primary and record["mission"] == "main" and record["control"] == "none"
                and record["n"] == n and record["draw"] == 0 and record["subset"] == "original"
                and record.get("region_terms") is not None):
            f1 = float(_region_f1(np.asarray(record["region_terms"], np.float64)))
            dice = float(_pixel_dice(np.asarray(record["pixel_terms"], np.float64)))
            groups[(record["finding"], record["progression"])].append((-f1, -dice, record["row"]))
    for ranked in groups.values():
        ranked.sort()
    order = sorted(groups, key=lambda key: (groups[key][0], key))
    chosen = []
    while len(chosen) < count and any(groups.values()):
        for key in order:
            if groups[key] and len(chosen) < count:
                chosen.append(groups[key].pop(0)[2])
    return chosen


def panel_pass(manifest, items, rows, n):
    """The manifest and items that redraw only the chosen rows' maps: their pairs' both-directions example set 0
    with n supports (the support sets of the full run) and the support-free maps of those pairs."""
    keep = {key for key, item in items.items() if any(row["id"] in rows for row in item["rows"])}
    entries = [dict(entry, queries=[key for key in entry["queries"] if key in keep]) for entry in manifest["entries"]
               if entry["mission"] == "main" and entry["control"] == "none" and entry["n"] == n
               and entry["draw"] == 0 and keep & set(entry["queries"])]
    return dict(manifest, entries=entries), {key: items[key] for key in sorted(keep)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--audit", required=True)
    parser.add_argument("--images", required=True, help="images.jsonl of chextemporal_images")
    parser.add_argument("--heads", nargs="+", required=True, help="label=<run folder or name>:<head>")
    parser.add_argument("--runs_root", default=".")
    parser.add_argument("--arm_a_checkpoint")
    parser.add_argument("--output", required=True)
    parser.add_argument("--sources", nargs="+", default=["chexpert"])
    parser.add_argument("--frame", default="short512", choices=[name for name in FRAMES if name != "native"])
    parser.add_argument("--n_values", nargs="+", type=int, default=[1, 2, 4, 8])
    parser.add_argument("--draws", type=int, default=10)
    parser.add_argument("--control_n", type=int, default=4)
    parser.add_argument("--primary", help="Head shown by finding and progression (default: the first head)")
    parser.add_argument("--primary_n", type=int, default=4)
    parser.add_argument("--fixed", nargs="*", default=[], help="name=threshold for the area measure (default 0.5)")
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--panels", type=int, default=0, help="Example panels (CheXpert images) of this many rows")
    parser.add_argument("--panels_dir", help="Folder outside the repository for the panels")
    parser.add_argument("--panels_pick", default="spread", choices=("spread", "best"),
                        help="spread: rows over findings and progressions, chosen before scoring; best: after "
                             "scoring, the rows where --primary with --primary_n supports scores best (one per finding "
                             "and progression first), redrawn in a second, small pass")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--precision", default="bf16", choices=("fp32", "bf16"))
    parser.add_argument("--chunk", type=int, default=32)
    parser.add_argument("--query_chunk", type=int, default=8)
    parser.add_argument("--cache_pairs", type=int, default=700, help="Image pairs whose tokens stay cached (~13 MB "
                                                                       "each)")
    parser.add_argument("--seed", type=int, default=20261217)
    parser.add_argument("--missions", nargs="+", choices=("main", "+", "-", "any", "pair"),
                        help="Run only these missions (default all); the support draws stay those of the full run")
    parser.add_argument("--compare", nargs=2, action="append", default=[], metavar=("A", "B"),
                        help="Paired A - B on the same rows and support draws (heads, or their _n0 / arm A)")
    args = parser.parse_args(argv)
    args.training_free, args.finetune_steps = False, 0
    if args.panels and (not args.panels_dir or inside_repository(args.panels_dir)):
        parser.error("--panels needs --panels_dir outside the repository (the panels show CheXpert X-rays)")
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    specs = evaluate_few_shot_specs(args)
    heads, config, provenance = specs
    extractor = evaluate_few_shot.make_extractor(config, args)
    predictors, extra = evaluate_few_shot.predictors_for(heads, args, config, args.device)
    unknown = sorted({name for pair in args.compare for name in pair} - set(predictors))
    if unknown:
        parser.error(f"--compare names not among the predictors {sorted(predictors)}: {unknown}")
    thresholds = {}
    for item in args.fixed:
        name, _, value = item.partition("=")
        thresholds[name] = float(value)
    items = build_items(read_examples(args.audit), load_located(args.images, set(args.sources)), args.frame)
    if not items:
        raise ValueError("No scorable pair-findings with both images available")
    pair_items = build_pair_items(items)
    everything = {**items, **pair_items}
    manifest = build_manifest(items, tuple(args.n_values), args.draws, args.control_n, args.seed,
                              pair_items=pair_items)
    if args.missions:  # every support set is drawn from its own seed, so a subset keeps the full run's draws
        manifest["entries"] = [entry for entry in manifest["entries"] if entry["mission"] in args.missions]
        manifest["meta"].update(missions=sorted(args.missions), sha256=few_shot_manifests.manifest_hash(manifest))
    source = GoldSource(everything, config["rotation_k"], config["flip_horizontal"])
    primary = args.primary or next(name for name, predictor in predictors.items() if predictor.uses_support)
    panel_rows = panel_selection(items, args.panels, args.seed) if args.panels and args.panels_pick == "spread" else ()
    print(f"[chextemporal] {len(items)} pair-findings, {len(pair_items)} pairs, {len(manifest['entries'])} support "
          f"sets, {len(predictors)} predictors", flush=True)
    scorer = RowScorer(args.workers)
    try:
        records, panels = run(manifest, everything, source, extractor, predictors, thresholds, scorer,
                              args.query_chunk, panel_rows, args.primary_n, args.missions)
        if args.panels and args.panels_pick == "best":
            panel_rows = best_panel_rows(records, primary, args.primary_n, args.panels)
            print(f"[chextemporal] panels: the {len(panel_rows)} best rows of {primary} n={args.primary_n}",
                  flush=True)
            panel_manifest, panel_items = panel_pass(manifest, items, set(panel_rows), args.primary_n)
            _, panels = run(panel_manifest, panel_items, source, extractor, predictors, thresholds, scorer,
                            args.query_chunk, panel_rows, args.primary_n, ["main"])
    finally:
        scorer.close()
    rows = [row for item in items.values() for row in item["rows"]]
    meta = dict(items=len(items), rows=len(rows), rows_original=sum(row["subset"] == "original" for row in rows),
                rows_reversed=sum(row["subset"] == "reversed" for row in rows),
                pairs=sum(item["subset"] == "original" for item in pair_items.values()),
                pair_rows=sum(len(item["rows"]) for item in pair_items.values() if item["subset"] == "original"),
                patients=len({item["patient"] for item in items.values()}), sources=sorted(args.sources),
                frame=args.frame, draws=args.draws, n_values=list(args.n_values), control_n=args.control_n,
                bootstrap=args.bootstrap, manifest_sha256=manifest["meta"]["sha256"],
                unavailable=manifest["unavailable"],
                thresholds={name: thresholds.get(name, 0.5) for name in predictors})
    summary = dict(meta=meta, results=report(records, predictors, args.n_values, args.control_n, primary,
                                             args.primary_n, args.bootstrap, args.seed, args.compare),
                   heads=provenance, **extra)
    figures(summary, output, primary)
    (output / "summary.json").write_text(json.dumps(summary, indent=1, default=float) + "\n", encoding="utf-8")
    write_index(summary, output, provenance)
    if panels:
        rows_by_id = {row["id"]: dict(row, item=key) for key, item in items.items() for row in item["rows"]}
        write_panels(panels, items, rows_by_id, source, Path(args.panels_dir), meta["thresholds"])
    print(f"[chextemporal] {output / 'index.md'}")
    return 0


def evaluate_few_shot_specs(args):
    from evaluation.icu_breakdown import load_heads, parse_heads

    return load_heads(parse_heads(args.heads, args.runs_root), args.device)


if __name__ == "__main__":
    raise SystemExit(main())
