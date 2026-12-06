"""ICU support-format study (exploratory, FEW_SHOT_DIFF_PLAN.md section 6). Same heads, same queries (every ICU
pair, leave-group-out supports over groups of patients) and same scoring (|score| > threshold, components > cc_cutoff,
one-to-many F1 against each clinician); only the way the clinicians' labels are given to the supports changes:

    consensus_k  pixels inside the ellipses of >= k clinicians (consensus_1 = every label, no consensus; the
                 reference format is k = 3, mode "consensus")
    votes        every label, each clinician adding 1/5 (signed vote fraction, pool = every labelled pair):
                 3-class heads read vote-weighted cell fractions (a cell inside one clinician's ellipse reads as
                 20% changed), label-value heads read continuous strength = vote fraction
    majority_1   union extent (>= 1 clinician, like consensus_1); where clinicians disagree on the sign, the
                 majority sign, and a tie gives both signs half each (consensus_1 leaves such pixels out, so a grid
                 cell fully inside them reads as unchanged)
    split_1      union extent; every pixel gives both signs in the share of the clinicians voting each (3 appearance
                 and 1 disappearance votes -> 75% / 25%)
    reader:X     one clinician's ellipses only, scored against X (does the head adapt to X?) and the others;
                 supports come from every pair (a pair X left empty is a no-change support; --reader_pool)

    python -m evaluation.icu_support_study --run_root RUN --clinical_root CLIN --output OUT [--arm_a_checkpoint A]

The support format and n may be chosen on ICU-100 (FEW_SHOT_DIFF_PLAN.md section 6, no fixed primary result):
per head, the setting with the best F1 on 9 query groups is scored on the held-out group, which gives the F1 to
expect from that choice (cross_validated_selection). Heads and epochs are chosen on synthetic validation.

Writes index.md, summary.json and study.png (publishable).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from datasets.pair_dataset import _to_chw, orient_tensor
from evaluation import evaluate_few_shot, few_shot_eval, few_shot_manifests
from evaluation.evaluate_clinical import icu_patients
from models import signed_change_map
from models.few_shot_head import LABEL_CHANNELS, support_labels

PRIMARY_N = 16
UNION_SIGN_MODES = ("majority_1", "split_1")
# 4 x 4 ordered-dither thresholds: a pixel is appearance where its appearance share exceeds the threshold, so
# every support grid cell (~14 px) carries the mixed share (the heads only read per-cell sign fractions).
BAYER = (np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]], np.float32) + 0.5) / 16


class SupportModes:
    """Wraps an ICU source (load() with images, annotations and native shape): every support mode above."""

    def __init__(self, source):
        self.source, self.cases, self.readers = source, source.cases, tuple(source.readers)
        self.rotation_k, self.flip = source.rotation_k, source.flip
        self.consensus_k = getattr(source, "consensus_k", 3)

    def load(self, key):
        return self.source.load(key)

    def votes(self, key):
        """Per-pixel number of clinicians marking appearance / disappearance (native geometry)."""
        annotations = self.load(key)["annotations"]
        return tuple(np.stack([masks[sign] for masks in annotations.values()]).sum(0) for sign in (0, 1))

    def consensus(self, key, k=None):
        return tuple(votes >= (k or self.consensus_k) for votes in self.votes(key))

    def native_masks(self, key, mode):
        if "@" in key:  # one clinician's labels of one support pair (icu_support_kinds "mixed")
            key, reader = key.split("@", 1)
            return tuple(self.load(key)["annotations"][reader])
        if mode == "consensus":
            return self.consensus(key)
        if mode.startswith("consensus_"):
            return self.consensus(key, int(mode.rsplit("_", 1)[1]))
        if mode in ("votes", "mixed") or mode in UNION_SIGN_MODES:
            return self.consensus(key, 1)
        if mode.startswith("reader:"):
            return tuple(self.load(key)["annotations"][mode.split(":", 1)[1]])
        if mode.startswith("without:"):  # union of the other clinicians
            left = mode.split(":", 1)[1]
            annotations = self.load(key)["annotations"]
            if left not in annotations:
                raise ValueError(f"Unknown clinician in {mode}")
            return tuple(np.any([masks[sign] for reader, masks in annotations.items() if reader != left], 0)
                         for sign in (0, 1))
        raise ValueError(f"Unknown support mode {mode}")

    def nonempty(self, key, mode):
        return any(mask.any() for mask in self.native_masks(key, mode))

    def _frame(self, array):
        return orient_tensor(_to_chw(np.asarray(array, np.float32), few_shot_eval.SIZE), self.rotation_k, self.flip)

    def union_signed(self, key, mode):
        """Signed +-0.5 support GT over the union of the clinicians' marks; disagreeing pixels are split between
        the signs by ordered dithering in the model frame (majority_1: 1 / 0 / 0.5 for a majority of appearance /
        disappearance / a tie; split_1: the appearance vote share). Nothing is ignored."""
        positive, negative = self.votes(key)
        marked = (positive + negative) > 0
        if mode == "majority_1":
            share = np.where(positive > negative, 1.0, np.where(positive < negative, 0.0, 0.5))
        else:
            share = positive / np.maximum(positive + negative, 1)
        coverage = self._frame(marked)
        share = self._frame(np.where(marked, share, 0.0)) / coverage.clamp_min(1e-6)
        rows, cols = share.shape[-2:]
        threshold = torch.from_numpy(np.tile(BAYER, (-(-rows // 4), -(-cols // 4)))[:rows, :cols])
        union = coverage > 0.5
        appearance = union & (share > threshold)
        return appearance.float() * 0.5 - (union & ~appearance).float() * 0.5

    def item(self, key, mode="consensus"):
        images = self.load(key.split("@", 1)[0])["images"]
        if mode in UNION_SIGN_MODES:
            signed = self.union_signed(key, mode)
            return images[0], images[1], signed, torch.zeros_like(signed, dtype=torch.bool)
        if mode == "votes":
            positive, negative = self.votes(key)
            signed = self._frame((positive - negative) / len(self.readers))
            ignore = self._frame((positive > 0) & (positive == negative)) > 0.5  # equal votes for both signs
            return images[0], images[1], signed, ignore
        positive, negative = (self._frame(mask) > 0.5 for mask in self.native_masks(key, mode))
        return images[0], images[1], positive.float() * 0.5 - negative.float() * 0.5, positive & negative


def soft_grid_labels(gt, ignore=None, grid=37):
    """grid_labels with soft membership: a pixel of signed value v counts |v| (clipped to 1) toward its sign's
    cell fraction. Equals grid_labels for +-1 masks."""
    valid = torch.ones_like(gt, dtype=torch.bool) if ignore is None else ~ignore.bool()
    pooled = F.adaptive_avg_pool2d(torch.cat((gt.clamp(0, 1) * valid, (-gt).clamp(0, 1) * valid, valid.float()), 1),
                                   grid)
    signs = torch.where(pooled[:, 2:3] > 0, pooled[:, :2] / pooled[:, 2:3].clamp_min(1e-6),
                        torch.zeros_like(pooled[:, :2])).clamp(0, 1)
    unchanged = (1 - signs.sum(1, keepdim=True)).clamp_min(0)
    return torch.cat((unchanged, signs), 1).flatten(2).transpose(1, 2).contiguous()


class VotePredictor:
    """A head given vote-fraction supports (mode "votes")."""

    uses_support = True

    def __init__(self, predictor, threshold=0.001, scale=0.25):
        self.head, self.threshold, self.scale = predictor.head, threshold, scale

    @torch.no_grad()
    def __call__(self, query, support=None, labels=None, targets=None):
        gt, ignore = targets
        if getattr(self.head, "label_channels", LABEL_CHANNELS) == LABEL_CHANNELS:
            labels = soft_grid_labels(gt, ignore, self.head.grid)
        else:
            labels = support_labels(gt * self.scale, ignore, self.threshold, self.head.grid, "continuous", self.scale)
        output = self.head(*query, support[0], support[1], labels)
        return signed_change_map(output[0] if isinstance(output, tuple) else output)


def default_modes(readers, consensus_k=3):
    others = [f"consensus_{k}" for k in range(1, len(readers) + 1) if k != consensus_k]
    return ["consensus", *others, "votes", *UNION_SIGN_MODES, *[f"reader:{reader}" for reader in readers]]


def support_pool(source, pairs, mode, reader_pool="all"):
    """Pairs a support may come from. One clinician's labels: every pair by default (a pair that clinician left
    empty is a no-change support); consensus / votes: pairs whose label is not empty."""
    if mode.startswith("reader:") and reader_pool == "all":
        return list(pairs)
    return [key for key in pairs if source.nonempty(key, mode)]


def _stacks(run, name, n):
    keys = sorted((key for key in run["results"].get(name, {}) if key[0] == n and not isinstance(key[1], str)),
                  key=lambda key: key[1])
    return [np.stack([run["results"][name][key][pair] for pair in run["pairs"]]) for key in keys]


def reference_f1(stacks, weights=None):
    """One-to-many F1 against every reference (readers + consensus), averaged over draws: [refs], or [B, refs]
    with bootstrap pair weights [B, pairs]."""
    values = []
    for terms in stacks:
        collapsed = terms.sum(2)  # [pairs, refs, 6]
        summed = collapsed.sum(0) if weights is None else np.einsum("bp,prk->brk", weights, collapsed)
        values.append(few_shot_eval.vector_scores(summed)["one_to_many"])
    return np.mean(values, 0)


def _ci(samples):
    return [float(np.quantile(samples, .025)), float(np.quantile(samples, .975))]


def _draw_terms(run, name, n):
    """[draws, pairs, references, 6]: per-pair counts of every draw, both signs summed."""
    return np.stack(_stacks(run, name, n)).sum(3)


def _mean_f1(counts, readers):
    """Counts [..., draws, references, 6] -> mean clinician one-to-many F1, averaged over draws: [...]."""
    return few_shot_eval.vector_scores(counts)["one_to_many"][..., readers].mean(-1).mean(-1)


def _bootstrap_f1(terms, weights, readers):
    """terms [draws, pairs, references, 6], pair weights [B, pairs] -> [B]."""
    draws, pairs = terms.shape[:2]
    flat = terms.transpose(1, 0, 2, 3).reshape(pairs, -1).astype(np.float64)
    return _mean_f1((weights @ flat).reshape(len(weights), draws, *terms.shape[2:]), readers)


def cross_validated_selection(candidates, group, readers, weights=None, chunk=100):
    """F1 to expect from choosing a setting on ICU: for each query group, the candidate with the best mean clinician
    F1 on the other groups' pairs is applied to that group, and the held-out counts are pooled. candidates:
    {label: terms [draws, pairs, references, 6]}, ties go to the first label; group: [pairs] query group. With
    bootstrap pair weights [B, pairs] the whole choice is repeated on every resample."""
    labels = list(candidates)
    terms = np.stack([candidates[label] for label in labels]).astype(np.float64)  # [C, draws, pairs, refs, 6]
    group = np.asarray(group)
    folds = np.unique(group)
    held, choices = np.zeros(terms.shape[1:2] + terms.shape[3:]), {}
    for fold in folds:
        inside = group == fold
        best = int(np.argmax(_mean_f1(terms[:, :, ~inside].sum(2), readers)))
        choices[int(fold)] = labels[best]
        held += terms[best][:, inside].sum(1)
    apparent = _mean_f1(terms.sum(2), readers)
    result = dict(f1=float(_mean_f1(held, readers)), candidates=len(labels), choices=choices,
                  in_sample_best=labels[int(np.argmax(apparent))], in_sample_f1=float(apparent.max()))
    result["optimism"] = result["in_sample_f1"] - result["f1"]
    if weights is None:
        return result
    count, draws, pairs = terms.shape[:3]
    shape = (count, draws) + terms.shape[3:]
    flat = terms.transpose(2, 0, 1, 3, 4).reshape(pairs, -1)
    samples = []
    for start in range(0, len(weights), chunk):
        block = weights[start:start + chunk]
        rows, held = np.arange(len(block)), np.zeros((len(block),) + terms.shape[1:2] + terms.shape[3:])
        for fold in folds:
            inside = group == fold
            best = _mean_f1((block[:, ~inside] @ flat[~inside]).reshape(len(block), *shape), readers).argmax(1)
            held += (block[:, inside] @ flat[inside]).reshape(len(block), *shape)[rows, best]
        samples.append(_mean_f1(held, readers))
    result["samples"] = np.concatenate(samples)
    result["ci95"] = _ci(result["samples"])
    return result


def selection_report(runs, modes, info, supported, group, readers, weights=None, reference_n=16):
    """Per support-using head: support format x n chosen by cross_validated_selection, compared (paired, same
    resamples) with consensus supports at reference_n and with the support-free predictors."""
    free = [name for name in runs[modes[0]]["results"] if name not in supported]
    report = {}
    for name in supported:
        candidates = {f"{mode} n{n}": _draw_terms(runs[mode], name, n)
                      for mode in modes for n in info[mode]["n_values"] if runs[mode]["results"].get(name)}
        if not candidates:
            continue
        entry = cross_validated_selection(candidates, group, readers, weights)
        counts = {}
        for label in entry["choices"].values():
            counts[label] = counts.get(label, 0) + 1
        entry["chosen_counts"] = counts
        compared = {}
        if f"{modes[0]} n{reference_n}" in candidates:
            compared[f"{modes[0]} n{reference_n}"] = candidates[f"{modes[0]} n{reference_n}"]
        compared.update({other: _draw_terms(runs[modes[0]], other, 0) for other in free})
        entry["vs"] = {}
        for label, terms in compared.items():
            row = dict(difference=entry["f1"] - float(_mean_f1(terms.sum(1), readers)))
            if weights is not None:
                row["ci95"] = _ci(entry["samples"] - _bootstrap_f1(terms, weights, readers))
            entry["vs"][label] = row
        entry.pop("samples", None)
        report[name] = entry
    return report


def study(source, extractor, predictors, modes, n_values=(4, 16, 64), draws=5, groups=10, threshold=0.75,
          cc_cutoff=250, bootstrap=1000, seed=20261127, query_chunk=8, target_threshold=0.001, magnitude_scale=0.25,
          reader_pool="all"):
    pairs = sorted(source.cases)
    supported = {name: predictor for name, predictor in predictors.items() if predictor.uses_support}
    free = {name: predictor for name, predictor in predictors.items() if not predictor.uses_support}
    runs, info, groups_of = {}, {}, None
    for index, mode in enumerate(modes):
        pool = support_pool(source, pairs, mode, reader_pool)
        empty = sum(not source.nonempty(key, mode) for key in pool)
        manifest = few_shot_manifests.icu_manifest(pairs, pool, patients=icu_patients(source.cases),
                                                   n_values=tuple(n_values), draws=draws, groups=groups, seed=seed)
        assigned = {key: entry["group"] for entry in manifest["entries"] for key in entry["queries"]}
        if groups_of is not None and assigned != groups_of:
            raise ValueError(f"Query groups of {mode} differ from those of {modes[0]}")
        groups_of = assigned
        dropped = sorted({item["n"] for item in manifest["unavailable"]})  # some query group lacks n supports
        entries = [entry for entry in manifest["entries"] if entry["n"] not in dropped]
        chosen = {name: (VotePredictor(predictor, target_threshold, magnitude_scale)
                         if mode == "votes" and isinstance(predictor, few_shot_eval.HeadPredictor) else predictor)
                  for name, predictor in supported.items()}
        if index == 0:
            chosen.update(free)
        print(f"[support study] {mode}: pool {len(pool)} ({empty} without a label), "
              f"n {[n for n in n_values if n not in dropped]}", flush=True)
        runs[mode] = few_shot_eval.run_icu(dict(manifest, entries=entries), source, extractor, chosen, mode,
                                           threshold, cc_cutoff, query_chunk=query_chunk, ensemble=False)
        info[mode] = dict(pool=len(pool), empty_supports=empty, n_values=[n for n in n_values if n not in dropped],
                          dropped_n=dropped, manifest_sha256=manifest["meta"]["sha256"])
    references = runs[modes[0]]["reference_names"]
    readers = [index for index, name in enumerate(references) if name != "consensus"]
    weights = None
    if bootstrap:
        samples = np.random.default_rng(seed).integers(0, len(pairs), size=(bootstrap, len(pairs)))
        weights = np.stack([np.bincount(sample, minlength=len(pairs)) for sample in samples]).astype(np.float64)
    table, boots = {}, {}
    for mode, run in runs.items():
        table[mode] = {}
        for name in run["results"]:
            table[mode][name] = {}
            for n in sorted({key[0] for key in run["results"][name]}):
                stacks = _stacks(run, name, n)
                point = reference_f1(stacks)
                row = dict(mean=float(point[readers].mean()), draws=len(stacks),
                           per_reference=dict(zip(references, map(float, point))))
                if weights is not None:
                    boots[(mode, name, n)] = reference_f1(stacks, weights)
                    row["ci95"] = _ci(boots[(mode, name, n)][:, readers].mean(-1))
                    base = boots.get((modes[0], name, n))
                    if mode != modes[0] and base is not None:
                        difference = boots[(mode, name, n)][:, readers].mean(-1) - base[:, readers].mean(-1)
                        row["vs_" + modes[0]] = dict(
                            difference=row["mean"] - table[modes[0]][name][f"n{n}"]["mean"], ci95=_ci(difference))
                table[mode][name][f"n{n}"] = row
    adaptation = {}
    reader_modes = [f"reader:{references[index]}" for index in readers]
    compared = [modes[0], *reader_modes]
    for name in supported if all(mode in table for mode in compared) else ():
        sizes = [n for n in n_values if all(f"n{n}" in table[mode].get(name, {}) for mode in compared)]
        if not sizes:
            continue
        n = PRIMARY_N if PRIMARY_N in sizes else sizes[-1]
        rows = [mode for mode in modes if f"n{n}" in table[mode].get(name, {})]
        matrix = {mode: {references[index]: table[mode][name][f"n{n}"]["per_reference"][references[index]]
                         for index in readers} for mode in rows}
        own_point = np.mean([matrix[f"reader:{references[r]}"][references[r]] for r in readers])
        consensus_point = np.mean([matrix[modes[0]][references[r]] for r in readers])
        others_point = np.mean([np.mean([matrix[f"reader:{references[o]}"][references[r]] for o in readers if o != r])
                                for r in readers])
        entry = dict(n=n, matrix=matrix, own=float(own_point),
                     own_vs_consensus=dict(difference=float(own_point - consensus_point)),
                     own_vs_other_readers=dict(difference=float(own_point - others_point)))
        if weights is not None:
            boot = {mode: boots[(mode, name, n)] for mode in compared}
            own = np.mean([boot[f"reader:{references[r]}"][:, r] for r in readers], 0)
            consensus = np.mean([boot[modes[0]][:, r] for r in readers], 0)
            others = np.mean([np.mean([boot[f"reader:{references[o]}"][:, r] for o in readers if o != r], 0)
                              for r in readers], 0)
            entry["own_vs_consensus"]["ci95"] = _ci(own - consensus)
            entry["own_vs_other_readers"]["ci95"] = _ci(own - others)
        adaptation[name] = entry
    if any(run["pairs"] != pairs for run in runs.values()):
        raise ValueError("Every support mode must score all pairs")
    selection = selection_report(runs, modes, info, list(supported), [groups_of[key] for key in pairs], readers,
                                 weights, PRIMARY_N)
    return dict(modes=list(modes), info=info, table=table, adaptation=adaptation, selection=selection,
                references=references,
                consensus_k=source.consensus_k, pairs=len(pairs), n_values=list(n_values), draws=draws, groups=groups,
                threshold=threshold, cc_cutoff=cc_cutoff, bootstrap=bootstrap, runs=runs)


def _cell(value, digits=3):
    return "-" if value is None else f"{value:.{digits}f}"


def _difference(row, key):
    item = row.get(key)
    if not item:
        return ""
    return f" ({item['difference']:+.3f}, {item['ci95'][0]:+.3f} to {item['ci95'][1]:+.3f})"


def _signed(item):
    if "ci95" not in item:
        return f"{item['difference']:+.3f}"
    return f"{item['difference']:+.3f} ({item['ci95'][0]:+.3f} to {item['ci95'][1]:+.3f})"


def _selection_lines(report):
    selection = report.get("selection") or {}
    if not selection:
        return []
    compared = list(dict.fromkeys(label for entry in selection.values() for label in entry["vs"]))
    lines = ["", f"## Support format and n chosen on ICU, cross-validated over the {report['groups']} query groups", "",
             "Per head, the support format and n with the best mean clinician F1 on the other groups' pairs are "
             "applied to each query group; the cross-validated F1 pools these held-out predictions, and the bootstrap "
             "repeats the whole choice on every resample. 'Best on all pairs' is what picking the best cell of the "
             "tables above reports; optimism = best on all pairs - cross-validated F1. A group's labels are never "
             "scored while its setting is chosen (they do serve as supports for the other groups, as in every table).",
             "", "| head | settings compared | cross-validated F1 (95% CI) | best on all pairs | optimism | "
                 "chosen in the folds | " + " | ".join(f"vs {label}" for label in compared) + " |",
             "|---" * (6 + len(compared)) + "|"]
    for name, entry in selection.items():
        ci = f" ({entry['ci95'][0]:.3f} to {entry['ci95'][1]:.3f})" if "ci95" in entry else ""
        chosen = ", ".join(f"{label} x{count}" for label, count in
                           sorted(entry["chosen_counts"].items(), key=lambda item: -item[1]))
        cells = [_signed(entry["vs"][label]) if label in entry["vs"] else "-" for label in compared]
        lines.append(f"| {name} | {entry['candidates']} | {entry['f1']:.3f}{ci} | {entry['in_sample_best']} "
                     f"{entry['in_sample_f1']:.3f} | {entry['optimism']:+.3f} | {chosen} | " + " | ".join(cells) + " |")
    return lines


def write_outputs(report, output, title, heads):
    output = Path(output)
    modes, table = report["modes"], report["table"]
    supported = [name for name in table[modes[0]] if any(key != "n0" for key in table[modes[0]][name])]
    free = [name for name in table[modes[0]] if name not in supported]
    lines = [f"# ICU support-format study: {title}", "",
             "ICU-100 is a reused cohort and also serves for development (FEW_SHOT_DIFF_PLAN.md section 6, no fixed "
             "primary result): the support format and n may be chosen here, and the cross-validated table gives the "
             "F1 to expect from that choice. Heads and their epochs are chosen on synthetic validation.",
             f"Queries: all {report['pairs']} pairs; supports from the other query groups ({report['groups']} groups "
             "of patients), "
             f"{report['draws']} draws per n. Scoring: |score| > {report['threshold']}, components > "
             f"{report['cc_cutoff']} px, one-to-many F1 averaged over the clinicians; 95% pair-bootstrap CI "
             f"({report['bootstrap']} samples). Differences are paired against the `{modes[0]}` supports "
             f"(the reference format).",
             "", "Heads: " + ", ".join(f"{name} (epoch {row['epoch']}, val {_cell(row['val_selection_score'])})"
                                       for name, row in heads.items()), "",
             "## Support labels", "",
             "| mode | how the clinicians' labels are given | pool pairs | of them without a label | n not possible |",
             "|---|---|---|---|---|"]
    count = len([name for name in report["references"] if name != "consensus"])
    describe = dict(consensus=f"pixels marked by >= {report['consensus_k']} of {count} (reference format)",
                    votes=f"every label, {100 / count:.0f}% per clinician",
                    majority_1="union; sign disagreements: majority sign, a tie half each",
                    split_1="union; every pixel split between the signs by the clinicians' votes")
    for mode in modes:
        text = describe.get(mode) or (f"pixels marked by >= {mode.rsplit('_', 1)[1]} of {count}" if mode.startswith(
            "consensus_") else f"{mode.split(':', 1)[1]}'s ellipses only")
        if mode == "consensus_1":
            text += " (union, no consensus)"
        info = report["info"][mode]
        lines.append(f"| {mode} | {text} | {info['pool']} | {info.get('empty_supports', 0)} | "
                     f"{', '.join(map(str, info['dropped_n'])) or '-'} |")
    n = PRIMARY_N if PRIMARY_N in report["n_values"] else report["n_values"][-1]
    lines += ["", f"## Mean clinician one-to-many F1 at n = {n} (difference vs `{modes[0]}`, 95% CI)", "",
              "| supports | " + " | ".join(supported) + " |", "|---" * (len(supported) + 1) + "|"]
    for mode in modes:
        cells = []
        for name in supported:
            row = table[mode].get(name, {}).get(f"n{n}")
            cells.append("-" if row is None else f"{row['mean']:.3f}{_difference(row, 'vs_' + modes[0])}")
        lines.append(f"| {mode} | " + " | ".join(cells) + " |")
    if free:
        lines += ["", "Without supports: " + ", ".join(
            f"{name} {table[modes[0]][name]['n0']['mean']:.3f}" for name in free)]
    lines += ["", "All support sizes (mean clinician one-to-many F1):", "",
              "| supports | " + " | ".join(f"{name} n={size}" for name in supported for size in report["n_values"])
              + " |", "|---" * (len(supported) * len(report["n_values"]) + 1) + "|"]
    for mode in modes:
        lines.append(f"| {mode} | " + " | ".join(_cell(table[mode].get(name, {}).get(f"n{size}", {}).get("mean"))
                                                  for name in supported for size in report["n_values"]) + " |")
    lines += _selection_lines(report)
    readers = [name for name in report["references"] if name != "consensus"]
    for name, entry in report["adaptation"].items():
        lines += ["", f"## {name}: supports from one clinician, scored against each clinician (n = {entry['n']})", "",
                  "| supports \\ scored against | " + " | ".join(readers) + " | mean |", "|---" * (len(readers) + 2) + "|"]
        for mode, row in entry["matrix"].items():
            own = mode.split(":", 1)[1] if mode.startswith("reader:") else None
            cells = [f"**{row[reader]:.3f}**" if reader == own else f"{row[reader]:.3f}" for reader in readers]
            lines.append(f"| {mode} | " + " | ".join(cells) + f" | {np.mean(list(row.values())):.3f} |")
        if "ci95" in entry["own_vs_consensus"]:
            lines += ["", f"Own clinician's supports, scored against that clinician (diagonal mean {entry['own']:.3f}): "
                          f"vs consensus supports {entry['own_vs_consensus']['difference']:+.3f} "
                          f"({entry['own_vs_consensus']['ci95'][0]:+.3f} to {entry['own_vs_consensus']['ci95'][1]:+.3f}); "
                          f"vs the other clinicians' supports {entry['own_vs_other_readers']['difference']:+.3f} "
                          f"({entry['own_vs_other_readers']['ci95'][0]:+.3f} to "
                          f"{entry['own_vs_other_readers']['ci95'][1]:+.3f})."]
    lines += ["", "![F1 per support mode](study.png)"]
    (output / "index.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    _plot(report, supported, free, n, output / "study.png")


def _plot(report, supported, free, n, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    modes, table = report["modes"], report["table"]
    figure, axis = plt.subplots(figsize=(max(8, 0.9 * len(modes) * max(1, len(supported)) / 2), 4.5))
    width = 0.8 / max(1, len(supported))
    for index, name in enumerate(supported):
        rows = [table[mode].get(name, {}).get(f"n{n}") for mode in modes]
        means = [row["mean"] if row else np.nan for row in rows]
        errors = np.array([[row["mean"] - row["ci95"][0], row["ci95"][1] - row["mean"]] if row and "ci95" in row
                           else [0, 0] for row in rows]).T
        axis.bar(np.arange(len(modes)) + (index - (len(supported) - 1) / 2) * width, means, width, yerr=errors,
                 capsize=2, label=name)
    for index, name in enumerate(free):
        axis.axhline(table[modes[0]][name]["n0"]["mean"], linestyle="--", color=f"C{len(supported) + index}",
                     label=f"{name} (no support)")
    axis.set_xticks(np.arange(len(modes)))
    axis.set_xticklabels(modes, rotation=30, ha="right", fontsize=8)
    axis.set_ylabel(f"mean clinician one-to-many F1 (n = {n})")
    axis.legend(fontsize=7)
    figure.tight_layout()
    figure.savefig(path, dpi=120)
    plt.close(figure)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--run_root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--clinical_root", required=True)
    parser.add_argument("--arms", nargs="*", help="best_<name>.pt to evaluate (default: every head of the run)")
    parser.add_argument("--arm_a_checkpoint")
    parser.add_argument("--modes", nargs="+", help="Default: consensus, consensus_k for the other k, votes, "
                                                   "reader:<each clinician>")
    parser.add_argument("--reader_pool", choices=("all", "nonempty"), default="all",
                        help="One clinician's supports: every pair (an empty pair is a no-change support) or only "
                             "pairs that clinician labelled")
    parser.add_argument("--n_values", nargs="+", type=int, default=[4, 16, 64])
    parser.add_argument("--draws", type=int, default=5)
    parser.add_argument("--groups", type=int, default=10)
    parser.add_argument("--consensus_k", type=int, default=3)
    parser.add_argument("--threshold", type=float, default=0.75)
    parser.add_argument("--cc_cutoff", type=int, default=250)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--training_free", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--precision", default="bf16", choices=("fp32", "bf16"))
    parser.add_argument("--chunk", type=int, default=32)
    parser.add_argument("--query_chunk", type=int, default=8)
    parser.add_argument("--cache_pairs", type=int, default=1200)
    parser.add_argument("--seed", type=int, default=20261127)
    args = parser.parse_args(argv)
    args.finetune_steps = 0
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    heads, config, provenance = evaluate_few_shot.load_few_shot_heads(args.run_root, args.arms, args.device)
    extractor = evaluate_few_shot.make_extractor(config, args)
    predictors, extra = evaluate_few_shot.predictors_for(heads, args, config, args.device)
    source = SupportModes(few_shot_eval.ICUPairSource(args.clinical_root, config["rotation_k"],
                                                      config["flip_horizontal"], args.consensus_k))
    modes = args.modes or default_modes(source.readers, source.consensus_k)
    report = study(source, extractor, predictors, modes, args.n_values, args.draws, args.groups, args.threshold,
                   args.cc_cutoff, args.bootstrap, args.seed, args.query_chunk, config.get("target_threshold", 0.001),
                   config.get("magnitude_scale", 0.25), args.reader_pool)
    report.pop("runs")
    report.update(run_root=str(args.run_root), heads=provenance, **extra)
    (output / "summary.json").write_text(json.dumps(report, indent=1, default=float) + "\n", encoding="utf-8")
    write_outputs(report, output, Path(args.run_root).name, provenance)
    print(f"[support study] {output / 'index.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
