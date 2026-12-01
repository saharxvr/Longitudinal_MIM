"""Detection threshold per head chosen on synthetic validation, for a secondary ICU metric
(FEW_SHOT_DIFF_PLAN.md section 6; the primary ICU metric stays |score| > 0.75).

The synthetic validation tasks are pathologies the few-shot heads never trained on, so choosing the
threshold there uses no ICU information. The ICU rule is reproduced on them: supports and references are
the GT redrawn as annotation-tool ellipses (EllipseLoader), predictions are cut at |score| > t into
sign-specific components > cc_cutoff, and the score is one-to-many component F1 pooled over each task's
queries and no-change (nuisance) pairs, averaged over tasks, at one support size n.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from evaluation import few_shot_eval, few_shot_manifests

THRESHOLDS = (0.3, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.9)
PRIMARY = 0.75


def choose(f1_by_threshold, primary=PRIMARY):
    """Highest F1; ties go to the threshold closest to the primary one."""
    return max(f1_by_threshold, key=lambda threshold: (round(f1_by_threshold[threshold], 12),
                                                       -abs(threshold - primary)))


def calibration_predictors(predictors):
    """Model heads and arm A (HeadPredictor); training-free baselines and fine-tuning are not calibrated."""
    return {name: predictor for name, predictor in predictors.items()
            if isinstance(predictor, few_shot_eval.HeadPredictor)}


@torch.no_grad()
def calibrate(manifest, source, extractor, predictors, n=16, thresholds=THRESHOLDS, cc_cutoff=250, primary=PRIMARY,
              query_chunk=8):
    """{"n", "thresholds", "predictors": {name: {threshold, f1, f1_primary, f1_by_threshold, per_task}}}."""
    from evaluation.rescore_subset_clinical_many import comparison_terms, components
    from evaluation.sweep_clinical_postprocessing import masks_for

    sizes = sorted({entry["n"] for entry in manifest["entries"]})
    n = max([size for size in sizes if size <= n] or sizes[:1])
    loader = few_shot_eval.EllipseLoader(source.item)
    terms = defaultdict(lambda: np.zeros(6, np.int64))
    tasks = set()
    for entry in manifest["entries"]:
        if entry["n"] != n:
            continue
        tasks.add(entry["task"])
        bundle = few_shot_eval.SupportBundle(entry["support"], extractor, loader)
        keys = entry["queries"] + entry["nuisance"]
        for start in range(0, len(keys), query_chunk):
            chunk = keys[start:start + query_chunk]
            query = extractor.pairs(chunk, loader)
            references = []
            for key in chunk:
                gt = loader(key)[2][0].numpy()
                references.append((components(gt > 0), components(gt < 0)))
            for name, predictor in predictors.items():
                prediction = few_shot_eval.predict(predictor, query, bundle.tokens, bundle.labels, bundle.targets)
                for index in range(len(chunk)):
                    scores = prediction[index, 0].float().numpy()
                    for threshold in thresholds:
                        masks = masks_for(scores, f"components_{cc_cutoff}", threshold)
                        for sign in (0, 1):
                            terms[(name, threshold, entry["task"])] += comparison_terms(
                                components(masks[sign]), references[index][sign])
    result = {}
    for name in predictors:
        per_task = {threshold: {task: float(few_shot_eval.vector_scores(terms[(name, threshold, task)])["one_to_many"])
                                for task in sorted(tasks)} for threshold in thresholds}
        f1 = {threshold: float(np.mean(list(values.values()))) for threshold, values in per_task.items()}
        chosen = choose(f1, primary)
        result[name] = dict(threshold=chosen, f1=f1[chosen], f1_primary=f1.get(primary), f1_by_threshold=f1,
                            per_task=per_task)
    return dict(n=n, cc_cutoff=cc_cutoff, primary=primary, thresholds=list(thresholds), tasks=sorted(tasks),
                predictors=result)


def calibrate_run(run_root, source, extractor, predictors, n=16, cc_cutoff=250, primary=PRIMARY):
    """calibrate() on the run's synthetic selection manifest, for the heads and arm A in predictors."""
    manifest = few_shot_manifests.read_manifest(Path(run_root) / "val_selection_manifest.json")
    return calibrate(manifest, source, extractor, calibration_predictors(predictors), n, cc_cutoff=cc_cutoff,
                     primary=primary)


def calibrated_icu(manifest, source, extractor, predictors, thresholds, n_values=(16,), cc_cutoff=250,
                   bootstrap=2000, seed=20261127, reference="arm_a_supervised", query_chunk=8):
    """ICU scoring with consensus supports, each predictor at its own threshold, on the manifest entries at
    n_values (support-free predictors at n = 0). Same supports as the primary scoring of that manifest."""
    subset = dict(manifest, entries=[entry for entry in manifest["entries"] if entry["n"] in n_values])
    groups = defaultdict(dict)
    for name, predictor in predictors.items():
        groups[thresholds[name]][name] = predictor
    merged = None
    for threshold, members in sorted(groups.items()):
        run = few_shot_eval.run_icu(subset, source, extractor, members, "consensus", threshold, cc_cutoff,
                                    query_chunk=query_chunk, ensemble=False)
        if merged is None:
            merged = run
        else:
            merged["results"].update(run["results"])
            merged["areas"].update(run["areas"])
    summary = few_shot_eval.summarize_icu(merged, bootstrap=bootstrap, seed=seed)
    differences = {}
    if reference in merged["results"]:
        for name in predictors:
            for n in n_values:
                if name != reference and any(size == n for size, _ in merged["results"][name]):
                    differences[f"{name}-{reference}|n{n}"] = few_shot_eval.paired_difference(
                        merged, name, reference, n, bootstrap=bootstrap, seed=seed)
    return dict(thresholds={name: thresholds[name] for name in predictors}, n_values=list(n_values),
                summary=summary, paired_differences=differences)
