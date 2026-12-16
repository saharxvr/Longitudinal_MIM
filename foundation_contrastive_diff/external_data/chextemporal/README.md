# CheXTemporal public gold annotations

This directory mirrors the **public expert annotations only** from
[anonaccount107240/CheXTemporal](https://huggingface.co/datasets/anonaccount107240/CheXTemporal)
at revision `9f228d8da0319a1a24063820191eeb3374a52d02` for reproducible,
non-commercial research evaluation. The source account is anonymized for review.

Attribution: Eva Prakash et al., *CheXTemporal: A Dataset for Temporally-Grounded
Reasoning in Chest Radiography*,
[arXiv:2605.11304v2](https://arxiv.org/abs/2605.11304v2).
Copyright (c) 2025 CheXTemporal authors, as stated in the upstream license.

## License and scope

Annotations are licensed under
[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).
The upstream [license](gold_9f228d8/LICENSE),
[dataset card](gold_9f228d8/README.md), and
[datasheet](gold_9f228d8/DATASHEET.md) are included unchanged. These annotations
are not relicensed under any repository code license.

- The six upstream files are **unmodified**. SHA256 hashes, byte sizes, source
  URLs, and the pinned revision are recorded in
  [provenance.json](gold_9f228d8/provenance.json), generated locally.
- No source X-rays, reports, private clinical annotations, model checkpoints,
  or patient-identifying data have been added to this mirror. Source-supplied
  de-identified patient/study tokens and relative image references remain in
  the public annotation tables.
- Parent X-rays require separate access and compliance with CheXpert, MIMIC-CXR,
  and ReXGradient terms. The annotation license does not grant image access.
- Generated inventories, reversed examples, and future image downloads are
  ignored by default. Only the named public release files are allowed into Git.
- No endorsement by the dataset creators is implied.

## Included gold tables

| File | Contents |
|---|---|
| [gold_progression_pairs.parquet](gold_9f228d8/gold_progression_pairs.parquet) | 1,787 expert progression-label rows |
| [gold_bboxes.parquet](gold_9f228d8/gold_bboxes.parquet) | 1,565 rows listing all boxes for a pair-finding |
| [gold_bboxes_by_label.parquet](gold_9f228d8/gold_bboxes_by_label.parquet) | 1,787 rows with progression-specific boxes |

These represent 738 image pairs, 197 patients, and 1,497 pair-finding groups.
Edema has no spatial annotations. Coordinates need verification against the
exact source image variant before inference or numerical evaluation.

## Validate and generate local inventories

From `foundation_contrastive_diff`, using the project environment:

```powershell
..\.venv\Scripts\python.exe -m pip install -r evaluation\requirements_chextemporal.txt
..\.venv\Scripts\python.exe -m evaluation.prepare_chextemporal audit --gold external_data\chextemporal\gold_9f228d8 --output external_data\chextemporal\audit_local
```

Choose a new audit output directory if that one already exists. The audit verifies
the mirrored files against provenance and writes original-order examples,
patient-fold assignments, and 77 prior-only Resolved examples reversed as New.
No source annotation is modified. For the scientific protocol and comparison
limitations, see [the evaluation review](../../CHEXTEMPORAL_EVALUATION_REVIEW.md).
