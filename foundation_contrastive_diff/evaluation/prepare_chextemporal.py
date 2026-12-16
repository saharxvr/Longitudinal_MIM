"""Download and audit CheXTemporal gold without assuming a box coordinate frame.

Run from foundation_contrastive_diff:
    python -m evaluation.prepare_chextemporal download --output external_data/chextemporal/gold
    python -m evaluation.prepare_chextemporal audit --gold external_data/chextemporal/gold \
        --output external_data/chextemporal/audit

The inventory is NOT an inference dataset: image access and box geometry must be
verified first. Raw boxes and both timepoints are preserved rather than rescaled.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import copy
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import urllib.request

import numpy as np

from evaluation.few_shot_manifests import partition

REPOSITORY = "anonaccount107240/CheXTemporal"
REVISION = "9f228d8da0319a1a24063820191eeb3374a52d02"
FILES = (
    "README.md", "DATASHEET.md", "LICENSE", "gold_progression_pairs.parquet",
    "gold_bboxes.parquet", "gold_bboxes_by_label.parquet",
)
SIGNS = {"New": 1, "Worse": 1, "Stable": 0, "Improved": -1, "Resolved": -1}
SOURCES = {"chexpert", "mimic", "rexgradient"}
KEY_COLUMNS = (
    "dataset", "patient_id", "study_id_prev", "study_id_curr",
    "img_path_prev", "img_path_curr", "disease_name", "progression",
)


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_content(content, metadata):
    if len(content) != metadata["size"]:
        raise ValueError(f"Size mismatch: {metadata['path']}")
    lfs = metadata.get("lfs")
    if lfs:
        actual = hashlib.sha256(content).hexdigest()
        expected = lfs["oid"]
    else:
        actual = hashlib.sha1(f"blob {len(content)}\0".encode() + content).hexdigest()
        expected = metadata["oid"]
    if actual != expected:
        raise ValueError(f"Content hash mismatch: {metadata['path']}")
    if metadata["path"].endswith(".parquet") and not (
        content[:4] == b"PAR1" and content[-4:] == b"PAR1"
    ):
        raise ValueError(f"Invalid Parquet signature: {metadata['path']}")


def download_gold(output):
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Use a new download directory; refusing to overwrite {output}")
    tree_url = f"https://huggingface.co/api/datasets/{REPOSITORY}/tree/{REVISION}"
    with urllib.request.urlopen(tree_url, timeout=60) as response:
        metadata = {item["path"]: item for item in json.load(response)}
    missing = set(FILES) - metadata.keys()
    if missing:
        raise ValueError(f"Pinned release is missing files: {sorted(missing)}")
    output.mkdir(parents=True)
    provenance = dict(repository=REPOSITORY, revision=REVISION, files={})
    for name in FILES:
        url = f"https://huggingface.co/datasets/{REPOSITORY}/resolve/{REVISION}/{name}"
        with urllib.request.urlopen(url, timeout=60) as response:
            content = response.read()
        verify_content(content, metadata[name])
        path = output / name
        with path.open("xb") as stream:
            stream.write(content)
        provenance["files"][name] = dict(sha256=file_hash(path), bytes=len(content), url=url)
    with (output / "provenance.json").open("x", encoding="utf-8") as stream:
        json.dump(provenance, stream, indent=2)
        stream.write("\n")
    return provenance


def validate_image_path(value):
    if not isinstance(value, str) or not value:
        raise ValueError("Missing image reference")
    path = PurePosixPath(value)
    if path.is_absolute() or "\\" in value or ":" in value or ".." in path.parts:
        raise ValueError(f"Unsafe image reference: {value}")


def row_key(row):
    return tuple(row[column] for column in KEY_COLUMNS)


def validate_row(row):
    if any(not isinstance(row[column], str) or not row[column] for column in KEY_COLUMNS):
        raise ValueError("Gold identifiers must be nonempty strings")
    if row["dataset"] not in SOURCES or row["progression"] not in SIGNS:
        raise ValueError(f"Unknown source or progression: {row_key(row)}")
    for role in ("prev", "curr"):
        validate_image_path(row[f"img_path_{role}"])
    if row["img_path_prev"] == row["img_path_curr"]:
        raise ValueError(f"Prior and current image are identical: {row_key(row)}")
    for side in ("prior_bboxes", "current_bboxes"):
        for box in row[side]:
            coordinates = [box[axis] for axis in ("x1", "y1", "x2", "y2")]
            if (not all(isinstance(value, (int, float)) and math.isfinite(value)
                        for value in coordinates)
                    or min(coordinates) < 0
                    or box["x1"] >= box["x2"] or box["y1"] >= box["y2"]):
                raise ValueError(f"Invalid box: {box}")
            if box["label"] not in row["box_ids"]:
                raise ValueError(f"Box not associated with this progression label: {box}")


def prepare_inventory(rows, seed=42, groups=5):
    if groups < 2:
        raise ValueError("At least two patient folds are required")
    keys, examples = set(), []
    for row in rows:
        validate_row(row)
        key = row_key(row)
        if key in keys:
            raise ValueError(f"Duplicate progression row: {key}")
        keys.add(key)
        identity = "\0".join(key)
        patient = f"{row['dataset']}:{row['patient_id']}"
        pair = "\0".join((row["dataset"], row["img_path_prev"], row["img_path_curr"]))
        current, prior = row["current_bboxes"], row["prior_bboxes"]
        sign = SIGNS[row["progression"]]
        examples.append(dict(
            label_id=hashlib.sha256(identity.encode()).hexdigest()[:20],
            pair_id=hashlib.sha256(pair.encode()).hexdigest()[:20],
            patient=patient, finding=row["disease_name"], source=row["dataset"],
            progression=row["progression"], sign=sign,
            prior_image=row["img_path_prev"], current_image=row["img_path_curr"],
            prior_study=row["study_id_prev"], current_study=row["study_id_curr"],
            prior_bboxes=prior, current_bboxes=current, box_ids=row["box_ids"],
            current_box_candidate=bool(current and sign),
            prior_only=bool(prior and not current),
            temporal_order="original",
            geometry_verified=False, inference_ready=False,
        ))
    folds = partition([item["patient"] for item in examples], groups, np.random.default_rng(seed))
    for item in examples:
        item["patient_fold"] = folds[item["patient"]]
    return sorted(examples, key=lambda item: item["label_id"])


def reverse_prior_only_resolved(item):
    if (item["progression"] != "Resolved" or not item["prior_bboxes"]
            or item["current_bboxes"] or item["temporal_order"] != "original"):
        raise ValueError("Reversal requires an original prior-only Resolved example")
    result = copy.deepcopy(item)
    for prior, current in (("prior_image", "current_image"), ("prior_study", "current_study"),
                           ("prior_bboxes", "current_bboxes")):
        result[prior], result[current] = result[current], result[prior]
    pair = "\0".join((result["source"], result["prior_image"], result["current_image"]))
    result.update(
        label_id=hashlib.sha256(f"reversed\0{item['label_id']}".encode()).hexdigest()[:20],
        pair_id=hashlib.sha256(pair.encode()).hexdigest()[:20],
        original_label_id=item["label_id"], original_pair_id=item["pair_id"],
        original_progression="Resolved", progression="New", sign=1,
        temporal_order="reversed", current_box_candidate=True, prior_only=False,
        geometry_verified=False, inference_ready=False,
    )
    return result


def summarize(examples, all_boxes):
    findings, geometry, raw_classes, current_classes = {}, {}, Counter(), Counter()
    coordinate_values = defaultdict(lambda: defaultdict(list))
    for item in examples:
        finding = item["finding"]
        stats = findings.setdefault(finding, dict(labels=0, positive=0, negative=0, stable=0,
                                                  current_box_candidates=0, prior_only=0))
        stats["labels"] += 1
        direction = {1: "positive", -1: "negative", 0: "stable"}[item["sign"]]
        if item["prior_bboxes"] or item["current_bboxes"]:
            stats[direction] += 1
        stats["current_box_candidates"] += int(item["current_box_candidate"])
        stats["prior_only"] += int(item["prior_only"])
        raw_classes[item["progression"]] += 1
        if item["current_bboxes"]:
            current_classes[item["progression"]] += 1
        for side in ("prior_bboxes", "current_bboxes"):
            for box in item[side]:
                for axis in ("x1", "y1", "x2", "y2"):
                    coordinate_values[item["source"]][axis].append(box[axis])
    for source, axes in coordinate_values.items():
        geometry[source] = {axis: [min(values), max(values)] for axis, values in axes.items()}
    for finding, stats in findings.items():
        for sign, direction in ((1, "positive"), (-1, "negative"), (0, "stable")):
            stats[f"{direction}_boxed_patients"] = len({
                item["patient"] for item in examples if item["finding"] == finding
                and item["sign"] == sign and (item["prior_bboxes"] or item["current_bboxes"])
            })
    return dict(
        labels=len(examples), patients=len({item["patient"] for item in examples}),
        pairs=len({item["pair_id"] for item in examples}),
        pair_findings=len({(item["pair_id"], item["finding"]) for item in examples}),
        per_source=dict(Counter(item["source"] for item in examples)),
        per_progression=dict(raw_classes), current_box_labels_by_progression=dict(current_classes),
        label_specific_current_box_rows=sum(current_classes.values()),
        all_box_current_rows=sum(bool(row["current_bboxes"]) for row in all_boxes),
        linked_boxes={side: sum(len(item[side]) for item in examples)
                      for side in ("prior_bboxes", "current_bboxes")},
        per_finding=findings, coordinate_ranges=geometry, inference_ready=False,
        blockers=[
            "Parent images are not distributed with the annotations.",
            "The release does not specify the per-image box-coordinate transform.",
            "Prog-JEPA checkpoints and per-case outputs have not been located.",
            "Current few-shot trained weights must be supplied from the training run.",
        ],
    )


def audit_gold(gold, output, seed=42, groups=5):
    import pyarrow.parquet as pq

    gold, output = Path(gold), Path(output)
    if output.exists():
        raise FileExistsError(f"Use a new audit directory; refusing to overwrite {output}")
    provenance = json.loads((gold / "provenance.json").read_text(encoding="utf-8"))
    if provenance["repository"] != REPOSITORY or provenance["revision"] != REVISION:
        raise ValueError("Unexpected release; audit the pinned CheXTemporal revision")
    if set(provenance["files"]) != set(FILES):
        raise ValueError("Incomplete download provenance")
    for name in FILES:
        if file_hash(gold / name) != provenance["files"][name]["sha256"]:
            raise ValueError(f"Downloaded file changed: {name}")
    rows = pq.read_table(gold / "gold_bboxes_by_label.parquet").to_pylist()
    progression = pq.read_table(gold / "gold_progression_pairs.parquet").to_pylist()
    all_boxes = pq.read_table(gold / "gold_bboxes.parquet").to_pylist()
    if Counter(map(row_key, rows)) != Counter(map(row_key, progression)):
        raise ValueError("Per-label boxes do not match progression rows")
    examples = prepare_inventory(rows, seed, groups)
    reversals = [reverse_prior_only_resolved(item) for item in examples
                 if item["progression"] == "Resolved" and item["prior_only"]]
    summary = summarize(examples, all_boxes)
    summary.update(revision=REVISION, seed=seed, patient_folds=groups,
                   reversed_resolved_as_new_rows=len(reversals),
                   reversed_resolved_patients=len({item["patient"] for item in reversals}),
                   inventory_kind="annotation_audit_not_inference_manifest")
    output.mkdir(parents=True)
    with (output / "examples.jsonl").open("x", encoding="utf-8") as stream:
        for item in examples:
            stream.write(json.dumps(item, sort_keys=True) + "\n")
    with (output / "reversed_resolved_as_new.jsonl").open("x", encoding="utf-8") as stream:
        for item in reversals:
            stream.write(json.dumps(item, sort_keys=True) + "\n")
    with (output / "summary.json").open("x", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2, sort_keys=True)
        stream.write("\n")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    download = commands.add_parser("download")
    download.add_argument("--output", type=Path, required=True)
    audit = commands.add_parser("audit")
    audit.add_argument("--gold", type=Path, required=True)
    audit.add_argument("--output", type=Path, required=True)
    audit.add_argument("--seed", type=int, default=42)
    audit.add_argument("--groups", type=int, default=5)
    args = parser.parse_args()
    result = (download_gold(args.output) if args.command == "download"
              else audit_gold(args.gold, args.output, args.seed, args.groups))
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
