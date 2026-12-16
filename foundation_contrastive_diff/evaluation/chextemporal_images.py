"""Find the CheXTemporal gold images on disk and test the box coordinate frame (CPU only).

The gold tables give image references and box corners, not the images or the canvas the boxes were drawn on. This
tool maps every referenced image to a local file, reads its native size, and scores candidate box frames:

    native      box corners are native pixels
    short512    the image was resized so its shorter side is 512 px (aspect kept) before annotation
    short1024   ... shorter side 1024 px (the size the paper describes)

For the right frame no box leaves the image and boxes reach close to the image border (effusions, lung bases);
a too-large canvas squeezes every box into the top-left part of the image. Overlays draw each frame's boxes in its
own colour on sample pairs for a check by eye. Overlays contain source X-rays: they are written outside the
repository only and must not be committed or shared (CheXpert / MIMIC-CXR data use agreements).

    python -m evaluation.chextemporal_images --audit AUDIT --output WORK \
        --chexpert_jpg "<CheXpert-v1.0 batch 3 (train 2)>" --chexpert_nii <Chexpert/train/images> \
        [--mimic_jpg <mimic-cxr-jpg/2.1.0/files>] [--rexgradient <root>] [--overlays 8]
    python -m evaluation.chextemporal_images --audit AUDIT --output WORK --mimic_urls   # PhysioNet download list

AUDIT is the folder written by `prepare_chextemporal audit` (examples.jsonl, reversed_resolved_as_new.jsonl).
Writes images.jsonl (reference -> file, kind, native width / height), missing.jsonl, geometry.json, index.md.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath

import numpy as np

FRAMES = {"native": None, "short512": 512, "short1024": 1024}
FRAME_COLOURS = {"native": "#4c9be8", "short512": "#2fd12f", "short1024": "#ff9f1a"}
MIMIC_JPG_URL = "https://physionet.org/files/mimic-cxr-jpg/2.1.0/files"
REPOSITORY_ROOT = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------- examples and references
def read_examples(audit):
    """Original-order examples plus the reversed prior-only Resolved ones (same images, so the same references)."""
    audit = Path(audit)
    rows = []
    for name in ("examples.jsonl", "reversed_resolved_as_new.jsonl"):
        path = audit / name
        if path.is_file():
            rows += [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        raise FileNotFoundError(f"No examples in {audit}; run `python -m evaluation.prepare_chextemporal audit` first")
    return rows


def references(rows):
    """{(source, reference)} of every image a row uses."""
    return sorted({(row["source"], row[key]) for row in rows for key in ("prior_image", "current_image")})


def mimic_relative(reference):
    """Gold 'patient<subject>/study<study>/<dicom>.jpg' -> MIMIC-CXR-JPG 'p<NN>/p<subject>/s<study>/<dicom>.jpg'."""
    patient, study, name = PurePosixPath(reference).parts
    if not (patient.startswith("patient") and study.startswith("study")):
        raise ValueError(f"Unexpected MIMIC reference {reference}")
    subject = patient.removeprefix("patient")
    return PurePosixPath(f"p{subject[:2]}", f"p{subject}", f"s{study.removeprefix('study')}", name)


def candidates(source, reference, roots):
    """(path, kind) candidates in order of preference: raw files first, then lossless converted copies."""
    found = []
    if source == "chexpert":
        found += [(Path(root) / reference, "jpg") for root in roots.get("chexpert_jpg", ())]
        found += [(Path(root) / str(PurePosixPath(reference).with_suffix(".nii.gz")), "nii_transposed")
                  for root in roots.get("chexpert_nii", ())]
    elif source == "mimic":
        found += [(Path(root) / str(mimic_relative(reference)), "jpg") for root in roots.get("mimic_jpg", ())]
    elif source == "rexgradient":
        for root in roots.get("rexgradient", ()):
            found += [(Path(root) / reference, "png"), (Path(root) / "deid_png" / reference, "png")]
    return found


def native_size(path, kind):
    """(width, height) from the file header, without decoding the pixels."""
    if kind == "nii_transposed":  # saved as np.array(image).T: array axes (width, height)
        import nibabel as nib

        shape = nib.load(str(path)).shape
        return int(shape[0]), int(shape[1])
    from PIL import Image

    with Image.open(path) as image:
        return image.size


def load_pixels(path, kind):
    """Grey uint8 [height, width] in the orientation of the source image."""
    if kind == "nii_transposed":
        import nibabel as nib

        array = np.asarray(nib.load(str(path)).dataobj)
        return np.ascontiguousarray(array.squeeze().T).astype(np.uint8)
    from PIL import Image

    with Image.open(path) as image:
        return np.asarray(image.convert("L"))


def locate(rows, roots):
    located, missing = {}, []
    for source, reference in references(rows):
        for path, kind in candidates(source, reference, roots):
            if path.is_file():
                width, height = native_size(path, kind)
                located[(source, reference)] = dict(source=source, reference=reference, path=str(path), kind=kind,
                                                    width=width, height=height)
                break
        else:
            missing.append(dict(source=source, reference=reference))
    return located, missing


def verify_converted(rows, roots, count=5):
    """Converted copies against the raw JPGs where both exist: identical size and pixels expected."""
    checks = []
    for source, reference in references(rows):
        if source != "chexpert" or len(checks) >= count:
            continue
        options = [(path, kind) for path, kind in candidates(source, reference, roots) if path.is_file()]
        raw = next((item for item in options if item[1] == "jpg"), None)
        copy = next((item for item in options if item[1] == "nii_transposed"), None)
        if raw and copy:
            first, second = load_pixels(*raw), load_pixels(*copy)
            same_shape = first.shape == second.shape
            difference = (int(np.abs(first.astype(int) - second.astype(int)).max()) if same_shape else None)
            checks.append(dict(reference=reference, raw_shape=list(first.shape), converted_shape=list(second.shape),
                               max_abs_difference=difference))
    return checks


# ---------------------------------------------------------------------------- box frames
def box_scale(frame, width, height):
    """Native pixels per annotation unit for a frame."""
    side = FRAMES[frame]
    return 1.0 if side is None else min(width, height) / side


def frame_statistics(rows, located):
    """Per source and frame, over every box on an available image: share of boxes leaving the image, and how far
    the boxes reach (max of x2 / width and y2 / height, min of x1 / width and y1 / height)."""
    values = defaultdict(lambda: defaultdict(list))
    seen = set()
    for row in rows:
        for side, key in (("prior_bboxes", "prior_image"), ("current_bboxes", "current_image")):
            image = located.get((row["source"], row[key]))
            if image is None:
                continue
            for box in row[side]:
                identity = (row["source"], row[key], box["label"], box["x1"], box["y1"], box["x2"], box["y2"])
                if identity in seen:  # a box repeated on several label rows counts once
                    continue
                seen.add(identity)
                for frame in FRAMES:
                    scale = box_scale(frame, image["width"], image["height"])
                    values[(row["source"], frame)]["x1"].append(box["x1"] * scale / image["width"])
                    values[(row["source"], frame)]["y1"].append(box["y1"] * scale / image["height"])
                    values[(row["source"], frame)]["x2"].append(box["x2"] * scale / image["width"])
                    values[(row["source"], frame)]["y2"].append(box["y2"] * scale / image["height"])
    stats = {}
    for (source, frame), axes in values.items():
        x2, y2 = np.array(axes["x2"]), np.array(axes["y2"])
        stats.setdefault(source, {})[frame] = dict(
            boxes=int(x2.size), outside_share=float(((x2 > 1.0001) | (y2 > 1.0001)).mean()),
            reach_x=float(x2.max()), reach_y=float(y2.max()),
            start_x=float(np.min(axes["x1"])), start_y=float(np.min(axes["y1"])),
            median_centre_x=float(np.median((np.array(axes["x1"]) + x2) / 2)),
            median_centre_y=float(np.median((np.array(axes["y1"]) + y2) / 2)))
    for source, by_frame in stats.items():
        inside = [frame for frame, row in by_frame.items() if row["outside_share"] == 0]
        by_frame["suggested"] = (max(inside, key=lambda frame: max(by_frame[frame]["reach_x"],
                                                                    by_frame[frame]["reach_y"]))
                                 if inside else None)
    return stats


def sizes_summary(located):
    by_source = defaultdict(Counter)
    for image in located.values():
        by_source[image["source"]][f"{image['width']}x{image['height']}"] += 1
    return {source: dict(counter.most_common(8)) for source, counter in by_source.items()}


# ---------------------------------------------------------------------------- overlays
def overlay_rows(rows, located, per_source, seed=0):
    """Examples with boxes on both available images, spread over findings and progressions."""
    rng = np.random.default_rng(seed)
    chosen = []
    for source in sorted({row["source"] for row in rows}):
        pool = [row for row in rows if row["source"] == source and row["temporal_order"] == "original"
                and row["current_bboxes"] and (source, row["current_image"]) in located
                and (source, row["prior_image"]) in located]
        by_group = defaultdict(list)
        for row in pool:
            by_group[(row["finding"], row["progression"])].append(row)
        groups = sorted(by_group)
        rng.shuffle(groups)
        picked = []
        while len(picked) < per_source and any(by_group.values()):
            for group in groups:
                if by_group[group] and len(picked) < per_source:
                    picked.append(by_group[group].pop(int(rng.integers(len(by_group[group])))))
        chosen += picked
    return chosen


def write_overlays(chosen, located, folder, display_height=640):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch, Rectangle

    folder.mkdir(parents=True, exist_ok=True)
    written = []
    for index, row in enumerate(chosen, 1):
        figure, axes = plt.subplots(1, 2, figsize=(11, 6.2))
        for axis, (side, key, title) in zip(axes, (("prior_bboxes", "prior_image", "prior"),
                                                    ("current_bboxes", "current_image", "current"))):
            image = located[(row["source"], row[key])]
            pixels = load_pixels(Path(image["path"]), image["kind"])
            step = max(1, int(round(pixels.shape[0] / display_height)))
            axis.imshow(pixels[::step, ::step], cmap="gray", extent=(0, image["width"], image["height"], 0))
            for frame, colour in FRAME_COLOURS.items():
                scale = box_scale(frame, image["width"], image["height"])
                for box in row[side]:
                    axis.add_patch(Rectangle((box["x1"] * scale, box["y1"] * scale),
                                             (box["x2"] - box["x1"]) * scale, (box["y2"] - box["y1"]) * scale,
                                             fill=False, edgecolor=colour, linewidth=1.6))
            axis.set_xlim(0, image["width"])
            axis.set_ylim(image["height"], 0)
            axis.set_title(f"{title}: {len(row[side])} box(es), {image['width']}x{image['height']} {image['kind']}",
                           fontsize=9)
            axis.axis("off")
        figure.suptitle(f"{row['source']} | {row['finding']} | {row['progression']} | label {row['label_id']}",
                        fontsize=10)
        figure.legend(handles=[Patch(edgecolor=colour, fill=False, label=frame)
                               for frame, colour in FRAME_COLOURS.items()], loc="lower center", ncol=3, fontsize=9)
        figure.tight_layout(rect=(0, 0.05, 1, 0.95))
        path = folder / f"{index:02d}_{row['source']}_{row['finding'].replace(' ', '-')}_{row['progression']}.png"
        figure.savefig(path, dpi=90)
        plt.close(figure)
        written.append(path.name)
    return written


def inside_repository(path):
    try:
        Path(path).resolve().relative_to(REPOSITORY_ROOT)
        return True
    except ValueError:
        return False


# ---------------------------------------------------------------------------- outputs
def write_index(report, output):
    lines = ["# CheXTemporal images and box frame", "",
             f"Examples: {report['examples']} label rows ({report['reversed']} reversed Resolved-as-New), "
             f"{report['images']} referenced images.", "",
             "| source | images | found | missing | found by kind |", "|---|---|---|---|---|"]
    for source, row in report["coverage"].items():
        kinds = ", ".join(f"{kind} {count}" for kind, count in row["kinds"].items())
        lines.append(f"| {source} | {row['images']} | {row['found']} | {row['missing']} | {kinds or '-'} |")
    lines += ["", "Label rows whose two images are both found: " + ", ".join(
        f"{source} {count}" for source, count in report["rows_with_images"].items()), "",
              "## Box frame", "",
              "Per frame: share of boxes leaving the image (must be 0), and how far boxes reach (max x2 / width and "
              "y2 / height; the right frame reaches close to 1) and where they start (min x1 / width, y1 / height).",
              "", "| source | frame | boxes | outside | reach x / y | start x / y | median centre x / y |",
              "|---|---|---|---|---|---|---|"]
    for source, by_frame in report["frames"].items():
        for frame in FRAMES:
            row = by_frame.get(frame)
            if row:
                lines.append(f"| {source} | {frame} | {row['boxes']} | {100 * row['outside_share']:.1f}% | "
                             f"{row['reach_x']:.2f} / {row['reach_y']:.2f} | {row['start_x']:.2f} / "
                             f"{row['start_y']:.2f} | {row['median_centre_x']:.2f} / {row['median_centre_y']:.2f} |")
        lines.append(f"| {source} | **suggested** | | | {by_frame.get('suggested') or 'none fits'} | | |")
    lines += ["", "Native sizes (most common): " + "; ".join(
        f"{source}: " + ", ".join(f"{size} x{count}" for size, count in sizes.items())
        for source, sizes in report["sizes"].items())]
    if report["converted_check"]:
        lines += ["", "Converted copies vs raw JPG: " + "; ".join(
            f"{item['reference']} {item['raw_shape']} vs {item['converted_shape']}, max |diff| "
            f"{item['max_abs_difference']}" for item in report["converted_check"])]
    if report.get("overlays"):
        lines += ["", f"Overlays (source X-rays, do not commit or share): {report['overlay_folder']}"]
    (output / "index.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--audit", required=True, help="prepare_chextemporal audit folder")
    parser.add_argument("--output", required=True, help="Work folder outside the repository")
    parser.add_argument("--chexpert_jpg", nargs="*", default=[], help="Roots with patient*/study*/view*.jpg")
    parser.add_argument("--chexpert_nii", nargs="*", default=[],
                        help="Roots with patient*/study*/view*.nii.gz saved as the transposed JPG array")
    parser.add_argument("--mimic_jpg", nargs="*", default=[], help="MIMIC-CXR-JPG 'files' roots (pNN/p*/s*/*.jpg)")
    parser.add_argument("--rexgradient", nargs="*", default=[])
    parser.add_argument("--overlays", type=int, default=8, help="Sample pairs per source drawn with every frame")
    parser.add_argument("--verify", type=int, default=5, help="Converted CheXpert copies compared with raw JPGs")
    parser.add_argument("--mimic_urls", action="store_true",
                        help="Only write mimic_urls.txt (PhysioNet MIMIC-CXR-JPG 2.1.0 URLs of the gold images)")
    args = parser.parse_args(argv)
    output = Path(args.output)
    if inside_repository(output):
        raise ValueError("Write the work folder outside the repository: it holds image paths and overlays")
    output.mkdir(parents=True, exist_ok=True)
    rows = read_examples(args.audit)
    if args.mimic_urls:
        urls = sorted({f"{MIMIC_JPG_URL}/{mimic_relative(reference)}" for source, reference in references(rows)
                       if source == "mimic"})
        (output / "mimic_urls.txt").write_text("\n".join(urls) + "\n", encoding="utf-8")
        print(f"{len(urls)} MIMIC-CXR-JPG URLs: {output / 'mimic_urls.txt'}")
        return 0
    roots = dict(chexpert_jpg=args.chexpert_jpg, chexpert_nii=args.chexpert_nii, mimic_jpg=args.mimic_jpg,
                 rexgradient=args.rexgradient)
    located, missing = locate(rows, roots)
    coverage = {}
    for source, reference in references(rows):
        row = coverage.setdefault(source, dict(images=0, found=0, missing=0, kinds=Counter()))
        row["images"] += 1
        image = located.get((source, reference))
        row["found" if image else "missing"] += 1
        if image:
            row["kinds"][image["kind"]] += 1
    rows_with_images = Counter(row["source"] for row in rows if (row["source"], row["prior_image"]) in located
                               and (row["source"], row["current_image"]) in located)
    report = dict(examples=len(rows), reversed=sum(row["temporal_order"] == "reversed" for row in rows),
                  images=len(references(rows)),
                  coverage={source: dict(row, kinds=dict(row["kinds"])) for source, row in coverage.items()},
                  rows_with_images=dict(rows_with_images), frames=frame_statistics(rows, located),
                  sizes=sizes_summary(located), converted_check=verify_converted(rows, roots, args.verify))
    if args.overlays:
        folder = output / "overlays"
        report["overlays"] = write_overlays(overlay_rows(rows, located, args.overlays), located, folder)
        report["overlay_folder"] = str(folder)
    with (output / "images.jsonl").open("w", encoding="utf-8") as stream:
        for image in located.values():
            stream.write(json.dumps(image, sort_keys=True) + "\n")
    with (output / "missing.jsonl").open("w", encoding="utf-8") as stream:
        for item in missing:
            stream.write(json.dumps(item, sort_keys=True) + "\n")
    (output / "geometry.json").write_text(json.dumps(report, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(write_index(report, output))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
