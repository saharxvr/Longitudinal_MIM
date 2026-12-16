"""Image locating and box-frame checks for CheXTemporal gold, on a synthetic folder layout."""

import json
import tempfile
import unittest
from pathlib import Path

import nibabel as nib
import numpy as np
from PIL import Image

from evaluation import chextemporal_images as images


def row(source, prior, current, boxes, label="a", order="original"):
    return dict(source=source, prior_image=prior, current_image=current, prior_bboxes=boxes, current_bboxes=boxes,
                finding="pleural effusion", progression="Worse", label_id=label, temporal_order=order)


class ChexTemporalImageTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.root = Path(self.folder.name)
        rng = np.random.default_rng(0)
        # A 1248 x 1024 image annotated on its 624 x 512 copy (shorter side 512): boxes reach (623, 511).
        self.pixels = rng.integers(0, 255, (1024, 1248), dtype=np.uint8)
        for name, raw in (("patient21600/study1/view1_frontal", True), ("patient21600/study2/view1_frontal", True),
                          ("patient00100/study1/view1_frontal", False), ("patient00100/study2/view1_frontal", False)):
            if raw:
                path = self.root / "raw" / f"{name}.jpg"
                path.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(self.pixels).save(path, quality=100)
            copy = self.root / "nii" / f"{name}.nii.gz"
            copy.parent.mkdir(parents=True, exist_ok=True)
            decoded = (np.asarray(Image.open(self.root / "raw" / f"{name}.jpg").convert("L")) if raw else self.pixels)
            nib.save(nib.Nifti1Image(decoded.T.astype(np.uint8), np.eye(4)), str(copy))
        audit = self.root / "audit"
        audit.mkdir()
        boxes = [dict(label="Box1", x1=400, y1=300, x2=623, y2=511), dict(label="Box2", x1=10, y1=20, x2=100, y2=200)]
        rows = [row("chexpert", "patient21600/study1/view1_frontal.jpg", "patient21600/study2/view1_frontal.jpg",
                    boxes, "a"),
                row("chexpert", "patient00100/study1/view1_frontal.jpg", "patient00100/study2/view1_frontal.jpg",
                    boxes, "b"),
                row("mimic", "patient11262894/study54581351/x.jpg", "patient11262894/study55000000/y.jpg", boxes, "c")]
        (audit / "examples.jsonl").write_text("\n".join(json.dumps(item) for item in rows) + "\n", encoding="utf-8")
        self.audit, self.work = audit, self.root / "work"

    def tearDown(self):
        self.folder.cleanup()

    def test_locate_frames_converted_copies_and_overlays(self):
        images.main(["--audit", str(self.audit), "--output", str(self.work), "--chexpert_jpg", str(self.root / "raw"),
                     "--chexpert_nii", str(self.root / "nii"), "--overlays", "2"])
        report = json.loads((self.work / "geometry.json").read_text())
        self.assertEqual(report["coverage"]["chexpert"], dict(images=4, found=4, missing=0,
                                                              kinds={"jpg": 2, "nii_transposed": 2}))
        self.assertEqual(report["coverage"]["mimic"]["missing"], 2)
        self.assertEqual(report["rows_with_images"], {"chexpert": 2})
        located = [json.loads(line) for line in (self.work / "images.jsonl").read_text().splitlines()]
        self.assertTrue(all((item["width"], item["height"]) == (1248, 1024) for item in located))
        # The transposed copies decode to the raw pixels.
        self.assertEqual(report["converted_check"][0]["max_abs_difference"], 0)
        self.assertEqual(report["converted_check"][0]["raw_shape"], [1024, 1248])
        frames = report["frames"]["chexpert"]
        self.assertEqual(frames["suggested"], "short512")
        self.assertAlmostEqual(frames["short512"]["reach_x"], 623 * 2 / 1248)
        self.assertEqual(frames["short512"]["outside_share"], 0.0)
        self.assertLess(frames["native"]["reach_x"], 0.51)  # a too-large canvas squeezes the boxes
        self.assertEqual(len(report["overlays"]), 2)
        self.assertTrue(all((self.work / "overlays" / name).is_file() for name in report["overlays"]))
        self.assertIn("**suggested** | | | short512", (self.work / "index.md").read_text())

    def test_mimic_layout_urls_and_work_folder_outside_the_repository(self):
        self.assertEqual(str(images.mimic_relative("patient11262894/study54581351/x.jpg")),
                         "p11/p11262894/s54581351/x.jpg")
        images.main(["--audit", str(self.audit), "--output", str(self.work), "--mimic_urls"])
        urls = (self.work / "mimic_urls.txt").read_text().split()
        self.assertEqual(urls[0], f"{images.MIMIC_JPG_URL}/p11/p11262894/s54581351/x.jpg")
        self.assertEqual(len(urls), 2)
        with self.assertRaises(ValueError):
            images.main(["--audit", str(self.audit), "--output", str(images.REPOSITORY_ROOT / "chextemporal_work")])


if __name__ == "__main__":
    unittest.main()
