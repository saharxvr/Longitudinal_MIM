"""FSDiff on CheXTemporal gold, end to end on a synthetic CheXpert-like fixture (fake backbone and predictors)."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

from evaluation import evaluate_chextemporal as gold
from evaluation import evaluate_few_shot

BOX_A = dict(label="Box1", x1=100, y1=150, x2=200, y2=300)    # New / Worse
BOX_B = dict(label="Box2", x1=400, y1=200, x2=520, y2=350)    # Improved
BOX_C = dict(label="Box3", x1=250, y1=50, x2=300, y2=100)     # Stable


class FakeExtractor:
    device = "cpu"

    def pairs(self, keys, loader):
        for key in keys:
            loader(key)
        count = len(keys)
        return torch.zeros(count, 4, 2), torch.zeros(count, 4, 2), torch.zeros(count, 2), torch.zeros(count, 2)


class CopySupports:
    """Map = mean of the supports' labels (the supports' boxes are where the query's are, so it is an oracle)."""

    uses_support = True

    def __call__(self, query, support=None, labels=None, targets=None):
        mean = targets[0].mean(0, keepdim=True)
        return mean.expand(query[0].shape[0], -1, -1, -1).clone()


class Zero:
    uses_support = False

    def __call__(self, query):
        return torch.zeros(query[0].shape[0], 1, 512, 512)


class FlatSupports:
    """Uses supports but predicts no change."""

    uses_support = True

    def __call__(self, query, support=None, labels=None, targets=None):
        return torch.zeros(query[0].shape[0], 1, 512, 512)


def row(patient, fold, finding, progression, sign, boxes, prior, current, order="original", label=None):
    return dict(source="chexpert", patient=f"chexpert:{patient}", patient_fold=fold, finding=finding,
                progression=progression, sign=sign, current_bboxes=boxes, prior_bboxes=boxes,
                prior_image=prior, current_image=current, pair_id=f"pair{patient}{order}",
                label_id=label or f"{patient}-{finding}-{progression}-{order}", temporal_order=order)


class ChexTemporalEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.root = Path(self.folder.name)
        rng = np.random.default_rng(0)
        located, rows = [], []
        for patient in range(10):
            prior, current = f"patient{patient:05d}/study1/view1_frontal.jpg", f"patient{patient:05d}/study2/view1_frontal.jpg"
            for reference in (prior, current):
                path = self.root / "raw" / reference
                path.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(rng.integers(0, 255, (1024, 1248), dtype=np.uint8)).save(path)
                located.append(dict(source="chexpert", reference=reference, path=str(path), kind="jpg", width=1248,
                                    height=1024))
            for finding in ("pleural effusion", "atelectasis"):
                rows.append(row(patient, patient % 5, finding, "Worse", 1, [BOX_A], prior, current))
                rows.append(row(patient, patient % 5, finding, "Improved", -1, [BOX_B], prior, current))
            rows.append(row(patient, patient % 5, "pleural effusion", "Stable", 0, [BOX_C], prior, current))
        # One reversed Resolved-as-New row: a finding no other patient has, so no supports exist for it.
        reversed_row = row(0, 0, "pneumothorax", "New", 1, [BOX_A], "patient00000/study2/view1_frontal.jpg",
                           "patient00000/study1/view1_frontal.jpg", order="reversed")
        audit = self.root / "audit"
        audit.mkdir()
        (audit / "examples.jsonl").write_text("\n".join(json.dumps(item) for item in rows) + "\n")
        (audit / "reversed_resolved_as_new.jsonl").write_text(json.dumps(reversed_row) + "\n")
        (self.root / "images.jsonl").write_text("\n".join(json.dumps(item) for item in located) + "\n")
        self.audit = audit

    def tearDown(self):
        self.folder.cleanup()

    def test_geometry_round_trip(self):
        self.assertEqual(gold.canvas_shape(2828, 2320), (512, 624))
        self.assertEqual(gold.canvas_shape(2022, 2022), (512, 512))
        canvas = gold.box_mask([BOX_A], (512, 624))
        model = gold.to_model_mask(canvas, 3, True)
        back = gold.to_canvas(model.float(), (512, 624), 3, True) > 0.5
        iou = (back & canvas).sum() / (back | canvas).sum()
        self.assertGreater(iou, 0.95)
        # Images and masks share the model frame: the upright image's bright block lands where its box mask does.
        image = np.zeros((1024, 1248), np.uint8)
        image[300:600, 200:400] = 255  # BOX_A at twice the canvas scale
        frame = gold.to_model_image(image, 3, True)
        overlap = ((frame > 0.5) & model).sum() / model.sum()
        self.assertGreater(float(overlap), 0.95)

    def test_items_manifest_and_scores(self):
        items = gold.build_items(gold.read_examples(self.audit), gold.load_located(self.root / "images.jsonl",
                                                                                  {"chexpert"}))
        self.assertEqual(len(items), 21)  # 10 patients x 2 findings + the reversed pair
        self.assertTrue(all(row["sign"] != 0 for item in items.values() for row in item["rows"]))  # Stable unscored
        manifest = gold.build_manifest(items, n_values=(1, 2), draws=2, control_n=2, seed=0)
        for entry in manifest["entries"]:
            support_items = [key.split(":")[1] for key in entry["support"]]
            self.assertTrue(all(items[key]["fold"] != entry["fold"] for key in support_items))
            self.assertEqual(len({items[key]["patient"] for key in support_items}), entry["n"])
            if entry["control"] == "shuffled_masks":
                self.assertTrue(all(key.startswith("x:") for key in entry["support"]))
        self.assertEqual({entry["control"] for entry in manifest["entries"]},
                         {"none", "wrong_finding", "shuffled_masks"})
        self.assertIn(dict(mission="main", finding="pneumothorax", n=1, fold=0), manifest["unavailable"])
        pair_items = gold.build_pair_items(items)
        self.assertEqual(len(pair_items), 11)  # 10 original pairs (2 findings each) + the reversed pair
        whole = pair_items["pair0original|original|all changes"]
        self.assertEqual(whole["findings"], ["atelectasis", "pleural effusion"])
        self.assertEqual([(row["sign"], len(row["boxes"])) for row in whole["rows"]], [(1, 2), (-1, 2)])
        manifest = gold.build_manifest(items, n_values=(1, 2), draws=2, control_n=2, seed=0, pair_items=pair_items)
        free = [entry for entry in manifest["entries"] if entry["mission"] in gold.HINT_FREE]
        self.assertEqual(len(free), 5 * 2 * 2 * 2)  # folds x n x draws x (any, pair)
        for entry in free:
            chosen = [key.split(":")[1] for key in entry["support"]]
            self.assertTrue(all(pair_items[key]["fold"] != entry["fold"] and pair_items[key]["subset"] == "original"
                                for key in chosen))
        shared = {}
        for entry in free:  # 'any' and 'pair' share each support set
            shared.setdefault((entry["fold"], entry["n"], entry["draw"]), set()).add(tuple(entry["support"]))
        self.assertTrue(all(len(sets) == 1 for sets in shared.values()))
        everything = {**items, **pair_items}
        source = gold.GoldSource(everything)
        records, _ = gold.run(manifest, everything, source, FakeExtractor(),
                              {"copy": CopySupports(), "flat": FlatSupports(), "zero": Zero()},
                              {"copy": 0.2, "flat": 0.2, "zero": 0.2}, gold.RowScorer(0))
        summary = gold.report(records, {"copy": CopySupports(), "flat": FlatSupports(), "zero": Zero()}, (1, 2), 2,
                              "copy", 2, 50, 0, compare=[("copy", "flat"), ("zero", "zero")])
        compared = summary["compare"]
        self.assertGreater(compared["copy - flat|pair|n2"]["region_f1"]["difference"], 0.99)
        self.assertEqual(compared["zero - zero|main|n0"]["region_f1"]["difference"], 0.0)
        self.assertNotIn("zero - zero|main|n1", compared)
        main = summary["tables"]["original|main"]
        self.assertGreater(main["copy|n1"]["pixel_auroc"]["mean"], 0.98)  # supports' boxes = query's boxes
        self.assertEqual(main["copy|n1"]["pointing_accuracy"]["mean"], 1.0)
        self.assertAlmostEqual(main["zero|n0"]["pixel_auroc"]["mean"], 0.5)
        self.assertAlmostEqual(main["zero|n0"]["pointing_accuracy"]["mean"], main["random_pointing"]["mean"])
        self.assertEqual(main["copy|n1"]["pixel_auroc"]["rows"], 40)  # 10 patients x 2 findings x (+, -)
        self.assertEqual(summary["tables"]["original|+"]["copy|n1"]["pixel_auroc"]["rows"], 20)
        self.assertEqual(summary["tables"]["reversed|main"]["zero|n0"]["pixel_auroc"]["rows"], 1)
        self.assertGreater(summary["paired"]["copy|n2 - zero"]["pixel_auroc"]["difference"], 0.4)
        self.assertIn("copy|shuffled_masks", summary["controls"])
        # Our region F1 at the fixed threshold: the oracle finds every box and nothing else, the zero map nothing.
        self.assertGreater(main["copy|n1"]["region_f1"]["mean"], 0.99)
        self.assertEqual(main["zero|n0"]["region_f1"]["mean"], 0.0)
        self.assertGreater(summary["paired"]["copy|n2 - zero"]["region_f1"]["difference"], 0.99)
        self.assertIn("ci95", summary["paired"]["copy|n2 - zero"]["region_f1"])
        reference = gold.box_mask([BOX_A, BOX_B], (512, 624))
        evidence = gold.box_mask([BOX_A], (512, 624)).astype(np.float32)
        self.assertEqual(gold.region_counts(evidence, reference, 0.5)[0], [1, 2, 1, 1])  # F1 = 2 / 3
        # Hint-free missions: rows of every finding ('any'), whole pairs per direction ('pair').
        tables = summary["tables"]
        self.assertEqual(tables["original|any"]["copy|n1"]["pixel_auroc"]["rows"], 40)
        self.assertEqual(tables["original|pair"]["copy|n1"]["pixel_auroc"]["rows"], 20)  # 10 pairs x (+, -)
        self.assertEqual(tables["reversed|pair"]["zero|n0"]["pixel_auroc"]["rows"], 1)
        self.assertGreater(tables["original|pair"]["copy|n1"]["region_f1"]["mean"], 0.99)
        self.assertEqual(tables["original|any"]["zero|n0"], tables["original|main"]["zero|n0"])  # same map
        self.assertGreater(summary["paired"]["copy|n2 - zero [pair]"]["region_f1"]["difference"], 0.99)
        self.assertIn("copy|n2: main - any", summary["paired"])
        by_finding = summary["breakdown_any"]["copy|n1"]["finding"]
        self.assertEqual(set(by_finding), {"atelectasis", "pleural effusion"})  # original order only
        self.assertIn("ci95", by_finding["atelectasis"]["region_f1"])
        self.assertIn("zero|n0", summary["breakdown_any"])

    def test_main_writes_reports_and_panels(self):
        predictors = {"copy": CopySupports(), "zero": Zero()}
        output, panels = self.root / "out", self.root / "panels"
        with patch.object(gold, "evaluate_few_shot_specs", return_value=({}, dict(rotation_k=3, flip_horizontal=True),
                                                                         {})), \
                patch.object(evaluate_few_shot, "make_extractor", return_value=FakeExtractor()), \
                patch.object(evaluate_few_shot, "predictors_for", return_value=(predictors, {})):
            gold.main(["--audit", str(self.audit), "--images", str(self.root / "images.jsonl"), "--heads", "x=y:z",
                       "--output", str(output), "--n_values", "1", "2", "--draws", "2", "--control_n", "2",
                       "--primary_n", "2", "--bootstrap", "20", "--workers", "0", "--panels", "3", "--panels_dir",
                       str(panels), "--device", "cpu"])
        summary = json.loads((output / "summary.json").read_text())
        self.assertEqual(summary["meta"]["rows_reversed"], 1)
        index = (output / "index.md").read_text()
        self.assertIn("## Original order, mission: the finding, both directions", index)
        self.assertIn("## Paired differences", index)
        self.assertIn("region F1", index)
        self.assertIn("mission: all changes (hint-free, ICU-like)", index)
        self.assertTrue((output / "by_n.png").is_file())
        self.assertEqual(len(list(panels.glob("*.png"))), 3)
        # Only some missions: the same support draws, so the same scores.
        with patch.object(gold, "evaluate_few_shot_specs", return_value=({}, dict(rotation_k=3, flip_horizontal=True),
                                                                         {})), \
                patch.object(evaluate_few_shot, "make_extractor", return_value=FakeExtractor()), \
                patch.object(evaluate_few_shot, "predictors_for", return_value=(predictors, {})):
            gold.main(["--audit", str(self.audit), "--images", str(self.root / "images.jsonl"), "--heads", "x=y:z",
                       "--output", str(self.root / "only_any"), "--n_values", "1", "2", "--draws", "2",
                       "--control_n", "2", "--primary_n", "2", "--bootstrap", "20", "--workers", "0", "--device",
                       "cpu", "--missions", "any", "pair", "--compare", "copy", "zero"])
        subset = json.loads((self.root / "only_any" / "summary.json").read_text())["results"]
        self.assertIn("copy - zero|pair|n1", subset["compare"])
        self.assertIn("## Head comparisons", (self.root / "only_any" / "index.md").read_text())
        self.assertEqual(subset["tables"]["original|any"], summary["results"]["tables"]["original|any"])
        self.assertEqual(subset["breakdown_any"], summary["results"]["breakdown_any"])
        self.assertEqual(subset["tables"]["original|main"], {})  # not run
        self.assertIn("hint-free: examples of every finding", (self.root / "only_any" / "index.md").read_text())
        with self.assertRaises(SystemExit):  # panels would show X-rays: never inside the repository
            gold.main(["--audit", str(self.audit), "--images", "x", "--heads", "x=y:z", "--output",
                       str(self.root / "out2"), "--panels", "2", "--panels_dir", str(Path(gold.__file__).parent)])
        # Best panels: a short run of the both-directions task rebuilds the full run's example set 0, then redraws
        # the best rows only; panels.json gives every map's F1 and pixel Dice.
        items = gold.build_items(gold.read_examples(self.audit), gold.load_located(self.root / "images.jsonl",
                                                                                  {"chexpert"}))
        full = gold.build_manifest(items, n_values=(1, 2), draws=2, control_n=2, seed=20261217)["entries"]
        short = gold.build_manifest(items, n_values=(2,), draws=1, control_n=0, seed=20261217)["entries"]
        self.assertEqual([entry for entry in short if entry["mission"] == "main"],
                         [entry for entry in full if entry["mission"] == "main" and entry["n"] == 2
                          and entry["draw"] == 0 and entry["control"] == "none"])
        best = self.root / "panels_best"
        with patch.object(gold, "evaluate_few_shot_specs", return_value=({}, dict(rotation_k=3, flip_horizontal=True),
                                                                         {})), \
                patch.object(evaluate_few_shot, "make_extractor", return_value=FakeExtractor()), \
                patch.object(evaluate_few_shot, "predictors_for", return_value=(predictors, {})):
            gold.main(["--audit", str(self.audit), "--images", str(self.root / "images.jsonl"), "--heads", "x=y:z",
                       "--output", str(self.root / "best_out"), "--n_values", "2", "--draws", "1", "--control_n", "0",
                       "--primary", "copy", "--primary_n", "2", "--bootstrap", "20", "--workers", "0", "--missions",
                       "main", "--panels", "3", "--panels_pick", "best", "--panels_dir", str(best), "--device", "cpu"])
        written = json.loads((best / "panels.json").read_text())
        self.assertEqual(len(written), 3)
        self.assertEqual(sorted(entry["file"] for entry in written), sorted(path.name for path in best.glob("*.png")))
        self.assertEqual({(score["name"], score["n"]) for score in written[0]["maps"]}, {("copy", 2), ("zero", 0)})
        self.assertTrue(all(0 <= score["dice"] <= 1 for entry in written for score in entry["maps"]))
        self.assertEqual(len({(entry["finding"], entry["progression"]) for entry in written}), 3)  # one per group first

    def test_best_panel_rows_ranks_within_groups(self):
        def record(row, finding, progression, regions, pixels, **changes):
            return dict(dict(predictor="a", mission="main", control="none", n=4, draw=0, subset="original", row=row,
                             finding=finding, progression=progression, region_terms=regions, pixel_terms=pixels),
                        **changes)

        records = [record("r1", "effusion", "New", [1, 1, 0, 0], [0, 10, 10]),  # F1 0
                   record("r2", "effusion", "New", [1, 1, 1, 1], [5, 10, 10]),  # F1 1, Dice 0.5
                   record("r3", "effusion", "New", [1, 1, 1, 1], [9, 10, 10]),  # F1 1, Dice 0.9
                   record("r4", "pneumonia", "Worse", [2, 1, 1, 1], [1, 10, 10]),  # F1 2/3
                   record("r5", "pneumonia", "Worse", [1, 1, 1, 1], [9, 10, 10], n=2),  # other n: ignored
                   record("r6", "pneumonia", "Worse", [1, 1, 1, 1], [9, 10, 10], draw=1)]  # other draw: ignored
        self.assertEqual(gold.best_panel_rows(records, "a", 4, 3), ["r3", "r4", "r2"])
        self.assertEqual(gold.best_panel_rows(records, "a", 4, 1), ["r3"])


if __name__ == "__main__":
    unittest.main()
