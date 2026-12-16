"""Checks for annotation identity, temporal frames and safe gold preparation."""

import copy
import hashlib
import unittest

from evaluation.prepare_chextemporal import (
    prepare_inventory, reverse_prior_only_resolved, summarize, verify_content,
)


def example(progression="Worse", patient="1", source="mimic"):
    box = dict(label="Box1", x1=2, y1=3, x2=8, y2=9)
    return dict(
        dataset=source, patient_id=patient, study_id_prev="10", study_id_curr="11",
        img_path_prev=f"patient{patient}/study10/prior.jpg",
        img_path_curr=f"patient{patient}/study11/current.jpg",
        disease_name="pleural effusion", progression=progression,
        box_ids=["Box1"], prior_bboxes=[box.copy()], current_bboxes=[box.copy()],
    )


class GoldPreparationTests(unittest.TestCase):
    def test_multifocal_labels_keep_their_own_boxes_and_signs(self):
        positive, negative = example(), example("Improved")
        negative["box_ids"] = ["Box2"]
        for side in ("prior_bboxes", "current_bboxes"):
            negative[side][0]["label"] = "Box2"
        result = prepare_inventory([positive, negative])
        self.assertEqual(len(result), 2)
        self.assertEqual(len({item["pair_id"] for item in result}), 1)
        self.assertEqual({item["sign"] for item in result}, {-1, 1})
        self.assertEqual({item["box_ids"][0] for item in result}, {"Box1", "Box2"})
        self.assertTrue(all(not item["inference_ready"] for item in result))

    def test_resolved_prior_only_is_not_transferred_to_current(self):
        row = example("Resolved")
        row["current_bboxes"] = []
        result = prepare_inventory([row])[0]
        self.assertEqual(result["sign"], -1)
        self.assertTrue(result["prior_only"])
        self.assertFalse(result["current_box_candidate"])
        self.assertEqual(result["current_bboxes"], [])
        self.assertEqual(result["prior_bboxes"], row["prior_bboxes"])

    def test_reversal_turns_disappearance_into_current_frame_appearance(self):
        row = example("Resolved")
        row["current_bboxes"] = []
        original = prepare_inventory([row])[0]
        before = copy.deepcopy(original)
        reversed_item = reverse_prior_only_resolved(original)
        self.assertEqual(original, before)
        self.assertEqual(reversed_item["progression"], "New")
        self.assertEqual(reversed_item["sign"], 1)
        self.assertEqual(reversed_item["current_image"], original["prior_image"])
        self.assertEqual(reversed_item["prior_image"], original["current_image"])
        self.assertEqual(reversed_item["current_study"], original["prior_study"])
        self.assertEqual(reversed_item["prior_study"], original["current_study"])
        self.assertEqual(reversed_item["current_bboxes"], original["prior_bboxes"])
        self.assertEqual(reversed_item["prior_bboxes"], [])
        self.assertTrue(reversed_item["current_box_candidate"])
        self.assertFalse(reversed_item["prior_only"])
        self.assertFalse(reversed_item["inference_ready"])
        self.assertEqual(reversed_item["patient_fold"], original["patient_fold"])
        self.assertEqual(reversed_item["patient"], original["patient"])
        self.assertEqual(reversed_item["original_label_id"], original["label_id"])
        self.assertEqual(reversed_item["original_pair_id"], original["pair_id"])
        self.assertNotEqual(reversed_item["label_id"], original["label_id"])
        self.assertNotEqual(reversed_item["pair_id"], original["pair_id"])
        reversed_item["current_bboxes"][0]["x1"] = 0
        self.assertEqual(original, before)

    def test_reversal_rejects_other_labels_and_unsupported_temporal_frames(self):
        for progression in ("New", "Stable", "Improved", "Worse", "Resolved"):
            item = prepare_inventory([example(progression)])[0]
            with self.assertRaisesRegex(ValueError, "prior-only Resolved"):
                reverse_prior_only_resolved(item)
        row = example("Resolved")
        row["current_bboxes"] = []
        reversed_item = reverse_prior_only_resolved(prepare_inventory([row])[0])
        with self.assertRaises(ValueError):
            reverse_prior_only_resolved(reversed_item)

    def test_patient_folds_are_shared_across_findings_and_timepoints(self):
        rows = [example(patient=str(patient)) for patient in range(10)]
        other = example("New")
        other.update(patient_id="1", disease_name="atelectasis", study_id_curr="12")
        other["img_path_curr"] = "patient1/study12/current.jpg"
        rows.append(other)
        first = prepare_inventory(rows)
        self.assertEqual(first, prepare_inventory(list(reversed(rows))))
        self.assertEqual(len({item["patient_fold"] for item in first if item["patient"] == "mimic:1"}), 1)
        namespaced = prepare_inventory([example(source="mimic"), example(source="chexpert")])
        self.assertEqual(len({item["patient"] for item in namespaced}), 2)
        self.assertEqual(len({item["pair_id"] for item in namespaced}), 2)

    def test_stable_and_unlocalized_edema_are_not_change_box_candidates(self):
        stable, edema = example("Stable"), example("Improved")
        edema.update(disease_name="edema", box_ids=[], prior_bboxes=[], current_bboxes=[])
        result = prepare_inventory([stable, edema])
        self.assertFalse(any(item["current_box_candidate"] for item in result))
        summary = summarize(result, [stable])
        self.assertEqual(summary["per_finding"]["edema"]["negative"], 0)
        self.assertEqual(summary["per_finding"]["pleural effusion"]["stable"], 1)

    def test_rejects_duplicate_rows_bad_geometry_and_path_traversal(self):
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            prepare_inventory([example(), example()])
        for key, value in (("x2", 1), ("x2", float("nan")), ("label", "Box2")):
            bad = copy.deepcopy(example())
            bad["current_bboxes"][0][key] = value
            with self.assertRaises(ValueError):
                prepare_inventory([bad])
        for path in ("../outside.jpg", "/absolute.jpg", "C:\\outside.jpg"):
            bad = example()
            bad["img_path_curr"] = path
            with self.assertRaisesRegex(ValueError, "Unsafe"):
                prepare_inventory([bad])

    def test_download_verifies_lfs_and_regular_git_objects(self):
        content = b"PAR1examplePAR1"
        metadata = dict(path="gold.parquet", size=len(content),
                        lfs=dict(oid=hashlib.sha256(content).hexdigest()))
        verify_content(content, metadata)
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            verify_content(content.replace(b"example", b"changed"), metadata)
        plain = b"license"
        metadata = dict(path="LICENSE", size=len(plain),
                        oid=hashlib.sha1(b"blob 7\0" + plain).hexdigest())
        verify_content(plain, metadata)
        with self.assertRaisesRegex(ValueError, "Size mismatch"):
            verify_content(plain + b"x", metadata)


if __name__ == "__main__":
    unittest.main()
