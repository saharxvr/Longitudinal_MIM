"""Few-shot trainer/evaluation end to end on tiny fixtures with a fake frozen backbone (CPU)."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F

from datasets.test_episodes import build_corpus, square
from evaluation import few_shot_eval, few_shot_manifests
from evaluation.training_free_baselines import build_baselines
from training import train_few_shot as trainer

GRID, DIM = 6, 16


class FakeBackbone(torch.nn.Module):
    """Frozen stand-in: pooled image -> 3 'depths' of 16 channels on a 6x6 grid."""

    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.projection = torch.nn.Conv2d(1, 3 * DIM, 1)
        for parameter in self.parameters():
            parameter.requires_grad = False
        self.eval()

    def forward(self, images):
        pooled = F.adaptive_avg_pool2d(images.float(), GRID)
        features = torch.tanh(self.projection(pooled * 4 - 2)).flatten(2).transpose(1, 2)
        return dict(patch_tokens=features, cls_token=features.mean(1))


def build_val_dataset(root, pairs_per_task=6, nuisance=4):
    rng = np.random.default_rng(1)
    lines = []
    tasks = (("consolidation", "appearance", 0.2), ("pneumothorax", "disappearance", -0.2))
    index = 0
    for anomaly, direction, value in tasks:
        for number in range(pairs_per_task):
            lines.append(_pair(root, rng, index, f"p{number}", anomaly, direction, value))
            index += 1
    for number in range(nuisance):
        lines.append(_pair(root, rng, index, f"q{number}", "none", "none", 0.0))
        index += 1
    (root / "manifest_split.jsonl").write_text("\n".join(json.dumps(line) for line in lines) + "\n")


def _pair(root, rng, index, patient, anomaly, direction, value):
    pair_id = f"{patient}_{index}/pair0"
    folder = root / pair_id
    folder.mkdir(parents=True)
    base = rng.random((512, 512)).astype(np.float32)
    gt = square(100 + 10 * (index % 4), 120, value, 80)
    for name, array in (("prior", base), ("current", base + gt), ("diff_map", gt)):
        nib.save(nib.Nifti1Image(array, np.eye(4)), str(folder / f"{name}.nii.gz"))
    return dict(pair_id=pair_id, case=patient, patient_key=patient, split="val",
                change_group_id=pair_id, effective_anomaly_type=anomaly, anomaly_type=anomaly,
                direction=direction, realized_change=anomaly != "none")


class FakeICU:
    """Six ICU-like pairs, two readers, native shape 300 x 260."""

    readers = ("r1", "r2")
    rotation_k, flip, consensus_k = 3, True, 2

    def __init__(self):
        self.rng = np.random.default_rng(0)
        self.cases = {f"pair{index}": index for index in range(6)}

    def load(self, key):
        index = self.cases[key]
        mask = np.zeros((300, 260), bool)
        mask[40 + 10 * index:110 + 10 * index, 60:140] = True
        image = torch.from_numpy(self.rng.random((1, 512, 512)).astype(np.float32))
        return dict(images=(image, image), shape=mask.shape,
                    annotations={"r1": (mask, np.zeros_like(mask)), "r2": (mask, np.zeros_like(mask))})

    def native_images(self, key):
        image = self.rng.random((300, 260)).astype(np.float32)
        return image, image

    def consensus(self, key, k=None):
        return self.load(key)["annotations"]["r1"]

    def nonempty(self, key, mode="consensus"):
        return True

    def item(self, key, mode="consensus"):
        loaded = self.load(key)
        signed = torch.zeros(1, 512, 512)
        signed[:, 100:200, 100:200] = 0.5
        return loaded["images"][0], loaded["images"][1], signed, torch.zeros(1, 512, 512, dtype=torch.bool)


class FewShotTrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        root = Path(self.folder.name)
        (root / "corpus").mkdir()
        (root / "val").mkdir()
        build_corpus(root / "corpus", scenes=12, patients=6)
        build_val_dataset(root / "val")
        self.root = root
        self.cfg = trainer.load_config(
            None, corpus_root=str(root / "corpus"), run_root=str(root / "run"),
            val_dataset_root=str(root / "val"), arms=["fsdiff", "panet", "none"], grid=GRID,
            backbone_dim=DIM, channels=16, num_heads=2, local_pool=2, episodes_per_epoch=3, epochs=2,
            max_support=3, queries=2, precision="fp32", device="cpu", num_workers=0, extract_chunk=8,
            val_shuffle_check=True, benchmark_support=[3, 2], benchmark_episodes=1, benchmark_train_episodes=2)

    def tearDown(self):
        self.folder.cleanup()

    def _context(self, cfg=None, run="run"):
        cfg = cfg or self.cfg
        cfg.run_root = str(self.root / run)
        original = few_shot_manifests.synthetic_manifest

        def small(*args, **kwargs):
            return original(*args, **dict(kwargs, n_values=(1, 2), draws=2, groups=2, max_queries=4,
                                          nuisance_per_task=2))

        with patch.object(few_shot_manifests, "synthetic_manifest", side_effect=small):
            return trainer.prepare(cfg, FakeBackbone())

    def test_training_validation_checkpoints_and_exact_resume(self):
        context = self._context()
        initial = {arm: {k: v.clone() for k, v in branch["head"].state_dict().items()}
                   for arm, branch in context["branches"].items()}
        summary = trainer.train(self.cfg, context)
        run = Path(self.cfg.run_root)
        for arm in self.cfg.arms:
            self.assertTrue((run / f"best_{arm}.pt").is_file())
            self.assertGreater(summary[arm]["best_epoch"], 0)
            changed = any(not torch.equal(initial[arm][key], value)
                          for key, value in context["branches"][arm]["head"].state_dict().items())
            self.assertTrue(changed)
        validation = json.loads((run / "validation_epoch002.json").read_text())
        self.assertIn("selection_score", validation["summary"]["fsdiff"])
        self.assertIn("shuffled:fsdiff", validation["summary"])
        self.assertIn("selection_score", validation["summary"]["ellipse:fsdiff"])
        self.assertNotIn("ellipse:none", validation["summary"])  # no supports, nothing to redraw
        self.assertIsNotNone(context["branches"]["fsdiff"]["history"][-1]["val_ellipse_selection_score"])
        self.assertIn("n0_gt0.001", validation["summary"]["none"])
        self.assertTrue((run / "metrics.csv").is_file())
        with self.assertRaises(ValueError):
            trainer.train(self.cfg, self._context())

        interrupted = self._context(run="interrupted")
        original = trainer.run_epoch
        calls = []

        def stop_second(*args, **kwargs):
            calls.append(1)
            if len(calls) == 2:
                raise KeyboardInterrupt
            return original(*args, **kwargs)

        with patch.object(trainer, "run_epoch", side_effect=stop_second):
            with self.assertRaises(KeyboardInterrupt):
                trainer.train(self.cfg, interrupted)
        resumed = self._context(run="interrupted")
        trainer.train(self.cfg, resumed, resume=True)
        for arm in self.cfg.arms:
            for key, value in context["branches"][arm]["head"].state_dict().items():
                torch.testing.assert_close(resumed["branches"][arm]["head"].state_dict()[key], value)

    def test_combined_label_value_branches_train_validate_evaluate_and_diagnose(self):
        import copy as copy_module

        from evaluation import diagnose_few_shot, evaluate_few_shot

        cfg = copy_module.copy(self.cfg)
        cfg.continuous_prob, cfg.epochs = 0.5, 1
        cfg.branches = ["dcama:boolean", "dcama:mixed", "fsdiff:continuous", "none:boolean"]
        trainer.validate(cfg)
        context = self._context(cfg, run="combined_run")
        branches = context["branches"]
        self.assertEqual(list(branches), ["dcama_boolean", "dcama_mixed", "fsdiff_continuous", "none_boolean"])
        self.assertEqual([branches[name]["head"].label_channels for name in branches], [3, 6, 6, 3])
        self.assertEqual(trainer.episode_config(cfg).label_values, "mixed")
        trainer.train(cfg, context)
        for name in branches:
            history = branches[name]["history"][-1]
            self.assertIsNotNone(history["val_selection_score"])
            self.assertEqual("train_magnitude" in history, name in ("dcama_mixed", "fsdiff_continuous"))
            self.assertTrue((self.root / "combined_run" / f"best_{name}.pt").is_file())
        extractor = few_shot_eval.TokenExtractor(FakeBackbone(), "cpu", "fp32", 8, 64)
        original = few_shot_manifests.synthetic_manifest

        def small(*args, **kwargs):
            return original(*args, **dict(kwargs, n_values=(1, 2), draws=2, groups=2, nuisance_per_task=2))

        heads, _, _ = evaluate_few_shot.load_few_shot_heads(self.root / "combined_run")
        self.assertEqual({name: head.label_values for name, head in heads.items()},
                         {"dcama_boolean": "boolean", "dcama_mixed": "mixed", "fsdiff_continuous": "continuous",
                          "none_boolean": "boolean"})
        with patch.object(evaluate_few_shot, "make_extractor", return_value=extractor), \
                patch.object(few_shot_manifests, "synthetic_manifest", side_effect=small):
            evaluate_few_shot.main(["synthetic", "--run_root", str(self.root / "combined_run"), "--output",
                                    str(self.root / "combined_eval"), "--dataset_root", str(self.root / "val"),
                                    "--device", "cpu", "--precision", "fp32"])
        summary = json.loads((self.root / "combined_eval" / "summary.json").read_text())["summary"]
        for name in ("dcama_boolean", "dcama_mixed", "fsdiff_continuous", "fsdiff_continuous_n0",
                     "ellipse:dcama_mixed"):
            self.assertIn(name, summary)
        report = diagnose_few_shot.diagnose(cfg, self.root / "combined_run", FakeBackbone(), episodes=2, val_n=2,
                                            val_queries=2)
        self.assertEqual(set(report["val_magnitude"]), {"dcama_mixed", "fsdiff_continuous"})
        self.assertIn("dcama_boolean|consolidation|appearance", report["val_errors"])
        diagnose_few_shot.print_errors(report)
        best = diagnose_few_shot.diagnose(cfg, self.root / "combined_run", FakeBackbone(), episodes=2, val_n=2,
                                          val_queries=2, best=True, arms=["dcama_mixed", "none_boolean"],
                                          output=self.root / "combined_diag")
        self.assertEqual(best["checkpoint_epoch"], {"dcama_mixed": 1, "none_boolean": 1})  # epochs of best_<name>.pt
        self.assertIn("dcama_mixed (best, epoch 1)", (self.root / "combined_diag" / "index.md").read_text())
        with self.assertRaises(ValueError):  # a 6-channel head needs a support style
            few_shot_eval.HeadPredictor(branches["dcama_mixed"]["head"], True, "cpu")
        cfg.branches = ["dcama:graded"]
        with self.assertRaises(ValueError):
            trainer.validate(cfg)

    def test_diagnose_reports_threshold_sweep_for_train_and_val(self):
        from evaluation import diagnose_few_shot

        self.cfg.epochs = 1
        context = self._context(run="diag_run")
        trainer.train(self.cfg, context)
        report = diagnose_few_shot.diagnose(self.cfg, self.root / "diag_run", FakeBackbone(), episodes=2,
                                            val_n=4, val_queries=2, output=self.root / "diag")
        self.assertEqual(report["checkpoint_epoch"], 1)
        self.assertEqual(report["val_n"], 2)  # largest selection n <= 4 in the small fixture manifest
        for arm in self.cfg.arms:
            for domain in ("train", "val"):
                row = report["stats"][f"{arm}|{domain}"]
                self.assertEqual(set(row["dice_by_threshold"]), {f"{t:g}" for t in diagnose_few_shot.THRESHOLDS})
                self.assertGreater(row["images"], 0)
        self.assertEqual(set(report["image_intensity"]), {"train", "val"})
        self.assertTrue((self.root / "diag" / "diagnose.png").is_file())
        self.assertTrue((self.root / "diag" / "diagnose_val_tasks.png").is_file())
        self.assertTrue((self.root / "diag" / "diagnose_episodes.png").is_file())
        self.assertIn("Training episodes vs validation", (self.root / "diag" / "index.md").read_text())
        self.assertEqual(len(report["val_errors"]), len(self.cfg.arms) * 2)  # 2 fixture tasks
        self.assertIn("verdict", report["val_errors"]["fsdiff|consolidation|appearance"])
        diagnose_few_shot.print_table(report)
        diagnose_few_shot.print_errors(report, self.cfg.arms)
        from evaluation import plot_few_shot_curves

        plot_few_shot_curves.main(["--runs", str(self.root / "diag_run"), "--output", str(self.root / "curves")])
        row = json.loads((self.root / "curves" / "summary.json").read_text())["diag_run"]["fsdiff"]
        self.assertEqual((row["epochs"], row["best_epoch"], row["last_epoch"]), (1, 1, 1))
        self.assertIsNotNone(row["val_n1_at_best"])  # read from validation_epoch001.json
        self.assertIsNotNone(row["train_loss_last"])
        for name in ("diag_run.png", "overview.png", "index.md"):
            self.assertTrue((self.root / "curves" / name).is_file())

    def test_task_errors_name_the_dominant_error(self):
        from evaluation.diagnose_few_shot import TaskErrors

        target = torch.zeros(1, 1, 64, 64)
        target[..., 10:40, 10:40] = 0.3   # 900 px region ...
        target[..., 10:40, 10:13] = 0.01  # ... with a faint rim strip (GT between 0.001 and 0.05)

        def errors(prediction):
            item = TaskErrors()
            item.add(prediction, target, torch.zeros_like(target, dtype=torch.bool), 0.001)
            return item.summary()

        small = torch.zeros_like(target)
        small[..., 20:30, 20:30] = 0.9
        row = errors(small)
        self.assertEqual(row["verdict"], "too small")
        self.assertEqual((row["precision"], row["gt_regions_found"]), (1.0, 1.0))
        self.assertAlmostEqual(row["recall"], 100 / 900, places=3)
        self.assertEqual(row["rim_recall"], 0.0)
        self.assertAlmostEqual(row["faint_fraction"], 90 / 900, places=3)
        self.assertEqual(errors(-small)["verdict"], "wrong sign")
        elsewhere = torch.zeros_like(target)
        elsewhere[..., 45:60, 45:60] = 0.9
        row = errors(elsewhere)
        self.assertEqual((row["verdict"], row["off_change"], row["gt_regions_found"]), ("wrong place", 1.0, 0.0))
        large = torch.full_like(target, 0.9)
        self.assertEqual(errors(large)["verdict"], "too large")
        self.assertEqual(errors(torch.zeros_like(target))["verdict"], "predicts nothing")

    def test_benchmark_reports_chosen_support(self):
        context = self._context(run="bench")
        report = trainer.benchmark(self.cfg, context)
        self.assertEqual(report["chosen_max_support"], 3)
        self.assertEqual([row["max_support"] for row in report["results"]], [3, 2])
        timing = report["timing"]
        self.assertEqual(timing["max_support"], 3)
        self.assertGreater(timing["train_s_per_episode"], 0)
        self.assertGreater(timing["val_pairs"], 0)
        self.assertGreaterEqual(timing["epochs_within_budget"], self.cfg.epochs)  # tiny run, 24 h budget

    def test_ellipse_supports_redraw_the_gt_like_the_annotation_tool(self):
        source = few_shot_eval.SyntheticPairSource(str(self.root / "val"), "val")
        key = source.dataset.records[0]["pair_id"]
        _, _, gt, _ = source.item(key)
        _, _, ellipse, ignore = few_shot_eval.EllipseLoader(source.item)(key)
        self.assertEqual(ellipse.shape, gt.shape)
        self.assertEqual(set(ellipse.unique().tolist()), {0.0, 0.5})
        changed, drawn = gt > 0.001, ellipse > 0
        self.assertGreater(float((changed & drawn).sum() / changed.sum()), 0.9)  # covers the square
        self.assertGreater(int(drawn.sum()), int(changed.sum()))  # inflated like a reader's ellipse
        self.assertFalse(bool(ignore.any()))

    def test_evaluation_cli_synthetic_and_icu_runner(self):
        from evaluation import evaluate_few_shot

        self.cfg.epochs = 1
        trainer.train(self.cfg, self._context(run="eval_run"))
        extractor = few_shot_eval.TokenExtractor(FakeBackbone(), "cpu", "fp32", 8, 64)
        original = few_shot_manifests.synthetic_manifest

        def small(*args, **kwargs):
            return original(*args, **dict(kwargs, n_values=(1, 2), draws=2, groups=2, nuisance_per_task=2))

        with patch.object(evaluate_few_shot, "make_extractor", return_value=extractor), \
                patch.object(few_shot_manifests, "synthetic_manifest", side_effect=small):
            evaluate_few_shot.main(["synthetic", "--run_root", str(self.root / "eval_run"), "--output",
                                    str(self.root / "eval_out"), "--dataset_root", str(self.root / "val"),
                                    "--device", "cpu", "--precision", "fp32"])
        summary = json.loads((self.root / "eval_out" / "summary.json").read_text())["summary"]
        for name in ("fsdiff", "fsdiff_n0", "panet", "none", "training_free_knn", "shuffled:fsdiff", "ellipse:fsdiff"):
            self.assertIn(name, summary)

        source = FakeICU()
        manifest = few_shot_manifests.icu_manifest(sorted(source.cases), sorted(source.cases), n_values=(1, 2),
                                                   draws=2, groups=3, seed=0)
        heads, config, _ = evaluate_few_shot.load_few_shot_heads(self.root / "eval_run", ["fsdiff", "none"])
        predictors = {"fsdiff": few_shot_eval.HeadPredictor(heads["fsdiff"]),
                      "none": few_shot_eval.HeadPredictor(heads["none"], uses_support=False),
                      **build_baselines(["knn"])}
        run = few_shot_eval.run_icu(manifest, source, extractor, predictors, retrieval=True)
        summary = few_shot_eval.summarize_icu(run, bootstrap=50)
        self.assertEqual(set(summary["fsdiff|n2"]), {"draws", "ensemble", "retrieval"})
        self.assertEqual(summary["fsdiff|n1"]["draws"]["draws"], 2)
        self.assertIn("none|n0", summary)
        matrix = evaluate_few_shot.per_reference(run)
        self.assertEqual(set(matrix["training_free_knn|n1"]), {"r1", "r2", "consensus"})
        evaluate_few_shot.write_table(summary, self.root / "table.csv")
        evaluate_few_shot.plot_curves(summary, self.root / "curves.png")
        self.assertTrue((self.root / "curves.png").is_file())

        from evaluation import calibrate_threshold, review_few_shot
        from evaluation.evaluate_clinical import restore_prediction

        output = self.root / "review"
        with patch.object(evaluate_few_shot, "make_extractor", return_value=extractor), \
                patch.object(few_shot_eval, "ICUPairSource", return_value=FakeICU()):
            review_few_shot.main(["--run_root", str(self.root / "eval_run"), "--output", str(output),
                                  "--arms", "fsdiff", "none", "--clinical_root", "unused", "--dataset_root",
                                  str(self.root / "val"), "--n_values", "1", "2", "--panel_n", "2", "--draws", "2",
                                  "--groups", "3", "--bootstrap", "20", "--val_n", "2", "--val_queries", "2",
                                  "--device", "cpu", "--precision", "fp32"])
        report = json.loads((output / "summary.json").read_text())
        self.assertEqual(report["icu"]["panels"], ["fsdiff", "none"])
        self.assertEqual(sorted(path.name for path in (output / "icu").iterdir()),
                         sorted(f"{key}.png" for key in FakeICU().cases))
        self.assertEqual(set(report["icu"]["per_pair"]["fsdiff"]), set(FakeICU().cases))
        self.assertIn("training_free_knn|n2", report["icu"]["summary"])
        self.assertEqual(len(list((output / "val").glob("*.png"))), len(report["val"]["tasks"]))
        self.assertTrue(report["val"]["tasks"])
        self.assertTrue((output / "icu_curves.png").is_file())
        index = (output / "index.md").read_text()
        self.assertIn("(icu/pair0.png)", index)
        self.assertTrue(all(path.suffix in (".md", ".json", ".png") for path in output.rglob("*") if path.is_file()))
        # Secondary metric: thresholds chosen on synthetic validation for the heads (not training-free).
        calibration = report["calibration"]
        self.assertEqual(set(calibration["predictors"]), {"fsdiff", "fsdiff_n0", "none"})
        for row in calibration["predictors"].values():
            self.assertIn(row["threshold"], calibrate_threshold.THRESHOLDS)
            self.assertEqual(row["f1"], max(row["f1_by_threshold"].values()))
        self.assertEqual(set(report["icu"]["calibrated"]["summary"]), {"fsdiff|n2", "fsdiff_n0|n0", "none|n0"})
        self.assertIn("## Secondary: threshold chosen on synthetic validation", index)
        self.assertEqual(calibrate_threshold.choose({0.5: 0.3, 0.75: 0.3, 0.9: 0.1}), 0.75)
        self.assertEqual(calibrate_threshold.choose({0.5: 0.4, 0.75: 0.3}), 0.5)

        # ICU breakdown: heads of runs side by side on the review's ensemble maps.
        from evaluation import icu_breakdown

        breakdown = self.root / "breakdown"
        with patch.object(evaluate_few_shot, "make_extractor", return_value=extractor), \
                patch.object(few_shot_eval, "ICUPairSource", return_value=FakeICU()):
            icu_breakdown.main(["--heads", f"a={self.root / 'eval_run'}:fsdiff", f"b={self.root / 'eval_run'}:none",
                                "--clinical_root", "unused", "--output", str(breakdown), "--n", "2", "--draws", "2",
                                "--groups", "3", "--bootstrap", "20", "--thresholds", "0.3", "0.75",
                                "--relative", "0.5", "--device", "cpu", "--precision", "fp32"])
        result = json.loads((breakdown / "summary.json").read_text())
        self.assertEqual(set(result["predictors"]), {"a", "a_n0", "b"})
        self.assertEqual(set(result["per_pair"]["a"]), set(FakeICU().cases))
        self.assertEqual([name for name, _ in result["comparisons"][0]["predictors"]], ["a", "b"])
        row = result["predictors"]["a"]
        self.assertEqual(set(row["f1"]), {"0.3", "0.75", "peak x0.5"})
        self.assertEqual(set(row["choice"]), {"fixed", "peak-relative", "either"})
        self.assertIn("ci95", row["choice"]["fixed"])
        self.assertEqual(sum(row["choice"]["fixed"]["chosen_counts"].values()), 3)  # one choice per query group
        for name in ("confidence.png", "thresholds.png"):
            self.assertTrue((breakdown / name).is_file())
        index = (breakdown / "index.md").read_text()
        self.assertIn("## F1 by fixed threshold", index)
        self.assertIn("## Threshold chosen on ICU, cross-validated", index)

        # Synthetic validation by threshold: at 0.5 it reproduces the score training recorded for the checkpoint.
        from evaluation import val_threshold_sweep

        sweep = self.root / "val_sweep"
        with patch.object(evaluate_few_shot, "make_extractor", return_value=extractor):
            val_threshold_sweep.main(["--heads", f"a={self.root / 'eval_run'}:fsdiff",
                                      f"b={self.root / 'eval_run'}:none", "--dataset_root", str(self.root / "val"),
                                      "--output", str(sweep), "--thresholds", "0.3", "0.5", "--region_n", "2",
                                      "--device", "cpu", "--precision", "fp32"])
        swept = json.loads((sweep / "summary.json").read_text())
        for label in ("a", "b"):
            self.assertAlmostEqual(swept["pixel"][label]["score"]["0.5"], swept["heads"][label]["val_selection_score"],
                                   places=5)
        self.assertEqual(set(swept["pixel"]["a"]["score"]), {"0.3", "0.5"})
        self.assertEqual(set(swept["region"]["predictors"]), {"a", "a_n0", "b"})
        self.assertIn("consolidation / appearance", (sweep / "index.md").read_text())
        self.assertTrue((sweep / "val_thresholds.png").is_file())

        # The panels show the scored maps: run_icu's draw ensemble equals the re-computed panel ensemble.
        manifest = few_shot_manifests.icu_manifest(sorted(source.cases), sorted(source.cases), n_values=(2,),
                                                   draws=2, groups=3, seed=0)
        run = few_shot_eval.run_icu(manifest, source, extractor, {"fsdiff": predictors["fsdiff"]})
        maps = review_few_shot.ensemble_maps(manifest, source, extractor, {"fsdiff": predictors["fsdiff"]}, 2)
        for key in source.cases:
            native = restore_prediction(maps["fsdiff"][key][0], source.load(key)["shape"], source.rotation_k,
                                        source.flip)
            terms, _ = few_shot_eval.icu_terms(native, [source.consensus(key)])
            scored = run["results"]["fsdiff"][(2, "ensemble")][key]
            self.assertEqual(terms[0].tolist(), scored[-1].tolist())

        # Per-predictor thresholds: each predictor scores exactly as run_icu at its own threshold.
        merged = calibrate_threshold.calibrated_icu(manifest, source, extractor, predictors, dict(
            fsdiff=0.5, none=0.9, training_free_knn=0.5), (2,), bootstrap=20)
        for name, threshold, n in (("fsdiff", 0.5, 2), ("none", 0.9, 0)):
            direct = few_shot_eval.summarize_icu(few_shot_eval.run_icu(
                manifest, source, extractor, {name: predictors[name]}, threshold=threshold, ensemble=False),
                bootstrap=20)
            self.assertEqual(merged["summary"][f"{name}|n{n}"]["draws"]["one_to_many"]["mean"],
                             direct[f"{name}|n{n}"]["draws"]["one_to_many"]["mean"])

        # Support-format study: consensus_k, votes (20% per clinician) and one clinician's labels.
        from evaluation import icu_support_study
        from models.few_shot_head import grid_labels

        study_output = self.root / "support_study"
        with patch.object(evaluate_few_shot, "make_extractor", return_value=extractor), \
                patch.object(few_shot_eval, "ICUPairSource", return_value=FakeICU()):
            icu_support_study.main(["--run_root", str(self.root / "eval_run"), "--output", str(study_output),
                                    "--arms", "fsdiff", "none", "--clinical_root", "unused", "--n_values", "1", "2",
                                    "--draws", "2", "--groups", "3", "--bootstrap", "20", "--device", "cpu",
                                    "--precision", "fp32"])
        study = json.loads((study_output / "summary.json").read_text())
        self.assertEqual(study["modes"], ["consensus", "consensus_1", "votes", "majority_1", "split_1", "reader:r1",
                                          "reader:r2"])
        wrapped = icu_support_study.SupportModes(FakeICU())
        direct = few_shot_eval.summarize_icu(few_shot_eval.run_icu(
            few_shot_manifests.icu_manifest(sorted(wrapped.cases), sorted(wrapped.cases), n_values=(1, 2), draws=2,
                                            groups=3, seed=20261127),
            wrapped, extractor, {"fsdiff": predictors["fsdiff"]}, ensemble=False), bootstrap=0)
        self.assertAlmostEqual(study["table"]["consensus"]["fsdiff"]["n2"]["mean"],
                               direct["fsdiff|n2"]["draws"]["one_to_many"]["mean"], places=12)
        self.assertIn("n0", study["table"]["consensus"]["none"])
        adaptation = study["adaptation"]["fsdiff"]
        self.assertEqual(set(adaptation["matrix"]["reader:r1"]), {"r1", "r2"})
        # Both fake clinicians drew the same masks, so every clinician's supports equal the consensus supports.
        self.assertEqual(adaptation["own_vs_consensus"]["difference"], 0.0)
        self.assertEqual(len(adaptation["own_vs_consensus"]["ci95"]), 2)
        self.assertIn("supports from one clinician", (study_output / "index.md").read_text())
        selected = study["selection"]["fsdiff"]
        # 7 support modes x n {1, 2}; n = 16 is not run here, so the support-free outputs are the comparators.
        self.assertEqual((selected["candidates"], len(selected["choices"]), set(selected["vs"])),
                         (14, 3, {"none", "fsdiff_n0"}))
        self.assertTrue(0.0 <= selected["f1"] <= 1.0 and len(selected["ci95"]) == 2)
        self.assertIn("cross-validated over the 3 query groups", (study_output / "index.md").read_text())
        self.assertTrue((study_output / "study.png").is_file())

        class SplitReaders(FakeICU):
            def load(self, key):
                loaded = super().load(key)
                positive = loaded["annotations"]["r1"][0]
                loaded["annotations"]["r2"] = (np.zeros_like(positive), np.zeros_like(positive))
                return loaded

        split = icu_support_study.SupportModes(SplitReaders())
        _, _, votes, ignore = split.item("pair1", "votes")
        self.assertAlmostEqual(float(votes.max()), 0.5, places=5)  # one of two clinicians
        self.assertFalse(bool(ignore.any()))
        self.assertFalse(split.nonempty("pair1", "consensus"))  # consensus_k = 2
        self.assertTrue(split.nonempty("pair1", "consensus_1"))
        pairs = sorted(split.cases)
        self.assertEqual(icu_support_study.support_pool(split, pairs, "reader:r2"), pairs)  # r2 labelled nothing
        self.assertEqual(icu_support_study.support_pool(split, pairs, "reader:r2", "nonempty"), [])
        self.assertEqual(icu_support_study.support_pool(split, pairs, "consensus"), [])
        mask = torch.zeros(2, 1, 64, 64)
        mask[0, :, :32] = 1
        mask[1, :, 10:20] = -1
        torch.testing.assert_close(icu_support_study.soft_grid_labels(mask, grid=8), grid_labels(mask, grid=8))
        torch.testing.assert_close(icu_support_study.soft_grid_labels(mask * 0.2, grid=8)[0, 0],
                                   torch.tensor([0.8, 0.2, 0.0]))

        # Support-kind study: every kind, a threshold grid, the same head under two labels (two "runs").
        from collections import Counter

        from evaluation import icu_support_kinds

        work = self.root / "kinds_work"
        arguments = ["--heads", f"a={self.root / 'eval_run'}:fsdiff", f"b={self.root / 'eval_run'}:fsdiff",
                     f"z={self.root / 'eval_run'}:none", "--clinical_root", "unused", "--n_values", "1", "2",
                     "--draws", "2", "--groups", "3", "--bootstrap", "20", "--thresholds", "0.5", "0.75",
                     "--compare", "a", "b", "--workers", "0", "--work_dir", str(work), "--device", "cpu",
                     "--precision", "fp32"]
        with patch.object(evaluate_few_shot, "make_extractor", return_value=extractor), \
                patch.object(few_shot_eval, "ICUPairSource", return_value=FakeICU()):
            icu_support_kinds.main(arguments + ["--output", str(self.root / "kinds")])
        kinds = json.loads((self.root / "kinds" / "summary.json").read_text())
        self.assertEqual(kinds["kinds"], ["consensus_1", "consensus_2", "votes", "majority_1", "split_1", "mixed",
                                          "reader:r1", "reader:r2", "without:r1", "without:r2"])
        union = icu_support_study.SupportModes(FakeICU())
        direct = few_shot_eval.summarize_icu(few_shot_eval.run_icu(
            few_shot_manifests.icu_manifest(sorted(union.cases), sorted(union.cases), n_values=(1, 2), draws=2,
                                            groups=3, seed=20261127),
            union, extractor, {"fsdiff": predictors["fsdiff"]}, "consensus_1", ensemble=False), bootstrap=0)
        row = kinds["table"]["a"]["consensus_1"]["n2"]
        self.assertAlmostEqual(row["by_threshold"]["0.75"], direct["fsdiff|n2"]["draws"]["one_to_many"]["mean"],
                               places=12)  # the grid scorer reproduces run_icu
        self.assertEqual(sum(row["thresholds"].values()), 3)  # one threshold choice per patient group
        self.assertTrue(0.0 <= row["dice"] <= 1.0 and len(row["ci95"]) == 2)
        self.assertIn("vs_union", kinds["table"]["a"]["votes"]["n2"])
        self.assertNotIn("vs_union", kinds["table"]["a"]["without:r1"]["n2"])
        self.assertEqual(set(kinds["table"]["z"]), {"support-free"})
        # Identical clinicians: own = others and union = union without one; identical heads: difference 0.
        adaptation = kinds["adaptation"]["a"]["n2"]["differences"]
        self.assertAlmostEqual(adaptation["own - others"]["difference"], 0.0)
        self.assertAlmostEqual(adaptation["union - without"]["difference"], 0.0)
        self.assertEqual(kinds["comparisons"][0]["kinds"]["consensus_1"]["n2"]["difference"], 0.0)
        selected = kinds["selection"]["a"]["any n"]
        self.assertEqual(selected["candidates"], 8 * 2 * 2)  # kinds other than without:X x n x thresholds
        self.assertLessEqual({"z", "a_n0"}, set(selected["vs"]))
        for name in ("index.md", "kinds.png", "n_curves.png", "adaptation.png", "area_f1.png"):
            self.assertTrue((self.root / "kinds" / name).is_file())
        # A rerun with the same work folder rescores nothing.
        with patch.object(evaluate_few_shot, "make_extractor", return_value=extractor), \
                patch.object(few_shot_eval, "ICUPairSource", return_value=FakeICU()), \
                patch.object(icu_support_kinds, "run_kind", side_effect=AssertionError("rescored")), \
                patch.object(icu_support_kinds, "run_free", side_effect=AssertionError("rescored")):
            icu_support_kinds.main(arguments + ["--output", str(self.root / "kinds_resumed")])
        self.assertEqual(json.loads((self.root / "kinds_resumed" / "summary.json").read_text())["table"],
                         kinds["table"])
        pairs = sorted(FakeICU().cases)
        plain = few_shot_manifests.icu_manifest(pairs, pairs, n_values=(4,), draws=3, groups=2, seed=0)
        for entry, original in zip(icu_support_kinds.mixed_manifest(plain, ["r1", "r2"], 0)["entries"],
                                   plain["entries"]):
            self.assertEqual([key.split("@")[0] for key in entry["support"]], original["support"])
            self.assertEqual(sorted(Counter(key.split("@")[1] for key in entry["support"]).values()), [2, 2])

        # Support-retrieval study: union labels for every strategy, supports chosen per query.
        from evaluation import icu_support_retrieval

        retrieval_arguments = ["--heads", f"a={self.root / 'eval_run'}:fsdiff", f"z={self.root / 'eval_run'}:none",
                               "--clinical_root", "unused", "--n_values", "1", "2", "--draws", "2", "--groups", "3",
                               "--bootstrap", "20", "--thresholds", "0.5", "0.75", "--workers", "0", "--work_dir",
                               str(self.root / "retrieval_work"), "--device", "cpu", "--precision", "fp32"]
        with patch.object(evaluate_few_shot, "make_extractor", return_value=extractor), \
                patch.object(few_shot_eval, "ICUPairSource", return_value=FakeICU()):
            icu_support_retrieval.main(retrieval_arguments + ["--output", str(self.root / "retrieval")])
        retrieved = json.loads((self.root / "retrieval" / "summary.json").read_text())
        self.assertEqual(retrieved["strategies"], list(icu_support_retrieval.STRATEGIES))
        self.assertEqual(retrieved["table"]["a"]["random"], kinds["table"]["a"]["consensus_1"])  # = union supports
        self.assertEqual(set(retrieved["table"]["a"]), set(icu_support_retrieval.STRATEGIES))
        self.assertEqual(set(retrieved["table"]["z"]), {"support-free"})
        self.assertIn("vs_random", retrieved["table"]["a"]["nearest:combined"]["n2"])
        self.assertNotIn("vs_random", retrieved["table"]["a"]["random"]["n2"])
        match = retrieved["info"]
        for size in ("n1", "n2"):  # the upper bound picks the best label match by construction
            others = [match[s]["label_match"][size] for s in icu_support_retrieval.STRATEGIES
                      if s not in ("guided", "upper_bound")] + [match["guided"]["label_match"]["a"][size]]
            self.assertGreaterEqual(match["upper_bound"]["label_match"][size] + 1e-9, max(others))
        self.assertEqual(retrieved["selection"]["a"]["candidates"], 5 * 2 * 2)  # selectable strategies x n x t
        self.assertIn("random n2", retrieved["selection"]["a"]["vs"])
        for name in ("index.md", "n_curves.png"):
            self.assertTrue((self.root / "retrieval" / name).is_file())
        with patch.object(evaluate_few_shot, "make_extractor", return_value=extractor), \
                patch.object(few_shot_eval, "ICUPairSource", return_value=FakeICU()), \
                patch.object(icu_support_retrieval, "run_kind", side_effect=AssertionError("rescored")), \
                patch.object(icu_support_retrieval, "run_free", side_effect=AssertionError("rescored")):
            icu_support_retrieval.main(retrieval_arguments + ["--output", str(self.root / "retrieval_resumed")])
        self.assertEqual(json.loads((self.root / "retrieval_resumed" / "summary.json").read_text())["table"],
                         retrieved["table"])
        # Ranking keeps to the allowed candidates (other patient groups) and orders them by score.
        scores = np.array([[0, 3, 2, 1], [3, 0, 1, 2], [2, 1, 0, 3], [1, 2, 3, 0]], float)
        allowed = np.array([[0, 0, 1, 1], [0, 0, 1, 1], [1, 1, 0, 0], [1, 1, 0, 0]], bool)
        ranked = icu_support_retrieval.ranked_manifest(["p0", "p1", "p2", "p3"], scores, allowed,
                                                       dict(p0=0, p1=0, p2=1, p3=1), (1, 2), "test")
        self.assertEqual([entry["support"] for entry in ranked["entries"] if entry["queries"] == ["p0"]],
                         [["p2"], ["p2", "p3"]])
        self.assertEqual([entry["support"] for entry in ranked["entries"] if entry["queries"] == ["p3"]],
                         [["p1"], ["p1", "p0"]])

        # Random support-set study: 4 random sets per query and n, each scored on its own at a fixed threshold.
        from evaluation import icu_support_sets

        sets_arguments = ["--heads", f"a={self.root / 'eval_run'}:fsdiff", "--clinical_root", "unused",
                          "--fixed", "a=0.5", "--n_values", "1", "2", "--sets", "4", "--groups", "3",
                          "--thresholds", "0.5", "0.75", "--bootstrap", "20", "--workers", "0", "--work_dir",
                          str(self.root / "sets_work"), "--device", "cpu", "--precision", "fp32"]
        with patch.object(evaluate_few_shot, "make_extractor", return_value=extractor), \
                patch.object(few_shot_eval, "ICUPairSource", return_value=FakeICU()):
            icu_support_sets.main(sets_arguments + ["--output", str(self.root / "sets")])
        studied = json.loads((self.root / "sets" / "summary.json").read_text())
        self.assertEqual(set(studied["heads"]), {"a"})  # support-free outputs are not part of this study
        for size in ("n1", "n2"):
            spread = studied["heads"]["a"][size]["spread"]
            self.assertLessEqual(spread["worst_of_sets"], spread["mean_f1"] + 1e-12)
            self.assertLessEqual(spread["mean_f1"], spread["best_of_sets"] + 1e-12)
            self.assertEqual(set(studied["heads"]["a"][size]["correlations"]["f1"]), set(icu_support_sets.FEATURES))
            self.assertEqual(set(studied["heads"]["a"][size]["regression"]), set(icu_support_sets.REGRESSORS))
        self.assertIsNone(studied["heads"]["a"]["n1"]["correlations"]["f1"]["redundancy"]["rho"]["mean"])
        for name in ("index.md", "correlations.png"):
            self.assertTrue((self.root / "sets" / name).is_file())
        with patch.object(evaluate_few_shot, "make_extractor", return_value=extractor), \
                patch.object(few_shot_eval, "ICUPairSource", return_value=FakeICU()), \
                patch.object(icu_support_sets, "run_kind", side_effect=AssertionError("rescored")):
            icu_support_sets.main(sets_arguments + ["--output", str(self.root / "sets_resumed")])
        self.assertEqual(json.loads((self.root / "sets_resumed" / "summary.json").read_text())["heads"],
                         studied["heads"])
        # Random sets: n distinct candidates of the other patient groups.
        drawn = icu_support_sets.random_sets(["p0", "p1", "p2", "p3"], allowed, dict(p0=0, p1=0, p2=1, p3=1),
                                             (2,), 3, 0)
        for entry in drawn["entries"]:
            other = {"p0": {"p2", "p3"}, "p1": {"p2", "p3"}, "p2": {"p0", "p1"}, "p3": {"p0", "p1"}}
            self.assertEqual(set(entry["support"]), other[entry["queries"][0]])
        # Within-query statistics on hand-made numbers.
        score = np.array([[0.0, 1.0], [0.5, 1.0], [1.0, 1.0]])  # query 1 constant
        feature = np.array([[1.0, 3.0], [2.0, 2.0], [3.0, 1.0]])
        rho = icu_support_sets.within_query_spearman(score, feature)
        self.assertAlmostEqual(rho[0], 1.0)
        self.assertTrue(np.isnan(rho[1]))
        self.assertAlmostEqual(icu_support_sets.quarter_gap(score, feature)[0], 2.0)

        # Pre-declared selection by direction: every strategy on the same candidate subsets, fixed thresholds.
        from evaluation import icu_support_selection

        selection_arguments = ["--heads", f"a={self.root / 'eval_run'}:fsdiff", "--clinical_root", "unused",
                               "--fixed", "a=0.5", "a_n0=0.5", "--primary", "a", "--n_values", "1", "2",
                               "--draws", "3", "--groups", "3", "--bootstrap", "40", "--workers", "0",
                               "--work_dir", str(self.root / "selection_work"), "--device", "cpu",
                               "--precision", "fp32"]
        with patch.object(evaluate_few_shot, "make_extractor", return_value=extractor), \
                patch.object(few_shot_eval, "ICUPairSource", return_value=FakeICU()):
            icu_support_selection.main(selection_arguments + ["--output", str(self.root / "selection")])
        selected = json.loads((self.root / "selection" / "summary.json").read_text())
        self.assertEqual(set(selected["table"]["a"]), set(icu_support_selection.STRATEGIES))
        self.assertEqual(set(selected["table"]["a_n0"]), {"support-free"})
        primary = selected["table"]["a"]["direction:n0"]["n2"]["vs_random"]
        self.assertIn("ci_adjusted", primary)  # Bonferroni over 2 rules x 2 sizes
        self.assertLessEqual(primary["ci_adjusted"][0], primary["ci95"][0])
        self.assertNotIn("ci_adjusted", selected["table"]["a"]["matched:true"]["n2"]["vs_random"])
        self.assertEqual(selected["comparisons"], 4)
        self.assertTrue((self.root / "selection" / "index.md").read_text().startswith("# ICU support selection"))
        with patch.object(evaluate_few_shot, "make_extractor", return_value=extractor), \
                patch.object(few_shot_eval, "ICUPairSource", return_value=FakeICU()), \
                patch.object(icu_support_selection, "run_kind", side_effect=AssertionError("rescored")), \
                patch.object(icu_support_selection, "run_free", side_effect=AssertionError("rescored")):
            icu_support_selection.main(selection_arguments + ["--output", str(self.root / "selection_resumed")])
        # Ceiling and same marked area: self:true = the query + n - 1 of its random set; extra thresholds scored.
        area_arguments = [str(self.root / "selection_area_work") if item == str(self.root / "selection_work")
                          else item for item in selection_arguments] + ["--oracle", "--area_grid", "0.2", "0.8"]
        with patch.object(evaluate_few_shot, "make_extractor", return_value=extractor), \
                patch.object(few_shot_eval, "ICUPairSource", return_value=FakeICU()):
            icu_support_selection.main(area_arguments + ["--output", str(self.root / "selection_area")])
        area_report = json.loads((self.root / "selection_area" / "summary.json").read_text())
        self.assertEqual(area_report["strategies"], [*icu_support_selection.STRATEGIES, icu_support_selection.ORACLE])
        self.assertEqual(area_report["thresholds"], [0.2, 0.5, 0.8])
        for strategy in icu_support_selection.STRATEGIES:  # the declared sets are unchanged by the extra options
            self.assertAlmostEqual(area_report["table"]["a"][strategy]["n1"]["f1"],
                                   selected["table"]["a"][strategy]["n1"]["f1"])
        self.assertIn("ci95", area_report["table"]["a"]["self:true"]["n2"]["vs_random"])
        for size in ("n1", "n2"):
            matched = area_report["same_area"]["a"][size]
            self.assertAlmostEqual(matched["random"]["f1"], area_report["table"]["a"]["random"][size]["f1"])
            self.assertAlmostEqual(matched["random"]["target_area"],
                                   area_report["table"]["a"]["random"][size]["area"], places=6)
            self.assertNotIn("f1_vs_random", matched["random"])
            self.assertEqual(set(matched), set(area_report["strategies"]))
        self.assertTrue((self.root / "selection_area" / "same_area.png").is_file())
        self.assertIn("same marked area", (self.root / "selection_area" / "index.md").read_text())
        oracle = icu_support_selection.selection_manifests(
            ["p0", "p1", "p2", "p3"], allowed, dict(p0=0, p1=0, p2=1, p3=1), (2,), 2, 1.0, 0, {}, oracle=True)
        for drawn, own in zip(oracle["random"]["entries"], oracle["self:true"]["entries"]):
            self.assertEqual(own["support"], drawn["queries"] + drawn["support"][:1])
        self.assertAlmostEqual(icu_support_selection.at_area([0.3, 0.2, 0.1], [0.5, 0.6, 0.7], 0.15), 0.65)
        self.assertTrue(np.isnan(icu_support_selection.at_area([0.3, 0.2, 0.1], [0.5, 0.6, 0.7], 0.4)))
        # Chosen supports: the same sets rebuilt (sha256 against the cache), per-pair scores from the cache.
        from evaluation import icu_support_choices

        choices_arguments = ["--heads", f"a={self.root / 'eval_run'}:fsdiff", "--clinical_root", "unused",
                             "--fixed", "a=0.5", "a_n0=0.5", "--primary", "a", "--n_values", "1", "2",
                             "--draws", "3", "--groups", "3", "--work_dir", str(self.root / "selection_work"),
                             "--panels", "2", "--device", "cpu", "--precision", "fp32"]
        with patch.object(evaluate_few_shot, "make_extractor", return_value=extractor), \
                patch.object(few_shot_eval, "ICUPairSource", return_value=FakeICU()):
            icu_support_choices.main(choices_arguments + ["--output", str(self.root / "choices")])
        chosen = json.loads((self.root / "choices" / "choices.json").read_text())
        for strategy in icu_support_selection.STRATEGIES:  # pooled F1 from the cache = the test's table
            for size in ("n1", "n2"):
                self.assertAlmostEqual(chosen["strategies"][strategy][size]["f1"],
                                       selected["table"]["a"][strategy][size]["f1"])
                self.assertAlmostEqual(chosen["strategies"][strategy][size]["gap"],
                                       selected["info"][strategy]["direction_gap"][size])
        hub = chosen["hubs"]["direction:n0"]["n1"]
        self.assertEqual(hub["picks"], len(FakeICU().cases) * 3)
        self.assertEqual(len(chosen["panels"]), 2)
        self.assertTrue(all(check["agrees"] for check in chosen["panel_checks"]))
        self.assertTrue((self.root / "choices" / chosen["panels"][0]["path"]).is_file())
        with self.assertRaises(ValueError):  # other support sets than the scored ones
            with patch.object(evaluate_few_shot, "make_extractor", return_value=extractor), \
                    patch.object(few_shot_eval, "ICUPairSource", return_value=FakeICU()):
                icu_support_choices.main(choices_arguments + ["--seed", "1", "--panels", "0", "--output",
                                                              str(self.root / "choices_other")])
        self.assertEqual(icu_support_choices.direction_bin(0.0, 0.1), "only resolved")
        self.assertEqual(icu_support_choices.direction_bin(0.5, 0.0), "no marks")
        np.testing.assert_allclose(icu_support_choices.pair_f1(np.array([[2, 2, 1, 1], [0, 0, 0, 0]])), 0.75)
        # Ranking: highest score first, ties in random order; every strategy uses the draw's candidate subset.
        scores = np.array([[0.0, 3.0, 1.0, 3.0]])
        picks = {tuple(icu_support_selection.ranked(scores[0], [1, 2, 3], 2, np.random.default_rng(seed)))
                 for seed in range(20)}
        self.assertEqual({frozenset(pick) for pick in picks}, {frozenset({1, 3})})
        self.assertEqual(len(picks), 2)  # tie between candidates 1 and 3 broken both ways
        manifests = icu_support_selection.selection_manifests(
            ["p0", "p1", "p2", "p3"], allowed, dict(p0=0, p1=0, p2=1, p3=1), (1,), 2, 1.0, 0,
            {"rule": np.arange(16, dtype=float).reshape(4, 4)})
        self.assertEqual([entry["support"] for entry in manifests["rule"]["entries"] if entry["queries"] == ["p0"]],
                         [["p3"], ["p3"]])
        np.testing.assert_allclose(icu_support_selection.appearing_share(
            np.array([[[[1.0]], [[3.0]]], [[[0.0]], [[0.0]]]])), [0.25, 0.5])

    def test_heldout_missions_per_epoch_and_evaluation(self):
        import copy as copy_module

        from evaluation import evaluate_few_shot, heldout_missions

        heldout = self.root / "heldout"
        heldout.mkdir()
        build_corpus(heldout, scenes=8, patients=4, seed=7, first_scene=40, split="val")
        cfg = copy_module.copy(self.cfg)
        cfg.arms, cfg.epochs = ["fsdiff", "none"], 1
        cfg.heldout_root, cfg.heldout_episodes, cfg.heldout_n = str(heldout), 2, [1, 2]
        trainer.validate(cfg)
        context = self._context(cfg, run="heldout_run")
        self.assertEqual(context["identity"]["heldout"]["scenes"], 8)
        trainer.train(cfg, context)
        run = self.root / "heldout_run"
        self.assertIn("heldout_dice", context["branches"]["fsdiff"]["history"][-1])
        epoch = json.loads((run / "heldout_epoch001.json").read_text())
        self.assertEqual(set(epoch), {"fsdiff", "none"})
        self.assertEqual(set(epoch["fsdiff"]["by_n"]), {"n1", "n2"})
        from evaluation import plot_few_shot_curves

        plot_few_shot_curves.main(["--runs", str(run), "--output", str(self.root / "heldout_curves")])
        curves = json.loads((self.root / "heldout_curves" / "summary.json").read_text())["heldout_run"]["fsdiff"]
        self.assertEqual(curves["heldout_at_best"], context["branches"]["fsdiff"]["history"][-1]["heldout_dice"])

        extractor = few_shot_eval.TokenExtractor(FakeBackbone(), "cpu", "fp32", 8, 64)
        output = self.root / "heldout_review"
        with patch.object(evaluate_few_shot, "make_extractor", return_value=extractor):
            heldout_missions.main(["--heads", f"a={run}:fsdiff", f"b={run}:none", "--heldout_root", str(heldout),
                                   "--output", str(output), "--n_values", "1", "2", "--episodes", "3",
                                   "--thresholds", "0.3", "0.5", "--bootstrap", "20", "--device", "cpu",
                                   "--precision", "fp32"])
        result = json.loads((output / "summary.json").read_text())
        self.assertEqual(set(result["ladder"]), {"a", "a_n0", "b"})
        self.assertEqual({item["set"] for item in result["sets"].values()}, {"seen", "heldout"})
        row = result["ladder"]["a"]
        for key in ("seen", "heldout", "train_dice", "pathology_val", "seen_by_n", "heldout_by_n"):
            self.assertIn(key, row)
        self.assertTrue(result["ladder"]["a_n0"]["support_free"])
        self.assertEqual(result["sets"]["heldout_run|heldout"]["scenes"], 8)
        self.assertEqual(result["sets"]["heldout_run|seen"]["scenes"], 12)
        for name in ("index.md", "ladder.png"):
            self.assertTrue((output / name).is_file())

    def test_extra_corpus_and_no_change_pairs_train_end_to_end(self):
        import copy as copy_module

        from datasets.test_episodes import build_corpus, build_pair_set
        from training import episode_stats

        extra, pairs = self.root / "extra", self.root / "pairs"
        extra.mkdir()
        pairs.mkdir()
        build_corpus(extra, scenes=6, patients=3, seed=5, first_scene=16, tiers=("T1", "T2", "T1wide"))
        build_pair_set(pairs)
        cfg = copy_module.copy(self.cfg)
        cfg.arms, cfg.epochs, cfg.max_support = ["fsdiff", "none"], 1, 4
        cfg.corpus_tiers, cfg.extra_corpus_roots = ["T1", "T2", "T1wide"], [str(extra)]
        cfg.nochange_root, cfg.empty_support_prob, cfg.nochange_query_share = str(pairs), 0.5, 1.0
        cfg.empty_query_prob = 0.5
        trainer.validate(cfg)
        context = self._context(cfg, run="extra_run")
        self.assertEqual(len(context["corpus"].records), 12 + 6)
        self.assertEqual(context["identity"]["nochange_pairs"]["count"], 4)
        self.assertEqual(len(context["identity"]["extra_corpus_manifests_sha256"]), 1)
        trainer.train(cfg, context)
        self.assertTrue((Path(cfg.run_root) / "best_fsdiff.pt").is_file())
        stats = episode_stats.episode_stats(cfg, episodes=16)["all"]
        self.assertGreater(stats["empty_support_share"], 0)
        self.assertGreater(stats["nochange_query_share"], 0)
        missing = copy_module.copy(cfg)
        missing.nochange_root = None
        with self.assertRaises(ValueError):
            trainer.validate(missing)

    def test_ema_weights_are_validated_saved_and_resumed_exactly(self):
        import copy as copy_module

        from evaluation import diagnose_few_shot

        head = torch.nn.Linear(2, 1)
        branch = dict(head=head, ema=trainer.make_ema(head), ema_updates=0)
        before = branch["ema"].weight.clone()
        with torch.no_grad():
            head.weight.add_(1.0)
        trainer.update_ema(branch, 0.99)  # first update: decay warmed up to min(0.99, 2 / 11)
        torch.testing.assert_close(branch["ema"].weight, before + (1 - 2 / 11))
        self.assertFalse(any(parameter.requires_grad for parameter in branch["ema"].parameters()))

        cfg = copy_module.copy(self.cfg)
        cfg.ema_decay, cfg.arms = 0.9, ["fsdiff", "none"]
        trainer.validate(cfg)
        context = self._context(cfg, run="ema_run")
        trainer.train(cfg, context)
        for name, branch in context["branches"].items():
            self.assertEqual(branch["ema_updates"], cfg.epochs * cfg.episodes_per_epoch)
            self.assertTrue(any(not torch.equal(a, b) for a, b in zip(branch["ema"].state_dict().values(),
                                                                       branch["head"].state_dict().values())))
        heads, _ = diagnose_few_shot.load_heads(cfg, Path(cfg.run_root) / "last.pt")
        for name, head in heads.items():  # diagnose reads the validated (EMA) weights
            for key, value in context["branches"][name]["ema"].state_dict().items():
                torch.testing.assert_close(head.state_dict()[key], value)

        interrupted = self._context(cfg, run="ema_interrupted")
        original, calls = trainer.run_epoch, []

        def stop_second(*args, **kwargs):
            calls.append(1)
            if len(calls) == 2:
                raise KeyboardInterrupt
            return original(*args, **kwargs)

        with patch.object(trainer, "run_epoch", side_effect=stop_second):
            with self.assertRaises(KeyboardInterrupt):
                trainer.train(cfg, interrupted)
        run = Path(cfg.run_root)
        last = torch.load(run / "last.pt", weights_only=False)
        for name in interrupted["branches"]:
            best = torch.load(run / f"best_{name}.pt", weights_only=False)
            self.assertTrue(best["ema"])
            self.assertEqual(best["epoch"], 1)  # saved after epoch 1: the moving average at that point
            for key, value in last["branches"][name]["ema"].items():
                torch.testing.assert_close(best["state_dict"][key], value)
        resumed = self._context(cfg, run="ema_interrupted")
        trainer.train(cfg, resumed, resume=True)
        for name, branch in context["branches"].items():
            self.assertEqual(resumed["branches"][name]["ema_updates"], branch["ema_updates"])
            for part in ("head", "ema"):
                for key, value in branch[part].state_dict().items():
                    torch.testing.assert_close(resumed["branches"][name][part].state_dict()[key], value)

    def test_coarse_union_episodes_train_and_episode_stats(self):
        import copy as copy_module

        from datasets.episodes import LEVELS
        from training import episode_stats

        cfg = copy_module.copy(self.cfg)
        cfg.label_mode, cfg.coarse_prob, cfg.level_weights = "coarse_both", 1.0, [0.2, 0.2, 0.3, 0.3]
        cfg.coarse_variants, cfg.selection_supports = {"ellipse": 1.0}, "ellipse"
        cfg.arms, cfg.epochs = ["fsdiff", "none"], 1
        trainer.validate(cfg)
        context = self._context(cfg, run="coarse_run")
        batch = context["dataset"][0]
        self.assertTrue(batch["coarse"])
        self.assertEqual(batch["coarse_variant"], "ellipse")
        self.assertTrue(set(torch.unique(batch["query_gt"].abs()).tolist()) <= {0.0, 0.5})  # coarse queries too
        summary = trainer.train(cfg, context)
        self.assertEqual(set(summary), {"fsdiff", "none"})
        # Epochs chosen with ellipse supports; the head without supports keeps its own score.
        history = {arm: context["branches"][arm]["history"][-1] for arm in ("fsdiff", "none")}
        self.assertEqual(history["fsdiff"]["selection_score"], history["fsdiff"]["val_ellipse_selection_score"])
        self.assertEqual(history["none"]["selection_score"], history["none"]["val_selection_score"])
        saved = torch.load(Path(cfg.run_root) / "best_fsdiff.pt", weights_only=False)
        self.assertEqual(saved["score"], history["fsdiff"]["val_ellipse_selection_score"])
        broken = copy_module.copy(cfg)
        broken.val_ellipse_check = False  # ellipse selection needs the ellipse-support validation pass
        with self.assertRaises(ValueError):
            trainer.validate(broken)
        stats = episode_stats.episode_stats(cfg, episodes=12)
        self.assertLessEqual(set(stats), {*LEVELS, "all"})
        self.assertEqual((stats["all"]["episodes"], stats["all"]["coarse_share"]), (12, 1.0))
        self.assertTrue(0 < stats["all"]["target_area_mean"] < 1)
        tight = copy_module.copy(cfg)
        tight.label_mode = "tight"
        self.assertEqual(episode_stats.episode_stats(tight, episodes=6)["all"]["coarse_share"], 0.0)
        validation = episode_stats.val_stats(cfg, cfg.run_root, 8)
        self.assertEqual(validation["queries"], 8)
        self.assertGreater(validation["target_area_mean"], 0)

    def test_manifest_queries_once_per_draw_and_disjoint_supports(self):
        from datasets.image_store import build_pair_store

        store = build_pair_store(str(self.root / "val"), "val", self.root / "val_store")
        files = few_shot_eval.SyntheticPairSource(str(self.root / "val"), "val")
        stored = few_shot_eval.SyntheticPairSource(str(self.root / "val"), "val", str(store))
        key = files.dataset.records[3]["pair_id"]
        for a, b in zip(files.item(key), stored.item(key)):
            torch.testing.assert_close(a.float(), b.float(), atol=2e-3, rtol=0)
        manifest = few_shot_manifests.synthetic_manifest(str(self.root / "val"), "val", selection=False, seed=3,
                                                         n_values=(1, 4), draws=3, groups=2, nuisance_per_task=2)
        written = few_shot_manifests.write_manifest(manifest, self.root / "m.json")
        self.assertEqual(few_shot_manifests.read_manifest(written)["meta"]["sha256"], manifest["meta"]["sha256"])
        patient = lambda key: key.split("_")[0]
        seen = {}
        for entry in manifest["entries"]:
            self.assertFalse({patient(key) for key in entry["support"]} & {patient(key) for key in entry["queries"]})
            for key in entry["queries"]:
                seen[(entry["task"], entry["n"], entry["draw"], key)] = seen.get(
                    (entry["task"], entry["n"], entry["draw"], key), 0) + 1
        self.assertEqual(set(seen.values()), {1})
        self.assertEqual(len({key[3] for key in seen}), 12)

    def test_icu_manifest_keeps_a_patients_pairs_out_of_each_others_supports(self):
        from evaluation.evaluate_clinical import icu_patient, icu_patients

        self.assertIsNone(icu_patients(FakeICU().cases))
        names = {"pair1": ("26A", "26B"), "pair2": ("26B", "26C"), "pair3": ("C_E1", "C_E2"), "pair4": ("AA1", "AA2"),
                 "pair5": ("A5", "A6"), "pair6": ("A6", "A7"), "pair7": ("p2_1", "p2_3"), "pair8": ("p2_3", "p2_4"),
                 "pair9": ("P99_1", "P99_2"), "pair10": ("9A", "9B"), "pair11": ("A1", "A2"), "pair12": ("E1", "E2")}
        patients = icu_patients({key: dict(pair_id=key, prior=f"/d/{a}.nii.gz", current=f"/d/{b}.nii.gz")
                                 for key, (a, b) in names.items()})
        self.assertEqual([patients[key] for key in ("pair2", "pair3", "pair4", "pair6", "pair8", "pair9", "pair11")],
                         ["26", "C_E", "AA", "A", "p2", "P99", "A"])
        with self.assertRaises(ValueError):
            icu_patient(dict(pair_id="pairX", prior="/d/A1.nii.gz", current="/d/AA2.nii.gz"))
        pairs = sorted(names)
        manifest = few_shot_manifests.icu_manifest(pairs, pairs, patients=patients, n_values=(4,), draws=6, groups=3,
                                                   seed=0)
        for entry in manifest["entries"]:
            self.assertFalse({patients[key] for key in entry["support"]} & {patients[key] for key in entry["queries"]})

    def test_union_supports_give_both_signs_where_clinicians_disagree(self):
        from evaluation import icu_support_study
        from models.few_shot_head import grid_labels

        class Disagreeing:
            readers, rotation_k, flip, consensus_k, cases = ("r1", "r2", "r3"), 0, False, 3, {"pair0": 0}

            def load(self, key):
                masks = {reader: (np.zeros((256, 256), bool), np.zeros((256, 256), bool)) for reader in self.readers}
                masks["r1"][0][20:80, 20:236] = masks["r2"][1][20:80, 20:236] = True  # tie: 1 vs 1
                masks["r1"][0][140:220, 20:236] = masks["r2"][0][140:220, 20:236] = True  # 2 appearance
                masks["r3"][1][140:220, 20:236] = True  # vs 1 disappearance
                image = torch.zeros(1, 512, 512)
                return dict(images=(image, image), annotations=masks, shape=(256, 256))

        source = icu_support_study.SupportModes(Disagreeing())

        def cells(mode):
            _, _, signed, ignore = source.item("pair0", mode)
            labels = grid_labels(signed[None], ignore[None], grid=37)[0].reshape(37, 37, 3)
            return labels[5:10, 5:32], labels[22:31, 5:32]  # cells inside the tie / majority regions

        tie, majority = cells("consensus_1")
        self.assertTrue(torch.all(tie[..., 0] == 1) and torch.all(majority[..., 0] == 1))  # the holes
        tie, majority = cells("majority_1")
        self.assertAlmostEqual(tie[..., 1].mean().item(), 0.5, delta=0.03)
        self.assertAlmostEqual(tie[..., 2].mean().item(), 0.5, delta=0.03)
        self.assertTrue(torch.all(majority[..., 1] == 1))
        tie, majority = cells("split_1")
        self.assertAlmostEqual(tie[..., 1].mean().item(), 0.5, delta=0.03)
        self.assertAlmostEqual(majority[..., 1].mean().item(), 2 / 3, delta=0.03)
        self.assertTrue(torch.all(tie[..., 0] == 0) and torch.all(majority[..., 0] == 0))

    def test_synthetic_runner_scores_training_free_and_zero_shot(self):
        manifest = few_shot_manifests.synthetic_manifest(str(self.root / "val"), "val", selection=True, seed=0,
                                                         n_values=(1, 2), draws=2, groups=2, max_queries=4,
                                                         nuisance_per_task=2)
        source = few_shot_eval.SyntheticPairSource(str(self.root / "val"), "val")
        extractor = few_shot_eval.TokenExtractor(FakeBackbone(), "cpu", "fp32", 8, cache_items=64)
        head = trainer.FewShotChangeHead(**trainer.head_spec(self.cfg, "none")["kwargs"])
        predictors = dict(build_baselines(), zero=few_shot_eval.HeadPredictor(head, uses_support=False))
        result = few_shot_eval.run_synthetic(manifest, source, extractor, predictors, shuffle_check=True)
        summary = result["summary"]
        for name in ("training_free_prototype", "training_free_knn"):
            self.assertIn("n2_gt0.001", summary[name])
            self.assertGreaterEqual(summary[name]["selection_score"], 0)
        self.assertEqual(sorted(key for key in summary["zero"] if key.startswith("n")), ["n0_gt0.001", "n0_gt0.05"])
        self.assertTrue(any(key.startswith("training_free_prototype|") for key in result["nuisance_fp_area"]))


class FewShotLossTests(unittest.TestCase):
    def test_sign_audit_counts_label_conflicts_and_mission_mixing(self):
        import tempfile

        from training import sign_audit

        def change(family, tier, mode, bright, dark):
            sign = "positive" if bright >= dark else "negative"
            return dict(family=family, tier=tier, compartment="lungs", timepoint=mode, realized=True, params={},
                        positive_area=bright, negative_area=dark, gt_sign=sign)

        scenes = [("p0", change("t1_grow", "T1", "appear", 80, 20)), ("p1", change("t1_grow", "T1", "resolve", 0, 100)),
                  ("p0", change("bulla", "T2", "appear", 0, 50)), ("p1", change("bulla", "T2", "appear", 0, 50)),
                  ("p1", dict(change("mediastinal_shift", "T2", "appear", 50, 40), gt_sign="mixed",
                              compartment="mediastinum"))]
        with tempfile.TemporaryDirectory() as folder:
            Path(folder, "manifest_scenes.jsonl").write_text("\n".join(json.dumps(dict(
                patient_key=patient, split="train", corpus_tiers=["T1", "T2"], changes=[item]))
                for patient, item in scenes) + "\n")
            loaded, missing = sign_audit.load_scenes(folder, [str(Path(folder) / "absent")], ["T1", "T2"])
        self.assertEqual((len(loaded), len(missing)), (5, 1))
        weights = [0.25] * 4
        density = sign_audit.audit(loaded, "density", {"bulla"}, weights)
        self.assertAlmostEqual(density["families"]["T1|t1_grow|appear"]["appearance_conflict"], 0.2)  # darker part
        self.assertAlmostEqual(density["families"]["T2|bulla|appear"]["appearance_conflict"], 1.0)  # new air = darker
        self.assertEqual(density["summary"]["image_conflict"], 0.0)  # density labels follow the image by definition
        meaning = sign_audit.audit(loaded, "meaning", {"bulla"}, weights)
        self.assertAlmostEqual(meaning["families"]["T2|bulla|appear"]["image_conflict"], 1.0)
        # "lungs, positive": the grow change's 80 brighter + labels and the bullae's 100 darker + labels (and 20 - )
        self.assertAlmostEqual(meaning["missions"]["compartment|None|lungs|positive"]["image_mixing"], 80 / 200)
        everything = sign_audit.audit(loaded, "meaning_all", set(), weights)
        self.assertEqual(everything["summary"]["appearance_conflict"], 0.0)
        # pure: missions split by appearance direction; the lung growth (dense) and the bullae (lucent) separate,
        # and the two-sided shift is no mission.
        pure = sign_audit.audit(loaded, "pure", set(), weights)
        self.assertEqual(pure["changes"], dict(realized=5, not_labeled=1))
        self.assertAlmostEqual(pure["missions"]["compartment|None|lungs|positive|lucent"]["image_mixing"], 0.0)
        self.assertAlmostEqual(pure["missions"]["family|t1_grow|None|None|dense"]["image_mixing"], 20 / 200)
        self.assertEqual(pure["summary"]["appearance_conflict"], 0.0)

    def test_v2_v3_configs_inherit_run3(self):
        import subprocess
        import sys

        root = Path(trainer.ROOT) / "configs"
        base = trainer.load_config(root / "few_shot_6_9_12.yaml")
        for name, values in (("few_shot_6_9_12_v2_continuous.yaml", "continuous"),
                             ("few_shot_6_9_12_v3_mixed.yaml", "mixed")):
            cfg = trainer.load_config(root / name)
            self.assertEqual(cfg.label_values, values)
            self.assertNotEqual(cfg.run_root, base.run_root)
            for key in ("arms", "semantic_families", "epochs", "w_dice", "max_support", "corpus_root"):
                self.assertEqual(getattr(cfg, key), getattr(base, key))
            self.assertEqual(trainer.head_spec(cfg, "dcama")["kwargs"]["label_channels"], 6)
        self.assertEqual(base.label_values, "boolean")
        self.assertEqual(trainer.head_spec(base, "dcama")["kwargs"]["label_channels"], 3)
        run2 = trainer.load_config(root / "few_shot_6_9_12_run2_density.yaml")
        self.assertEqual((len(run2.arms), run2.semantic_families, run2.label_values), (8, [], "boolean"))
        combined = trainer.load_config(root / "few_shot_6_9_12_combined.yaml")
        names = [name for name, _, _ in trainer.branch_list(combined)]
        self.assertEqual(len(names), 10)
        self.assertEqual({values for _, _, values in trainer.branch_list(combined)}, {"boolean", "continuous", "mixed"})
        self.assertEqual(combined.semantic_families, base.semantic_families)
        self.assertNotEqual(combined.run_root, base.run_root)
        run6 = trainer.load_config(root / "few_shot_6_9_12_run6_coarse_union.yaml")
        self.assertEqual((run6.label_mode, run6.coarse_prob, run6.level_weights, run6.epochs, run6.ema_decay),
                         ("coarse_both", 0.5, [0.2, 0.2, 0.3, 0.3], 16, 0.9995))
        self.assertEqual([name for name, _, _ in trainer.branch_list(run6)],
                         ["dcama_mixed", "dcama_continuous", "memory_continuous", "none_boolean"])
        combined_branches = trainer.branch_list(combined)
        self.assertTrue(all(branch in combined_branches for branch in trainer.branch_list(run6)))
        for key in ("semantic_families", "w_dice", "max_support", "continuous_prob", "w_magnitude"):
            self.assertEqual(getattr(run6, key), getattr(combined, key))
        self.assertEqual(combined.ema_decay, 0.0)
        run7 = trainer.load_config(root / "few_shot_6_9_12_run7_wide_empty.yaml")
        self.assertEqual((run7.corpus_tiers, run7.empty_support_prob, run7.nochange_query_share),
                         (["T1", "T2", "T1wide", "T2near"], 0.05, 0.5))
        self.assertEqual(run7.nochange_root, run7.val_dataset_root)  # train split of the same pair set
        # Run 7: run 2's recipe (exact labels, run 2's mission weights, boolean heads) with "pure missions" labels and EMA.
        self.assertEqual([name for name, _, _ in trainer.branch_list(run7)], ["fsdiff", "memory", "dcama", "none"])
        for key in ("label_mode", "level_weights", "label_values", "w_dice", "max_support"):
            self.assertEqual(getattr(run7, key), getattr(run2, key))
        self.assertEqual((run7.label_rule, run7.semantic_families, run7.label_mode, run7.ema_decay, run7.epochs),
                         ("pure", [], "tight", 0.9995, 20))
        self.assertEqual((run2.label_rule, run6.label_rule), ("semantic", "semantic"))  # earlier runs unchanged
        with self.assertRaises(ValueError):  # pure labels every family: no semantic_families on top
            trainer.load_config(root / "few_shot_6_9_12_run7_wide_empty.yaml", semantic_families=["bulla"])
        self.assertEqual(trainer.episode_config(run7).label_mode, "tight")
        from data_generation import supervoxel_tasks
        self.assertEqual(sorted(run6.semantic_families), supervoxel_tasks.family_names(("T2",)))
        ablation = trainer.load_config(root / "few_shot_6_9_12_run7_no_t2near.yaml")
        self.assertEqual(ablation.corpus_tiers, ["T1", "T2", "T1wide"])
        for key in ("empty_support_prob", "nochange_query_share", "extra_corpus_roots", "epochs", "arms"):
            self.assertEqual(getattr(ablation, key), getattr(run7, key))
        ellipse = trainer.load_config(root / "few_shot_6_9_12_run7_ellipse.yaml")
        self.assertEqual((ellipse.label_mode, ellipse.coarse_prob, ellipse.coarse_variants, ellipse.selection_supports),
                         ("coarse_both", 1.0, {"ellipse": 1.0}, "ellipse"))
        self.assertEqual(trainer.episode_config(ellipse).coarse_variants, {"ellipse": 1.0})
        self.assertEqual((run7.coarse_variants, run7.selection_supports), (None, "exact"))
        self.assertEqual(trainer.episode_config(ellipse).label_mode, "coarse_both")
        for key in ("label_rule", "corpus_tiers", "level_weights", "label_values", "empty_support_prob",
                    "nochange_query_share", "extra_corpus_roots", "epochs", "arms", "ema_decay", "w_dice"):
            self.assertEqual(getattr(ellipse, key), getattr(run7, key))  # only the labels differ from run 7
        self.assertEqual(len({run2.run_root, run6.run_root, run7.run_root, ablation.run_root, ellipse.run_root}), 5)
        # Current-only fusion: run 7 with one FSDiff head whose spec carries the fusion; run 7's spec is unchanged.
        current = trainer.load_config(root / "few_shot_6_9_12_run7_current.yaml")
        self.assertEqual((current.arms, current.patch_fusion, current.global_change),
                         (["fsdiff"], "current_conditioned", "difference"))
        for key in ("label_rule", "corpus_tiers", "level_weights", "label_values", "label_mode", "empty_support_prob",
                    "nochange_query_share", "extra_corpus_roots", "epochs", "ema_decay", "seed", "max_support"):
            self.assertEqual(getattr(current, key), getattr(run7, key))
        self.assertEqual(trainer.head_spec(current, "fsdiff")["kwargs"]["patch_fusion"], "current_conditioned")
        self.assertNotIn("global_change", trainer.head_spec(current, "fsdiff")["kwargs"])
        self.assertFalse({"patch_fusion", "global_change"} & set(trainer.head_spec(run7, "fsdiff")["kwargs"]))
        self.assertNotIn(current.run_root, (run7.run_root, ellipse.run_root))
        self.assertNotIn(run6.run_root, (base.run_root, combined.run_root))
        self.assertEqual(trainer.episode_config(run6).label_mode, "coarse_both")
        printed = subprocess.run([sys.executable, "-m", "training.config_yaml",
                                  str(root / "few_shot_6_9_12_v3_mixed.yaml"), "corpus_root"],
                                 capture_output=True, text=True, cwd=trainer.ROOT, check=True).stdout.strip()
        self.assertEqual(printed, base.corpus_root)  # launcher value() reads inherited keys

    def test_dice_term_rewards_confident_maps_and_respects_ignore(self):
        from losses.few_shot_losses import masked_three_class_loss

        target = torch.zeros(2, 1, 32, 32)
        target[:, :, 4:8, 4:8] = 0.3  # ~1.6% positive foreground, one sign only (as in fine tasks)

        def logits(inside_positive):
            values = torch.zeros(2, 3, 32, 32)
            values[:, 0] = 8.0
            values[:, 1, 4:8, 4:8] = inside_positive
            return values

        hedged, confident = logits(7.6), logits(14.0)  # p(+) ~0.40 vs ~0.998 on the change
        _, hedged_parts = masked_three_class_loss(hedged, target, w_dice=1.0)
        _, confident_parts = masked_three_class_loss(confident, target, w_dice=1.0)
        self.assertGreater(hedged_parts["dice"], confident_parts["dice"] + 0.1)
        self.assertLess(confident_parts["dice"], 0.55)  # absent negative class adds a constant ~0.5
        ignore = torch.zeros_like(target, dtype=torch.bool)
        noisy = logits(14.0)
        noisy[:, 1, 20:28, 20:28] = 14.0  # confident false positive ...
        ignore[:, :, 20:28, 20:28] = True  # ... inside ignored pixels
        _, ignored_parts = masked_three_class_loss(noisy, target, ignore, w_dice=1.0)
        _, clean_parts = masked_three_class_loss(confident, target, ignore, w_dice=1.0)
        self.assertAlmostEqual(ignored_parts["dice"], clean_parts["dice"], places=6)
        self.assertAlmostEqual(ignored_parts["ce"], clean_parts["ce"], places=6)
        empty_loss, _ = masked_three_class_loss(logits(-5.0), torch.zeros_like(target), w_dice=1.0)
        self.assertTrue(torch.isfinite(empty_loss))


class ICUScoringTests(unittest.TestCase):
    def test_training_free_predictors_transfer_support_labels(self):
        from models.few_shot_head import grid_labels

        generator = torch.Generator().manual_seed(0)

        def pair(changed, sign):
            prior = torch.randn(1, GRID * GRID, 3 * DIM, generator=generator)
            current = prior + 0.3 * torch.randn(prior.shape, generator=generator)
            direction = torch.zeros(3 * DIM)
            direction[::DIM] = 1.0
            current[0, changed] = prior[0, changed] + sign * 8 * direction
            return prior, current

        supports = [pair([7, 8, 13], 1), pair([20, 21], 1)]
        support_gt = torch.zeros(2, 1, GRID * 10, GRID * 10)
        for index, tokens in enumerate(([7, 8, 13], [20, 21])):
            for token in tokens:
                row, column = divmod(token, GRID)
                support_gt[index, 0, row * 10:(row + 1) * 10, column * 10:(column + 1) * 10] = 0.3
        labels = grid_labels(support_gt, grid=GRID)
        support = (torch.cat([item[0] for item in supports]), torch.cat([item[1] for item in supports]))
        prior, current = pair([27, 28], 1)
        query = (prior, current, prior.mean(1), current.mean(1))
        for name, predictor in build_baselines().items():
            prediction = predictor(query, support, labels)
            self.assertEqual(prediction.shape, (1, 1, 512, 512))
            row, column = divmod(27, GRID)
            cell = 512 / GRID
            center = prediction[0, 0, int((row + 0.5) * cell), int((column + 0.5) * cell)]
            self.assertGreater(float(center), 0.5)
            self.assertGreater(float(center), float(prediction[0, 0, 5, 5]) + 0.2)
            if name.endswith("knn"):
                self.assertLess(float(prediction[0, 0, 5, 5]), 0.5)

    def test_icu_breakdown_pair_stats(self):
        from evaluation import icu_breakdown

        marked = np.zeros((40, 40), bool)
        marked[5:15, 5:15] = True
        empty = np.zeros_like(marked)
        native = np.zeros((40, 40), np.float32)
        native[5:15, 5:15], native[30:35, 30:35] = 0.9, -0.9  # one region on the mark, one off any mark
        annotations = [(marked, empty)] * 3
        row = icu_breakdown.pair_stats(native, annotations, cc_cutoff=0)
        reference, _ = few_shot_eval.icu_terms(native, annotations, 0.75, 0)  # same counts as the review's scorer
        np.testing.assert_array_equal(row["terms"]["0.75"], reference)
        np.testing.assert_array_equal(row["terms"]["peak x0.5"], reference)  # map / peak 0.9 -> +-1
        self.assertAlmostEqual(row["f1"]["0.75"], 2 / 3)  # (1 + 1 matched) / (2 predicted + 1 reference)
        self.assertEqual((row["regions"], row["sign_pixels"], row["sign_agree_pixels"]), (2, 100, 100))
        self.assertEqual((row["scored_pixels"], row["scored_in_marks"]), (125, 100))
        self.assertAlmostEqual(row["inside_frac@0.75"], 1.0)
        self.assertAlmostEqual(row["outside_frac@0.75"], 25 / (1600 - 100))
        native[5:15, 5:15] = -0.9  # the same place with the wrong sign: no match, no sign agreement
        flipped = icu_breakdown.pair_stats(native, annotations, cc_cutoff=0)
        self.assertEqual((flipped["f1"]["0.75"], flipped["sign_agree_pixels"]), (0.0, 0))
        summary = icu_breakdown.aggregate([row, flipped])
        self.assertAlmostEqual(summary["f1"]["0.75"], 2 / 6)  # pooled over the pairs: (1 + 1) / (4 + 2)
        self.assertAlmostEqual(summary["sign_agreement"], 0.5)
        self.assertEqual((summary["positive_regions"], summary["negative_regions"]), (1, 3))
        self.assertEqual(icu_breakdown.parse_heads(["x=/runs/r2:fsdiff", "r3:dcama"], "/base"),
                         [("x", Path("/runs/r2"), "fsdiff"), ("r3:dcama", Path("/base/r3"), "dcama")])

    def test_vector_scores_match_presentation_scores(self):
        from evaluation.rescore_subset_clinical_many import scores

        rng = np.random.default_rng(0)
        for _ in range(50):
            terms = rng.integers(0, 6, 6)
            expected = scores(terms)
            actual = few_shot_eval.vector_scores(terms[None])
            for metric in few_shot_eval.METRICS:
                if expected[metric] is None:
                    self.assertTrue(np.isnan(actual[metric][0]))
                else:
                    self.assertAlmostEqual(float(actual[metric][0]), expected[metric])

    def test_cross_validated_selection_scores_each_group_with_a_setting_chosen_elsewhere(self):
        from evaluation import icu_support_study

        perfect, missed = [1, 1, 1, 1, 1, 1], [1, 1, 0, 0, 0, 0]  # one-to-many F1 1 and 0
        group = np.array([0, 0, 1, 1])

        def terms(rows):  # [draws 1, pairs, references (reader, consensus), 6]
            return np.array([[[row, row] for row in rows]])

        # Each setting is perfect on one group only: 0.5 on all pairs, but every held-out group gets the setting
        # that was best on the other group, so the choice is worth nothing.
        crossed = dict(a=terms([perfect, perfect, missed, missed]), b=terms([missed, missed, perfect, perfect]))
        result = icu_support_study.cross_validated_selection(crossed, group, [0])
        self.assertEqual((result["f1"], result["in_sample_f1"], result["optimism"]), (0.0, 0.5, 0.5))
        self.assertEqual(result["choices"], {0: "b", 1: "a"})
        # A setting that is better everywhere is chosen in every fold and keeps its F1.
        uniform = dict(a=terms([missed, perfect, missed, perfect]), b=terms([perfect] * 4))
        result = icu_support_study.cross_validated_selection(uniform, group, [0], weights=np.ones((3, 4)))
        self.assertEqual((result["f1"], result["choices"], result["optimism"]), (1.0, {0: "b", 1: "b"}, 0.0))
        np.testing.assert_allclose(result["samples"], 1.0)  # unit weights repeat the point estimate
        bootstrap = icu_support_study.cross_validated_selection(crossed, group, [0], weights=np.ones((2, 4)))
        np.testing.assert_allclose(bootstrap["samples"], 0.0)

    def test_icu_terms_and_summary_with_draws_ensemble_and_bootstrap(self):
        reference = np.zeros((300, 300), bool)
        reference[50:120, 50:120] = True
        references = [(reference, np.zeros_like(reference))] * 2 + [(reference, np.zeros_like(reference))]
        scores = np.zeros((300, 300), np.float32)
        scores[60:130, 60:130] = 0.9
        terms, area = few_shot_eval.icu_terms(scores, references)
        self.assertEqual(terms.shape, (3, 2, 6))
        self.assertEqual(few_shot_eval.vector_scores(terms[0].sum(0))["one_to_many"], 1.0)
        pairs = ["a", "b", "c"]
        perfect = {key: terms for key in pairs}
        empty_terms, _ = few_shot_eval.icu_terms(np.zeros_like(scores), references)
        run = dict(pairs=pairs, reference_names=["r1", "r2", "consensus"], results=dict(
            model={(4, 0): perfect, (4, 1): {key: empty_terms for key in pairs}, (4, "ensemble"): perfect},
            zero={(0, 0): {key: empty_terms for key in pairs}}))
        summary = few_shot_eval.summarize_icu(run, bootstrap=200)
        row = summary["model|n4"]
        self.assertAlmostEqual(row["draws"]["one_to_many"]["mean"], 0.5)
        self.assertEqual(row["draws"]["draws"], 2)
        self.assertEqual(row["ensemble"]["one_to_many"]["mean"], 1.0)
        self.assertEqual(len(row["draws"]["one_to_many"]["ci95"]), 2)
        difference = few_shot_eval.paired_difference(run, "model", "zero", 4, bootstrap=100)
        self.assertAlmostEqual(difference["difference"], 0.5)


if __name__ == "__main__":
    unittest.main()
