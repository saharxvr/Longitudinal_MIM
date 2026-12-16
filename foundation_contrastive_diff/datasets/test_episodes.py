"""Selective episodes: task targets, distractor ignore, patient-disjoint supports, coarse labels."""

import json
import tempfile
import unittest
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

from data_generation.supervoxel_render import fit_ellipses
from datasets import episodes
from datasets.image_store import build_scene_store

FAMILIES = (("nodule", "lungs"), ("heart_resize", "heart"), ("free_air", "sub_diaphragm"))


def square(row, column, value, size=40):
    signed = np.zeros((512, 512), np.float32)
    signed[row:row + size, column:column + size] = value
    return signed


def build_corpus(root, scenes=18, patients=6, seed=0, first_scene=0, tiers=("T1", "T2"), split="train"):
    rng = np.random.default_rng(seed)
    lines = []
    for index in range(scenes):
        patient = f"p{index % patients}"
        scene = f"scene{first_scene:04d}"
        folder = root / f"case{index}" / scene
        folder.mkdir(parents=True)
        for name in ("prior", "current"):
            nib.save(nib.Nifti1Image(rng.random((512, 512)).astype(np.float32), np.eye(4)),
                     str(folder / f"{name}.nii.gz"))
        count = 1 + index % 3
        maps, changes = [], []
        for position in range(count):
            family, compartment = FAMILIES[(index + position) % len(FAMILIES)]
            sign = 1 if (index + position) % 2 == 0 else -1
            maps.append(square(60 + 130 * position, 60 + 20 * (index % 5), 0.2 * sign))
            changes.append(dict(index=position, family=family, compartment=compartment, tier="T2",
                                gt_sign="positive" if sign > 0 else "negative", realized=True))
        maps = np.stack(maps)
        np.savez_compressed(folder / "changes.npz", maps=maps.astype(np.float16))
        (folder / "ellipses.json").write_text(json.dumps([fit_ellipses(item) for item in maps]))
        lines.append(json.dumps(dict(
            scene_id=f"case{index}/{scene}", scene_dir=f"case{index}/{scene}", case=f"case{index}",
            patient_key=patient, split=split, corpus_tiers=list(tiers), changes=changes,
            num_changes=count, realized_changes=count,
            files=dict(prior="prior.nii.gz", current="current.nii.gz", changes="changes.npz",
                       ellipses="ellipses.json"))))
    (root / "manifest_scenes.jsonl").write_text("\n".join(lines) + "\n")


def build_pair_set(root, entries=(("p0", "train", "none"), ("p1", "train", "none"), ("x7", "train", "none"),
                                  ("x8", "train", "none"), ("p3", "train", "consolidation"),
                                  ("v1", "val", "none")), seed=2):
    """A tiny pathology pair set (manifest_split.jsonl + NIfTIs): (patient, split, anomaly) per pair."""
    rng = np.random.default_rng(seed)
    lines = []
    for index, (patient, split, anomaly) in enumerate(entries):
        pair_id = f"{patient}_{index}/pair0"
        folder = root / pair_id
        folder.mkdir(parents=True)
        base = rng.random((512, 512)).astype(np.float32)
        gt = square(200, 200, 0.2, 60) if anomaly != "none" else np.zeros((512, 512), np.float32)
        for name, array in (("prior", base), ("current", base + gt), ("diff_map", gt)):
            nib.save(nib.Nifti1Image(array, np.eye(4)), str(folder / f"{name}.nii.gz"))
        lines.append(dict(pair_id=pair_id, case=patient, patient_key=patient, split=split, change_group_id=pair_id,
                          effective_anomaly_type=anomaly, anomaly_type=anomaly,
                          direction="none" if anomaly == "none" else "appearance", realized_change=anomaly != "none"))
    (root / "manifest_split.jsonl").write_text("\n".join(json.dumps(line) for line in lines) + "\n")


class EpisodeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        cls.root = Path(cls.folder.name)
        build_corpus(cls.root)
        cls.corpus = episodes.SceneCorpus(cls.root)

    @classmethod
    def tearDownClass(cls):
        cls.folder.cleanup()

    def test_held_out_scenes_and_fixed_episodes(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            build_corpus(root, scenes=12, patients=6, seed=3, split="val")
            with self.assertRaises(ValueError):
                episodes.SceneCorpus(root)  # a held-out corpus has no training scenes
            held = episodes.SceneCorpus(root, split="val")
            config = episodes.EpisodeConfig(max_support=4, queries=2)

            def described(seed):
                return [episodes.describe_episode(held, item)
                        for item in episodes.fixed_episodes(held, config, (1, 4), per_n=6, seed=seed)]

            items = episodes.fixed_episodes(held, config, (1, 4), per_n=6, seed=1)
            self.assertEqual(described(1), [episodes.describe_episode(held, item) for item in items])
            self.assertNotEqual(described(1), described(2))
            self.assertEqual([item["n"] for item in items], [1] * 6 + [4] * 6)
            for item in items:
                episode = item["episode"]
                self.assertLessEqual(len(episode["supports"]), item["n"])
                self.assertFalse({held.patients[row] for row in episode["supports"]}
                                 & {held.patients[row] for row in episode["queries"]})

    def test_task_target_marks_only_tau_and_ignores_opposite_overlap(self):
        maps = torch.from_numpy(np.stack([square(10, 10, 0.3), square(30, 30, -0.4), square(200, 200, 0.2)]))
        changes = [dict(family="a", compartment="x", gt_sign="positive", realized=True),
                   dict(family="b", compartment="x", gt_sign="negative", realized=True),
                   dict(family="a", compartment="y", gt_sign="positive", realized=True)]
        task = episodes.Task("family", family="a")
        target, ignore, everything, _ = episodes.task_target(maps, changes, task)
        self.assertTrue(bool((target[200:240, 200:240] > 0).all()))
        self.assertTrue(bool(ignore[30:50, 30:50].all()))
        self.assertFalse(bool(ignore[10:30, 10:30].any()))
        self.assertTrue(bool((target[60:70, 60:70] == 0).all()))
        self.assertLess(float(everything[60:70, 60:70].min()), 0)

    def test_sampler_supports_disjoint_patients_and_contain_task(self):
        config = episodes.EpisodeConfig(max_support=4, queries=3, empty_query_prob=0.3)
        sampler = episodes.EpisodeSampler(self.corpus, config)
        rng = np.random.default_rng(0)
        for _ in range(40):
            episode = sampler.sample(rng)
            task = episode["task"]
            query_patients = {self.corpus.patients[row] for row in episode["queries"]}
            self.assertFalse(query_patients & {self.corpus.patients[row] for row in episode["supports"]})
            self.assertLessEqual(len(episode["supports"]), 4)
            if task.level != "any":
                self.assertGreaterEqual(len(episode["supports"]), 1)
            for row in episode["supports"]:
                self.assertTrue(any(task.matches(change) for change in self.corpus.records[row]["changes"]))

    def test_materialized_episode_shapes_orientation_and_determinism(self):
        config = episodes.EpisodeConfig(max_support=3, queries=2)
        dataset = episodes.EpisodeDataset(self.corpus, config, episodes_per_epoch=5, seed=7)
        first, again = dataset[2], dataset[2]
        self.assertEqual(first["support_ids"], again["support_ids"])
        torch.testing.assert_close(first["query_gt"], again["query_gt"])
        self.assertEqual(first["query_prior"].shape, (2, 1, 512, 512))
        self.assertEqual(first["support_gt"].shape[0], first["n"])
        self.assertEqual(first["query_ignore"].dtype, torch.bool)
        dataset.set_epoch(1)
        self.assertNotEqual([dataset[index]["query_ids"] for index in range(5)],
                            [first["query_ids"]] + [None] * 4)
        row = self.corpus.records.index(next(r for r in self.corpus.records if r["scene_id"] == first["query_ids"][0]))
        raw = episodes.task_target(self.corpus.maps(row), self.corpus.records[row]["changes"],
                                   self.corpus.tasks[first["task"]])[0]
        torch.testing.assert_close(first["query_gt"][0, 0], episodes.orient(config, raw[None])[0])

    def test_coarse_supports_with_tight_queries(self):
        config = episodes.EpisodeConfig(max_support=3, queries=2, label_mode="coarse_support", coarse_prob=1.0)
        sampler = episodes.EpisodeSampler(self.corpus, config)
        rng = np.random.default_rng(3)
        episode = sampler.sample(rng, support_size=2)
        episode["coarse_variant"] = "ellipse"
        batch = episodes.materialize(self.corpus, episode, config, rng)
        self.assertTrue(batch["coarse"])
        support = batch["support_gt"]
        self.assertTrue(set(torch.unique(support.abs()).tolist()) <= {0.0, 0.5})
        self.assertLess(float(batch["query_gt"].abs().max()), 0.25)
        tight = episodes.EpisodeConfig(max_support=3, queries=2)
        reference = episodes.materialize(self.corpus, dict(episode, coarse=False, coarse_variant=None), tight, rng)
        covered = ((support != 0) | (reference["support_gt"] == 0)).float().mean()
        self.assertGreater(float(covered), 0.999)
        for variant in ("bbox", "dilate", "erode", "drop"):
            target, ignore = episodes.coarse_target(
                torch.from_numpy(square(50, 50, 0.3)), [fit_ellipses(square(50, 50, 0.3))],
                [dict(family="a", gt_sign="positive", realized=True)], episodes.Task("any"), variant, rng)
            self.assertEqual(target.shape, (512, 512))
            self.assertFalse(bool(ignore.any()))

    def test_ellipse_only_labels_keep_the_tight_episodes(self):
        tight = episodes.EpisodeConfig(max_support=3, queries=2)
        ellipse = episodes.EpisodeConfig(max_support=3, queries=2, label_mode="coarse_both", coarse_prob=1.0,
                                         coarse_variants={"ellipse": 1.0})
        for index in range(20):
            plain = episodes.EpisodeSampler(self.corpus, tight).sample(np.random.default_rng([9, index]))
            coarse = episodes.EpisodeSampler(self.corpus, ellipse).sample(np.random.default_rng([9, index]))
            self.assertEqual((coarse["coarse"], coarse["coarse_variant"]), (True, "ellipse"))
            self.assertEqual((coarse["task"].key, coarse["supports"], coarse["queries"]),
                             (plain["task"].key, plain["supports"], plain["queries"]))
        for invalid in ({}, {"circle": 1.0}, {"ellipse": 0.0}):
            with self.assertRaises(ValueError):
                episodes.EpisodeConfig(label_mode="coarse_both", coarse_variants=invalid).validate()

    def test_label_value_styles_per_episode(self):
        def episodes_for(values, prob=0.5):
            config = episodes.EpisodeConfig(max_support=3, queries=2, label_values=values, continuous_prob=prob)
            sampler = episodes.EpisodeSampler(self.corpus, config)
            return [sampler.sample(np.random.default_rng([5, index])) for index in range(40)]

        boolean, continuous, mixed = episodes_for("boolean"), episodes_for("continuous"), episodes_for("mixed")
        self.assertEqual({episode["style"] for episode in boolean}, {"boolean"})
        self.assertEqual({episode["style"] for episode in continuous}, {"continuous"})
        self.assertEqual({episode["style"] for episode in mixed}, {"boolean", "continuous"})
        for first, second in zip(boolean, continuous):  # the style never changes which episode is drawn
            self.assertEqual((first["supports"], first["queries"]), (second["supports"], second["queries"]))
        batch = episodes.materialize(self.corpus, mixed[0], episodes.EpisodeConfig(label_values="mixed"),
                                     np.random.default_rng(0))
        self.assertEqual(batch["style"], mixed[0]["style"])
        with self.assertRaises(ValueError):
            episodes.EpisodeConfig(label_values="graded").validate()

    def test_semantic_families_label_air_findings_by_appearance(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            build_corpus(root)
            path = root / "manifest_scenes.jsonl"
            records = [json.loads(line) for line in path.read_text().splitlines()]
            modes = ("appear", "resolve", "progress", "regress")
            for index, record in enumerate(records):
                for change in record["changes"]:
                    change["timepoint"] = modes[index % 4]
                    if change["family"] == "heart_resize":
                        change["params"] = dict(scale=0.9 if (index // 4) % 2 else 1.1)
            path.write_text("".join(json.dumps(record) + "\n" for record in records))
            density = episodes.SceneCorpus(root)
            semantic = episodes.SceneCorpus(root, semantic_families=["free_air", "heart_resize"])
            flipped = checked = shrinking = 0
            for row, record in enumerate(semantic.records):
                for position, change in enumerate(record["changes"]):
                    original, relabeled = density.maps(row)[position], semantic.maps(row)[position]
                    if change["family"] not in ("free_air", "heart_resize"):
                        torch.testing.assert_close(relabeled, original)
                        self.assertEqual(change["gt_sign"], density.records[row]["changes"][position]["gt_sign"])
                        continue
                    expected = 1 if change["timepoint"] in ("appear", "progress") else -1
                    if change["family"] == "heart_resize" and change["params"]["scale"] < 1:
                        expected, shrinking = -expected, shrinking + 1  # shrinking heart = cardiomegaly resolving
                    torch.testing.assert_close(relabeled, expected * original.abs())
                    self.assertEqual(change["gt_sign"], "positive" if expected > 0 else "negative")
                    self.assertEqual({item["label"] for item in semantic.ellipses(row)[position]},
                                     {"Appearance" if expected > 0 else "Disappearance"})
                    self.assertIn(row, semantic.index["fine"][episodes.Task.from_change("fine", change).key])
                    flipped += change["gt_sign"] != change["density_gt_sign"]
                    checked += 1
            self.assertGreater(checked, 4)
            self.assertGreater(flipped, 0)
            self.assertGreater(shrinking, 0)
            for record in records:
                for change in record["changes"]:
                    del change["timepoint"]
            path.write_text("".join(json.dumps(record) + "\n" for record in records))
            with self.assertRaises(ValueError):
                episodes.SceneCorpus(root, semantic_families=["free_air"])

    def test_pure_missions_label_by_appearance_split_by_direction_and_skip_two_sided(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            build_corpus(root)
            path = root / "manifest_scenes.jsonl"
            records = [json.loads(line) for line in path.read_text().splitlines()]
            modes = ("appear", "resolve", "progress", "regress")
            for index, record in enumerate(records):
                for change in record["changes"]:
                    change["timepoint"] = modes[index % 4]
                    if change["family"] == "heart_resize":
                        change["params"] = dict(scale=0.9 if (index // 4) % 2 else 1.1)
            records[0]["changes"][0]["gt_sign"] = "mixed"  # a two-sided change (e.g. a shift): never a mission
            path.write_text("".join(json.dumps(record) + "\n" for record in records))
            density = episodes.SceneCorpus(root)
            pure = episodes.SceneCorpus(root, label_rule="pure")
            directions = set()
            for row, record in enumerate(pure.records):
                for position, change in enumerate(record["changes"]):
                    original, relabeled = density.maps(row)[position], pure.maps(row)[position]
                    if change["density_gt_sign"] == "mixed":
                        self.assertIs(change["mission"], False)
                        torch.testing.assert_close(relabeled, original)  # keeps its density map as a distractor
                        self.assertFalse(any(episodes.Task.from_change(level, dict(change, appearance_direction=d))
                                             .matches(change) for level in episodes.LEVELS for d in ("dense", "lucent")))
                        continue
                    sign = episodes._semantic_sign(change)
                    torch.testing.assert_close(relabeled, sign * original.abs())
                    brightens = (change["density_gt_sign"] == "positive") == (sign > 0)
                    self.assertEqual(change["appearance_direction"], "dense" if brightens else "lucent")
                    directions.add(change["appearance_direction"])
            self.assertEqual(directions, {"dense", "lucent"})
            for level in episodes.LEVELS:  # every mission carries its direction: none mixes dense and lucent
                self.assertTrue(pure.index[level])
                self.assertTrue(all(key.endswith(("|dense", "|lucent")) for key in pure.index[level]))
                # scene 0's only change is the two-sided one: it is in no mission (but stays a distractor scene)
                self.assertFalse(any(0 in rows for rows in pure.index[level].values()))
            sampler = episodes.EpisodeSampler(pure, episodes.EpisodeConfig(
                level_weights=(0, 0, 0, 1), zero_support_prob=1.0, max_support=4))
            rng = np.random.default_rng(0)
            seen = set()
            for _ in range(12):  # zero supports only where the direction needs no example (dense)
                episode = sampler.sample(rng)
                seen.add(episode["task"].direction)
                self.assertEqual(len(episode["supports"]) == 0, episode["task"].direction == "dense")
            self.assertEqual(seen, {"dense", "lucent"})
            with self.assertRaises(ValueError):
                episodes.SceneCorpus(root, label_rule="pure", semantic_families=["free_air"])
            with self.assertRaises(ValueError):
                episodes.SceneCorpus(root, label_rule="density")

    def test_store_matches_files(self):
        store = build_scene_store(self.root, self.root / "_store_test")
        stored = episodes.SceneCorpus(self.root, store=store)
        for row in (0, 5):
            for a, b in zip(stored.images(row), self.corpus.images(row)):
                torch.testing.assert_close(a, b, atol=1e-3, rtol=0)
            torch.testing.assert_close(stored.maps(row), self.corpus.maps(row))

    def test_extra_corpus_folders_are_read_with_the_main_one(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:  # memory-mapped stores (Windows)
            extra = Path(folder) / "extra"
            extra.mkdir()
            build_corpus(extra, scenes=6, patients=3, seed=5, first_scene=16, tiers=("T1", "T2", "T1wide"))
            main_only = episodes.SceneCorpus(self.root, extra_roots=[extra])
            self.assertEqual(len(main_only.records), len(self.corpus.records))  # T1wide scenes not allowed
            both = episodes.SceneCorpus(self.root, ("T1", "T2", "T1wide"), extra_roots=[extra])
            self.assertEqual(len(both.records), len(self.corpus.records) + 6)
            row = len(self.corpus.records)
            self.assertEqual(both.records[row]["scene_id"], "case0/scene0016")
            reference = episodes.SceneCorpus(extra, ("T1", "T2", "T1wide"))
            for a, b in zip(both.images(row), reference.images(0)):
                torch.testing.assert_close(a, b)
            torch.testing.assert_close(both.maps(row), reference.maps(0))
            self.assertEqual(both.ellipses(row), reference.ellipses(0))
            build_scene_store(extra)  # per-folder store at <extra>/_store
            stored = episodes.SceneCorpus(self.root, ("T1", "T2", "T1wide"), extra_roots=[extra])
            self.assertIsNotNone(stored._stores[1])
            torch.testing.assert_close(stored.images(row)[0], reference.images(0)[0], atol=1e-3, rtol=0)
            clash = Path(folder) / "clash"
            clash.mkdir()
            build_corpus(clash, scenes=2, patients=2)  # scene ids case0/scene0000 like the main corpus
            with self.assertRaises(ValueError):
                episodes.SceneCorpus(self.root, extra_roots=[clash])

    def test_no_change_pairs_as_empty_supports_and_queries(self):
        from datasets.image_store import build_pair_store

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:  # memory-mapped stores (Windows)
            root = Path(folder)
            build_pair_set(root)
            nochange = episodes.NoChangePairs(root)
            self.assertEqual(sorted(nochange.patients), ["p0", "p1", "x7", "x8"])  # train split, no pathology only
            store = build_pair_store(str(root), "train", root / "store", no_change=True)
            stored = episodes.NoChangePairs(root, store)
            torch.testing.assert_close(stored.images(2)[1], nochange.images(2)[1], atol=2e-3, rtol=0)
            with self.assertRaises(ValueError):
                build_pair_store(str(root), "val", root / "val_store", no_change=True)

            base = episodes.EpisodeConfig(max_support=4, queries=3, empty_query_prob=0.3)
            plain, pooled = episodes.EpisodeSampler(self.corpus, base), episodes.EpisodeSampler(self.corpus, base, nochange)
            for seed in range(20):  # probabilities 0: exactly the episodes of earlier runs
                a, b = plain.sample(np.random.default_rng(seed)), pooled.sample(np.random.default_rng(seed))
                self.assertEqual((a["task"], a["supports"], a["queries"]), (b["task"], b["supports"], b["queries"]))

            config = episodes.EpisodeConfig(max_support=6, queries=2, empty_support_prob=1.0, empty_query_prob=1.0,
                                            nochange_query_share=1.0)
            with self.assertRaises(ValueError):
                episodes.EpisodeSampler(self.corpus, config)  # needs the pool
            sampler = episodes.EpisodeSampler(self.corpus, config, nochange)
            rng = np.random.default_rng(0)
            replaced = 0
            for _ in range(30):
                episode = sampler.sample(rng)
                self.assertTrue(all(isinstance(item, tuple) for item in episode["queries"]))
                real = [item for item in episode["supports"] if not isinstance(item, tuple)]
                if episode["supports"]:
                    self.assertEqual(len(real), 1)  # every support but one is empty
                replaced += len(episode["supports"]) - len(real)
                query_patients = {sampler.patient(item) for item in episode["queries"]}
                self.assertFalse(query_patients & {sampler.patient(item) for item in episode["supports"]})
            self.assertGreater(replaced, 0)
            episode = next(e for e in (sampler.sample(rng) for _ in range(50)) if len(e["supports"]) > 1)
            batch = episodes.materialize(self.corpus, episode, config, rng, stored)
            empty = [index for index, item in enumerate(episode["supports"]) if isinstance(item, tuple)]
            self.assertEqual(batch["empty_supports"], len(empty))
            self.assertEqual(batch["nochange_queries"], 2)
            self.assertFalse(bool(batch["support_gt"][empty].any()))
            self.assertTrue(bool(batch["support_gt"][[i for i in range(batch["n"]) if i not in empty]].any()))
            self.assertFalse(bool(batch["query_gt"].any()) or bool(batch["query_all_gt"].any()))
            self.assertTrue(all(key.startswith("nochange:") for key in batch["query_ids"]))
            prior = episodes.orient(config, stored.images(episode["queries"][0][1])[0])
            torch.testing.assert_close(batch["query_prior"][0], prior)
            with self.assertRaises(ValueError):
                episodes.materialize(self.corpus, episode, config, rng)  # no pool given


if __name__ == "__main__":
    unittest.main()
