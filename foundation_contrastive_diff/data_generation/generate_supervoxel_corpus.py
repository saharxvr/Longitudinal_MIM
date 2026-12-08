"""Generate the supervoxel few-shot training corpus from TRAIN-split CTs only (``--split val``: a held-out
corpus from VALIDATION-split CTs, whose patients no training run sees, for validating the training missions).

Output layout (one directory per scene):
    <out>/<case>/scene0007/prior.nii.gz      raw projection, same convention as fcd_train
    <out>/<case>/scene0007/current.nii.gz
    <out>/<case>/scene0007/changes.npz        maps: float16 [K,512,512] per-change signed GT
    <out>/<case>/scene0007/ellipses.json      per-change annotation-tool ellipses (coarse labels)
    <out>/<case>/scene0007/params.json        scene metadata (manifest record)
then ``--build_manifest`` writes <out>/manifest_scenes.jsonl.

Each change record's ``timepoint`` is its mode (supervoxel_tasks.TIMEPOINT_MODES): appear, resolve,
progress, regress or stable. Stable changes have an all-zero map (realized=false), so they are
never episode targets; they teach the model to ignore findings present in both images.

Scenes are deterministic per (case, scene index) and resumable. T1wide / T2near families are only
generated when their tier is requested, in a separate --output (the extra corpus: ``--scene_plan``).

CT-RATE CTs whose files are gone (the CT-RATE_scans symlinks point to a deleted train_fixed copy) are
re-downloaded from Hugging Face with ``--ctrate_fetch_root DIR`` (gated dataset: accept the terms and
log in once). The next CT downloads while the current one generates; each downloaded CT is checked
against its segmentations (air-like lungs, soft-tissue heart) and deleted after its scenes unless
``--ctrate_keep``. ``--check_fetch N`` tries N of them first.

Example (one campus GPU node, slice 0 of 8):
    python -m data_generation.generate_supervoxel_corpus \
        --source_manifest /cs/labs/josko/sahar_aharon/fcd_train/manifest_split.jsonl \
        --output /cs/labs/josko/sahar_aharon/fcd_fewshot_supervoxel \
        --scenes_per_ct 8 --slice_index 0 --num_slices 8 --device cuda
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import random
import re
import sys
import tempfile
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from data_generation import supervoxel_render as render
from data_generation import supervoxel_tasks as tasks
from data_generation.fetch_ctrate_preview_cases import NO_CHEST as CTRATE_PROBE
from data_generation.fetch_ctrate_preview_cases import REPO as CTRATE_REPO
from data_generation.fetch_ctrate_preview_cases import volume_paths

ROOT = Path(__file__).resolve().parents[1]
CT_ENTITIES = ROOT.parent / "python_files" / "CT_entities"
GENERATOR_VERSION = 2  # 2: timepoint modes (appear / resolve / progress / regress / stable)
SEG_ROOT = "/cs/labs/josko/itamar_sab/LongitudinalCXRAnalysis/CT_scans"
SEG_TEMPLATES = {
    "lungs": f"{SEG_ROOT}/scans_segs/{{case}}_seg.nii.gz",
    "heart": f"{SEG_ROOT}/scans_heart_segs/{{case}}_heart_seg.nii.gz",
    "bronchi": f"{SEG_ROOT}/scans_bronchi_segs/{{case}}_bronchia_seg.nii.gz",
    "lung_vessels": f"{SEG_ROOT}/scans_vessels_segs/{{case}}_vessels_seg.nii.gz",
    **{lobe: f"{SEG_ROOT}/scans_lobes_segs/{{case}}_lung_{name}.nii.gz" for lobe, name in (
        ("upper_right_lobe", "upper_lobe_right"), ("middle_right_lobe", "middle_lobe_right"),
        ("lower_right_lobe", "lower_lobe_right"), ("upper_left_lobe", "upper_lobe_left"),
        ("lower_left_lobe", "lower_lobe_left"))},
}
REQUIRED_SEGS = ("upper_right_lobe", "middle_right_lobe", "lower_right_lobe",
                 "upper_left_lobe", "lower_left_lobe")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def code_hashes():
    return {name: sha256(ROOT / "data_generation" / name) for name in (
        "supervoxel_tasks.py", "supervoxel_render.py", "generate_supervoxel_corpus.py")}


def train_cases(source_manifest, split="train"):
    """Unique (case, ct path, patient) of one split (default TRAIN) of the existing pair manifest."""
    cases, splits = {}, {}
    with open(source_manifest, encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            record = json.loads(line)
            case, patient = record.get("case"), record.get("patient_key") or record.get("case")
            splits.setdefault(patient, set()).add(record.get("split"))
            if record.get("split") == split and case and record.get("ct_source_path"):
                cases.setdefault(case, (record["ct_source_path"], patient))
    leaked = sorted(patient for patient, values in splits.items() if len(values) > 1)
    if leaked:
        raise ValueError(f"Source manifest has patients in several splits: {leaked[:5]}")
    return [(case, path, patient) for case, (path, patient) in sorted(cases.items())]


def load_volume(path):
    """Same axis convention as DRR_generator.load_scan_and_seg: transpose (2,0,1), flip z."""
    import nibabel as nib

    image = nib.load(path)
    data = np.asarray(image.dataobj, dtype=np.float32)
    return np.ascontiguousarray(np.flip(np.transpose(data, (2, 0, 1)), 0)), image.affine


def crop_like_generator(ct, segs):
    """crop_according_to_seg(lungs, ext=15, h_low_ext=lungs_h//5, tight_y=False)."""
    lungs = segs["lungs"]
    coordinates = np.argwhere(lungs)
    low, high = coordinates.min(0), coordinates.max(0)
    height = int(high[0] - low[0])
    box = (slice(max(int(low[0]) - 15, 0), min(int(high[0]) + height // 5, ct.shape[0])),
           slice(max(int(low[1]) - 15, 0), min(int(high[1]) + 15, ct.shape[1])),
           slice(None))
    return ct[box], {name: mask[box] for name, mask in segs.items()}


def spacing_from_affine(affine):
    """Voxel spacing (mm) in the (z, x, y) axis order produced by load_volume."""
    zooms = np.sqrt((np.asarray(affine)[:3, :3] ** 2).sum(0))
    return (float(zooms[2]), float(zooms[0]), float(zooms[1]))


def load_case(case, ct_path, templates, verify=None):
    """CT + segmentations in the generator frame. Every segmentation must share the CT grid. With a
    dict as verify (re-downloaded CTs whose segmentations predate them), also check that the
    segmentations belong to this CT and store the check in it."""
    ct, affine = load_volume(ct_path)
    segs, missing, affines = {}, [], {}
    for name, template in templates.items():
        path = template.format(case=case)
        if os.path.isfile(path):
            mask, affines[name] = load_volume(path)
            if mask.shape != ct.shape:
                raise ValueError(f"{case}: {name} grid {mask.shape} differs from the CT {ct.shape}")
            segs[name] = mask > 0.5
        else:
            missing.append(name)
    if any(name in missing for name in REQUIRED_SEGS):
        raise FileNotFoundError(f"{case}: missing lobe segmentations {missing}")
    segs["lungs"] = np.logical_or.reduce([segs[name] for name in REQUIRED_SEGS])
    if verify is not None:
        verify.update(segmentation_alignment(ct, segs, affine, affines))
        if not verify["aligned"]:
            raise ValueError(f"{case}: the segmentations do not match this CT ({verify})")
    ct, segs = crop_like_generator(ct, segs)
    return ct, segs, affine, missing


def segmentation_alignment(ct, segs, affine, seg_affines):
    """Air-like lungs and soft-tissue heart under the masks (a flipped / other volume fails)."""
    lung_hu = float(ct[segs["lungs"]].mean())
    heart_hu = float(ct[segs["heart"]].mean()) if segs.get("heart") is not None and segs["heart"].any() else None
    return dict(lung_mean_hu=round(lung_hu), heart_mean_hu=None if heart_hu is None else round(heart_hu),
                affine_match=all(np.allclose(value, affine, atol=1e-2) for value in seg_affines.values()),
                aligned=lung_hu < -400 and (heart_hu is None or heart_hu > -300))


def save_nifti(array, affine, path):
    import nibabel as nib

    nib.save(nib.Nifti1Image(np.ascontiguousarray(array.astype(np.float32)), affine), str(path))


@contextlib.contextmanager
def gpu_slot(slots):
    """Hold one of ``slots`` machine-wide slots (per visible GPU) around heavy GPU work, so that
    concurrent workers on one PC never run more than ``slots`` device insertions at once."""
    try:
        import fcntl
    except ImportError:  # Windows: no cross-process slots (local CPU runs)
        fcntl = None
    if slots <= 0 or fcntl is None:
        yield
        return
    folder = Path(tempfile.gettempdir()) / f"fewshot_gpu_slots_{os.getuid()}_{os.environ.get('CUDA_VISIBLE_DEVICES', 'all')}"
    folder.mkdir(parents=True, exist_ok=True)
    while True:
        for index in range(slots):
            handle = open(folder / f"slot{index}.lock", "w")
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                handle.close()
                continue
            try:
                yield
            finally:
                fcntl.flock(handle, fcntl.LOCK_UN)
                handle.close()
            return
        time.sleep(0.5)


def with_oom_retry(function, label, device, attempts=4):
    for attempt in range(attempts):
        try:
            return function()
        except Exception as error:
            if not _out_of_memory(error) or attempt == attempts - 1:
                raise
            # Another worker is at its GPU peak: free ours, wait, retry.
            render.release_gpu(device)
            wait = random.uniform(10.0, 40.0)
            print(f"[oom] {label}: retry {attempt + 1}/{attempts - 1} in {wait:.0f}s", flush=True)
            time.sleep(wait)


class DeviceBank:
    """Device nuisance of one CT (existing ExternalDevices: tubes, wires, stickers, devices).

    ExternalDevices deforms / dilates full CT-size volumes on the GPU (seconds and GBs per call) but
    only overwrites device voxels, so each call is stored as sparse prior / current overlays and
    reused by the CT's scenes: with ``probability`` a scene applies the pair as is, swapped, or
    one side only. Devices never enter the GT (they are part of each timepoint's base volume).
    """

    def __init__(self, ctx, calls, probability, seed, device, slots=0, threads=0):
        import torch

        sys.path.insert(0, str(CT_ENTITIES))
        sys.path.insert(0, str(CT_ENTITIES.parent))
        from External_Devices import ExternalDevices  # campus DRR environment (kornia, cupy, gryds)

        self.probability, self.pairs = probability, []
        self.seconds = self.wait_seconds = 0.0
        self.gpu_peaks = []
        base = render.device_volume(ctx, "ct", device)
        lungs = render.device_volume(ctx, "lungs", device)
        generator = random.Random(seed)

        def insert():
            random.seed(generator.randrange(2 ** 31))
            torch.manual_seed(generator.randrange(2 ** 31))
            output = ExternalDevices.add_to_CT_pair(
                [base.clone(), base.clone()], [{"lungs": lungs}, {"lungs": lungs}],
                registrated_prior=base.clone(), log_params=False)
            return [self._sparse(volume.float(), base) for volume in output["scans"]]

        for call in range(calls):
            for attempt in range(4):
                waited = time.time()
                failure = None
                with gpu_slot(slots):
                    started = time.time()
                    self.wait_seconds += started - waited
                    if torch.device(device).type == "cuda":
                        torch.cuda.reset_peak_memory_stats(device)
                    # Part of ExternalDevices runs on the CPU (full-volume sticker smoothing); only one
                    # worker inserts at a time, so it may use more threads than a scene worker.
                    previous_threads = torch.get_num_threads()
                    if threads > 0:
                        torch.set_num_threads(threads)
                    try:
                        pair = insert()
                        self.gpu_peaks.append(render.gpu_memory_gb(device))
                    except Exception as error:
                        if not _out_of_memory(error) or attempt == 3:
                            raise
                        failure = error
                    finally:
                        torch.set_num_threads(previous_threads)
                        render.release_gpu(device)
                        self.seconds += time.time() - started
                if failure is None:
                    break
                # Wait OUTSIDE the slot so another worker can insert meanwhile.
                wait = random.uniform(10.0, 40.0)
                print(f"[oom] devices call {call}: retry {attempt + 1}/3 in {wait:.0f}s", flush=True)
                time.sleep(wait)
            if any(layer is not None for layer in pair):
                self.pairs.append(pair)

    @staticmethod
    def _sparse(volume, base):
        if volume.shape != base.shape:
            raise ValueError(f"ExternalDevices returned shape {tuple(volume.shape)} for {tuple(base.shape)}")
        indices = (volume != base).view(-1).nonzero().squeeze(1)
        if not len(indices):
            return None
        return indices.cpu(), volume.reshape(-1)[indices].cpu()

    def __call__(self, base, rng):
        if not self.pairs or rng.random() >= self.probability:
            return base, base, []
        prior, current = self.pairs[int(rng.integers(len(self.pairs)))]
        if rng.random() < 0.5:
            prior, current = current, prior
        if prior is not None and current is not None and rng.random() < 0.3:
            prior, current = (prior, None) if rng.random() < 0.5 else (None, current)
        return self._apply(base, prior), self._apply(base, current), ["ExternalDevices"]

    @staticmethod
    def _apply(base, layer):
        if layer is None:
            return base
        indices, values = layer
        volume = base.clone()
        volume.view(-1)[indices.to(base.device)] = values.to(base.device)
        return volume


class DonorBank:
    """HU cubes from previously processed TRAIN CTs (3D CutPaste donors)."""

    def __init__(self, size=64, seed=0):
        self.items, self.size, self.rng = [], size, np.random.default_rng(seed)

    def add(self, ctx, count=8, edge_mm=None):
        edge_mm = edge_mm or max(20.0, 0.15 * ctx.scale)
        points = ctx.full_points(ctx.compartments["body"])
        for _ in range(count):
            center = points[self.rng.integers(len(points))]
            box = tasks.box_around(center, ctx.vox(edge_mm / 2), ctx.shape)
            self.items.append(ctx.ct[box].copy())
        self.items = self.items[-self.size:]

    def __call__(self, rng):
        return self.items[int(rng.integers(len(self.items)))] if self.items else None


def scene_seed(case, index):
    return zlib.crc32(f"{case}/scene{index:04d}".encode()) & 0x7FFFFFFF


def generate_scene(ctx, case, patient, index, args, affine, devices_hook, donors, out_dir, tiers=None, lead_tier=None):
    timing = {}
    started = time.time()
    tiers = tuple(tiers or args.tiers)
    rng = np.random.default_rng(scene_seed(case, index))
    empty = rng.random() < args.empty_scene_prob
    changes = [] if empty else tasks.compose_scene(
        ctx, rng, tiers=tiers, n_changes=tuple(args.changes_per_scene), donor_fn=donors, lead_tier=lead_tier)
    nuisance, nuisance_params = (None, None)
    if rng.random() < args.inspiration_prob:
        nuisance, nuisance_params = tasks.inspiration_nuisance(ctx, rng)
    timing["changes"] = time.time() - started
    started = time.time()
    scene = render.render_scene(ctx, changes, rng, device=args.device,
                                devices_hook=devices_hook, prior_nuisance=nuisance)
    timing["devices"], timing["render"] = scene["seconds"]["devices"], scene["seconds"]["render"]
    started = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    save_nifti(scene["prior"].T, affine, out_dir / "prior.nii.gz")
    save_nifti(scene["current"].T, affine, out_dir / "current.nii.gz")
    maps = np.stack([item.T for item in scene["maps"]]) if scene["maps"] else np.zeros((0, 512, 512))
    np.savez_compressed(out_dir / "changes.npz", maps=maps.astype(np.float16))
    ellipses, records = [], []
    for position, ((change, mode), signed) in enumerate(zip(changes, maps)):
        statistics = render.realized_statistics(signed)
        ellipses.append(render.fit_ellipses(signed))
        records.append(dict(index=position, family=change.family, tier=change.tier,
                            compartment=change.compartment, effect=change.effect,
                            timepoint=mode, gt_sign=render.gt_sign(statistics),
                            realized=statistics["area_001"] > render.MIN_COMPONENT,
                            analogue=tasks.FAMILIES[change.family]["analogue"],
                            params=_jsonable(change.params), **statistics))
    (out_dir / "ellipses.json").write_text(json.dumps(ellipses) + "\n", encoding="utf-8")
    record = dict(schema="fewshot_scene_v2", generator_version=GENERATOR_VERSION,
                  scene_id=f"{case}/scene{index:04d}", case=case, patient_key=patient,
                  split=getattr(args, "split", "train"), corpus_tiers=list(tiers), lead_tier=lead_tier,
                  seed=scene_seed(case, index),
                  changes=records, num_changes=len(records),
                  realized_changes=sum(item["realized"] for item in records),
                  nuisance=dict(inspiration=nuisance_params, devices=scene["device_names"],
                                current_angles_deg=scene["current_angles"],
                                prior_angles_deg=scene["prior_angles"]),
                  projection_scale=scene["scale"],
                  files=dict(prior="prior.nii.gz", current="current.nii.gz",
                             changes="changes.npz", ellipses="ellipses.json"))
    timing["save"] = time.time() - started
    record["timing_s"] = {key: round(value, 2) for key, value in timing.items()}
    record["gpu_peak_gb"] = {key: (round(value, 2) if value is not None else None)
                             for key, value in scene["gpu_peak_gb"].items()}
    (out_dir / "params.json").write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    return record


def _jsonable(value):
    if isinstance(value, dict):
        return {key: _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, (np.floating, np.integer, np.bool_)):
        return value.item()
    return value


def build_manifest(output):
    output = Path(output)
    records = []
    for params in sorted(output.glob("*/scene*/params.json")):
        record = json.loads(params.read_text(encoding="utf-8"))
        files = [params.parent / name for name in record["files"].values()]
        if all(path.is_file() for path in files):
            record["scene_dir"] = params.parent.relative_to(output).as_posix()
            records.append(record)
    path = output / "manifest_scenes.jsonl"
    with path.open("w", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record) + "\n")
    summary = dict(scenes=len(records), cases=len({r["case"] for r in records}),
                   patients=len({r["patient_key"] for r in records}),
                   changes=sum(r["num_changes"] for r in records),
                   realized=sum(r["realized_changes"] for r in records),
                   by_family={}, by_tier={})
    for record in records:
        for change in record["changes"]:
            summary["by_family"][change["family"]] = summary["by_family"].get(change["family"], 0) + 1
            summary["by_tier"][change["tier"]] = summary["by_tier"].get(change["tier"], 0) + 1
    (output / "manifest_scenes_summary.json").write_text(json.dumps(summary, indent=1) + "\n",
                                                          encoding="utf-8")
    return summary


def bundle_cases(root):
    """(case, ct path, patient) of a local preview bundle (<root>/<case>/ct.nii.gz + <structure>.nii.gz)."""
    return [(folder.name, str(folder / "ct.nii.gz"), folder.name) for folder in sorted(Path(root).iterdir())
            if (folder / "ct.nii.gz").is_file()]


def all_cases(args):
    cases_root = getattr(args, "cases_root", None)
    cases = (bundle_cases(cases_root) if cases_root
             else train_cases(args.source_manifest, getattr(args, "split", "train")))
    remap = [item.split("=", 1) for item in (getattr(args, "ct_path_map", None) or [])]
    roots = [Path(root) for root in (getattr(args, "ct_search_roots", None) or [])]
    if getattr(args, "ctrate_fetch_root", None):
        roots.append(ctrate_target("train_1_a_1", args.ctrate_fetch_root).parents[2])  # earlier downloads
    if not remap and not roots:
        return cases
    for old, _ in remap:
        if not old:
            raise ValueError("--ct_path_map entries must look like OLD_PREFIX=NEW_PREFIX")

    def moved(path):
        for old, new in remap:
            if path.startswith(old):
                path = new + path[len(old):]
                break
        if roots and not os.path.isfile(path):
            name = os.path.basename(path)
            stem = name[:-len(".nii.gz")] if name.endswith(".nii.gz") else name
            parts = stem.split("_")
            for root in roots:
                # flat (<root>/<name>) or the CT-RATE layout (<root>/train_12/train_12_a/train_12_a_1.nii.gz)
                for candidate in (root / name, root / "_".join(parts[:2]) / "_".join(parts[:3]) / name):
                    if candidate.is_file():
                        return str(candidate)
        return path

    return [(case, moved(path), patient) for case, path, patient in cases]


def seg_templates(args):
    if getattr(args, "cases_root", None):
        return {name: str(Path(args.cases_root) / "{case}" / f"{name}.nii.gz") for name in SEG_TEMPLATES}
    return {name: template.replace(SEG_ROOT, args.seg_root) for name, template in SEG_TEMPLATES.items()}


def _cpu_count():
    return len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)


def _memory_gb():
    """(peak RSS of this process, total RAM) in GB; None where unavailable (e.g. Windows)."""
    try:
        import resource

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20  # KB on Linux
        total = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2 ** 30
        return round(peak, 2), round(total, 1)
    except (ImportError, ValueError, OSError, AttributeError):
        return None, None


def speed_summary(setups, timings, elapsed, device, gpu_peaks=(), banks=()):
    import torch

    cuda = str(device).startswith("cuda") and torch.cuda.is_available()
    stages = {key: round(float(np.mean([timing.get(key, 0.0) for timing in timings])), 2)
              for key in ("changes", "devices", "render", "save")} if timings else {}
    total = sum(stages.values()) if stages else 0.0
    peaks = [max(value for value in peak.values() if value is not None) for peak in gpu_peaks
             if any(value is not None for value in peak.values())]
    insert_peaks = [peak for bank in banks for peak in bank["peaks"] if peak is not None]
    peak_rss, total_ram = _memory_gb()
    return dict(cases=len(setups), scenes=len(timings), elapsed_s=round(elapsed, 1),
                setup_s_per_ct=round(float(np.mean(setups)), 2) if setups else None,
                device_insert_s_per_ct=round(float(np.mean([bank["seconds"] for bank in banks])), 2) if banks else 0.0,
                device_wait_s_per_ct=round(float(np.mean([bank["wait"] for bank in banks])), 2) if banks else 0.0,
                device_insert_gpu_peak_gb=round(max(insert_peaks), 2) if insert_peaks else None,
                device_insert_gpu_peak_gb_median=round(float(np.median(insert_peaks)), 2) if insert_peaks else None,
                scene_s=stages, scene_s_total=round(total, 2) if stages else None,
                scenes_per_hour=round(3600 * len(timings) / elapsed, 1) if elapsed > 0 else None,
                gpu=torch.cuda.get_device_name(0) if cuda else None,
                scene_gpu_peak_gb=round(max(peaks), 2) if peaks else None,
                scene_gpu_peak_gb_median=round(float(np.median(peaks)), 2) if peaks else None,
                gpu_total_gb=round(torch.cuda.get_device_properties(0).total_memory / 2 ** 30, 1) if cuda else None,
                ram_peak_gb=peak_rss, ram_total_gb=total_ram,
                cpu_count=_cpu_count(), omp_threads=os.environ.get("OMP_NUM_THREADS"))


def projection(summary, n_cases, scenes_per_ct, gpu_slots=1):
    """Full-corpus time from a single-worker benchmark and a worker suggestion.

    Device insertions run at most ``gpu_slots`` at a time on a GPU, so the corpus takes at least
    n_cases x insertion time / gpu_slots, however many workers run the CPU-bound scene work."""
    insert = summary.get("device_insert_s_per_ct") or 0.0
    per_ct = (summary["setup_s_per_ct"] or 0.0) + scenes_per_ct * (summary["scene_s_total"] or 0.0) + insert
    worker_hours = n_cases * per_ct / 3600.0
    limits = dict(cpu=max(1, summary["cpu_count"] - 2))
    if summary.get("gpu_total_gb"):
        # Idle workers hold only their CUDA context (~0.5 GB): CT and masks are released after every
        # scene. On top: the insertion slots at their median peak and ~2 scenes rendering at once.
        # Larger-than-median overlaps are rare and handled by the out-of-memory retry.
        inserting = max(1, gpu_slots) * (summary.get("device_insert_gpu_peak_gb_median") or 0.0)
        rendering = 2.0 * (summary.get("scene_gpu_peak_gb_median") or 1.0)
        limits["gpu"] = max(1, int((0.95 * summary["gpu_total_gb"] - inserting - rendering) // 0.5))
    if summary.get("ram_peak_gb"):
        limits["ram"] = max(1, int(0.8 * summary["ram_total_gb"] // summary["ram_peak_gb"]))
    workers = min(limits.values())
    floor = n_cases * insert / max(1, gpu_slots) / 3600.0
    return dict(train_cases=n_cases, scenes_per_ct=scenes_per_ct, scenes=n_cases * scenes_per_ct,
                single_worker_hours=round(worker_hours, 1), worker_limits=limits, suggested_workers=workers,
                gpu_slots=gpu_slots, device_insertion_floor_hours=round(floor, 1),
                hours_with_suggested_workers=round(max(worker_hours / workers, floor), 1),
                note="CPU/memory contention makes the real rate lower. Launch, wait ~15 min, "
                     "then use --status for the measured rate and ETA.")


def status(output):
    output = Path(output)
    times = [path.stat().st_mtime for path in output.glob("*/scene*/params.json")]
    failures = {}
    for path in sorted(output.glob("errors_slice*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                record = json.loads(line)
                failures[record["case"]] = record["error"]  # latest error per case
    done_cases = {path.parent.parent.name for path in output.glob("*/scene*/params.json")}
    unresolved = {case: error for case, error in failures.items() if case not in done_cases}
    errors = dict(cases_with_errors=len(unresolved),
                  latest_errors=[f"{case}: {error[:200]}" for case, error in list(unresolved.items())[-3:]])
    config_path = output / "generator_config.json"
    if not config_path.is_file():
        return dict(done=len(times), expected=None, **errors,
                    message="No worker has started generating yet (or all stopped at the startup checks): "
                            "see the last log lines below / logs/generate_slice*.log")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    stored = argparse.Namespace(**config["args"])
    n_cases = len(all_cases(stored))
    expected = n_cases * stored.scenes_per_ct
    now = time.time()
    recent = [stamp for stamp in times if now - stamp < 1800]
    # Rate over the time the recent scenes actually span (a fresh launch covers less than 30 min).
    span = max(300.0, now - min(recent)) if recent else 1800.0
    rate = round(3600.0 * len(recent) / span, 1)
    return dict(done=len(times), expected=expected, percent=round(100.0 * len(times) / max(1, expected), 1),
                scenes_per_hour=rate, rate_window_minutes=round(span / 60.0, 1),
                eta_hours=round((expected - len(times)) / rate, 1) if rate else None,
                **errors, generator_version=config.get("version"))


def ctrate_target(case, root):
    """Where fetch_ctrate puts a case: <root>/dataset/train_fixed/train_12/train_12_a/train_12_a_1.nii.gz."""
    return Path(root) / volume_paths(f"{case}.nii.gz")[0]


def needs_fetch(case, ct_path, args):
    return bool(getattr(args, "ctrate_fetch_root", None)) and source_kind(case) == "ct_rate" \
        and not os.path.isfile(ct_path)


def fetched_earlier(case, args):
    """A CT-RATE CT that hf_hub_download already put under --ctrate_fetch_root (huggingface_hub writes
    <root>/.cache/huggingface/download/<file>.metadata for each file it downloads into a local_dir)."""
    root = getattr(args, "ctrate_fetch_root", None)
    if not root or source_kind(case) != "ct_rate":
        return False
    filename = volume_paths(f"{case}.nii.gz")[0]
    return ctrate_target(case, root).is_file() and \
        (Path(root) / ".cache" / "huggingface" / "download" / f"{filename}.metadata").is_file()


def fetch_list(cases, args):
    """Cases whose CT is downloaded, verified and deleted after use. Decided once per worker: a download
    lands where the old CT-RATE_scans symlink points, so that link resolves again afterwards."""
    return {case for case, ct_path, _ in cases
            if needs_fetch(case, ct_path, args) or fetched_earlier(case, args)}


class CTRateAccessError(RuntimeError):
    """Hugging Face refused a download (logged out, token revoked, terms not accepted)."""


def download_failure(error):
    """'access' (stop the worker), 'missing' (skip this CT) or 'transient' (network: retry)."""
    name = type(error).__name__
    status = getattr(getattr(error, "response", None), "status_code", None)
    if name == "GatedRepoError" or status in (401, 403):
        return "access"
    if name in ("EntryNotFoundError", "RemoteEntryNotFoundError", "RevisionNotFoundError",
                "RepositoryNotFoundError") or status == 404:
        return "missing"
    return "transient"


def fetch_ctrate(case, root, revision=None, attempts=8):
    """Download a CT-RATE train_fixed volume (stored in HU, the exact file the campus segmentations were
    made from). With root=<old dataset dir> it lands where the broken CT-RATE_scans symlinks point.
    Network errors are retried with backoff (~35 min in total) so an outage does not skip CTs."""
    from huggingface_hub import hf_hub_download

    target = ctrate_target(case, root)
    if target.is_file():
        return str(target)
    for attempt in range(attempts):
        try:
            return hf_hub_download(CTRATE_REPO, volume_paths(f"{case}.nii.gz")[0], repo_type="dataset",
                                   revision=revision, local_dir=str(root))
        except Exception as error:
            kind = download_failure(error)
            if kind == "access":
                raise CTRateAccessError(f"Hugging Face refused {case} ({type(error).__name__}): log in again "
                                        "(`hf auth login`) and relaunch") from error
            if kind == "missing" or attempt == attempts - 1:
                raise
            wait = min(30 * 2 ** attempt, 600)
            print(f"[download] {case}: {type(error).__name__}, retry {attempt + 1}/{attempts - 1} in {wait}s",
                  flush=True)
            time.sleep(wait)


def ctrate_revision():
    """Resolve the dataset revision once and fail at startup without access to the gated dataset."""
    try:
        from huggingface_hub import HfApi, hf_hub_download
    except ImportError as error:
        raise SystemExit("--ctrate_fetch_root needs huggingface_hub: pip install huggingface_hub") from error
    try:
        revision = HfApi().dataset_info(CTRATE_REPO).sha
        with tempfile.TemporaryDirectory() as folder:
            hf_hub_download(CTRATE_REPO, CTRATE_PROBE, repo_type="dataset", revision=revision, local_dir=folder)
    except Exception as error:
        raise SystemExit(f"No access to the gated {CTRATE_REPO} ({type(error).__name__}: {error}). Accept the "
                         f"terms on https://huggingface.co/datasets/{CTRATE_REPO} with your account, then run "
                         "`hf auth login` (or export HF_TOKEN) on this machine") from error
    return revision


def check_fetch(args, count):
    """Download `count` missing CT-RATE CTs, verify them against their segmentations, measure speed."""
    templates = seg_templates(args)
    cases = all_cases(args)
    todo = [(case, path) for case, path, _ in cases if needs_fetch(case, path, args)
            and all(os.path.isfile(templates[name].format(case=case)) for name in REQUIRED_SEGS)]
    revision = ctrate_revision()
    results = []
    for case, _ in todo[:count]:
        started, report = time.time(), {}
        try:
            path = fetch_ctrate(case, args.ctrate_fetch_root, revision)
            seconds = time.time() - started
            load_case(case, path, templates, verify=report)
            results.append(dict(case=case, seconds=round(seconds, 1), mb=round(os.path.getsize(path) / 1e6), **report))
        except Exception as error:
            results.append(dict(case=case, error=f"{type(error).__name__}: {error}"[:300], **report))
    ok = [result for result in results if "seconds" in result]
    mean_mb = float(np.mean([result["mb"] for result in ok])) if ok else None
    return dict(revision=revision, missing_ctrate_with_lobes=len(todo), checked=len(results),
                aligned=sum(bool(result.get("aligned")) for result in results),
                mb_per_s=round(sum(r["mb"] for r in ok) / max(sum(r["seconds"] for r in ok), 1e-6), 1) if ok else None,
                all_missing_gb=round(len(todo) * mean_mb / 1000) if ok else None, results=results)


def source_kind(case):
    """ct_rate (train_*), luna (1.3.6.* UIDs) or the case-name prefix (e.g. ABD_LYMPH)."""
    if case.startswith("train_"):
        return "ct_rate"
    if case.startswith("1.3.6."):
        return "luna"
    return re.sub(r"[_\-]?\d.*$", "", case) or "other"


def check_inputs(args):
    """Per source: train CTs whose CT file / all lobe segmentations exist (before a long run)."""
    templates = seg_templates(args)
    report, missing = {}, {}
    for case, ct_path, _ in all_cases(args):
        kind = source_kind(case)
        entry = report.setdefault(kind, dict(cases=0, ct_present=0, lobes_present=0, usable=0))
        has_ct = os.path.isfile(ct_path)
        has_lobes = all(os.path.isfile(templates[name].format(case=case)) for name in REQUIRED_SEGS)
        entry["cases"] += 1
        entry["ct_present"] += has_ct
        entry["lobes_present"] += has_lobes
        entry["usable"] += has_ct and has_lobes
        if has_lobes and needs_fetch(case, ct_path, args):
            entry["downloadable"] = entry.get("downloadable", 0) + 1
        if not has_ct:
            missing.setdefault(kind, []).append(ct_path)
    folders = {}
    for paths in missing.values():
        for path in paths:
            folder = os.path.dirname(path)
            if folder not in folders:
                folders[folder] = dict(exists=os.path.isdir(folder), readable=os.access(folder, os.R_OK | os.X_OK))
    return dict(by_source=report, usable_total=sum(entry["usable"] for entry in report.values()),
                downloadable_total=sum(entry.get("downloadable", 0) for entry in report.values()),
                missing_ct_examples={kind: paths[:3] for kind, paths in missing.items()},
                missing_ct_folders=folders)


LIKE_CORPUS_KEYS = ("source_manifest", "cases_root", "ct_path_map", "ct_search_roots", "ctrate_fetch_root",
                    "seg_root", "n_supervoxels", "changes_per_scene", "inspiration_prob", "devices_prob",
                    "gpu_slots", "device_threads")
PLAN_TIERS = ("T1wide", "T2near")
BASE_PLAN = "base"  # --scene_plan base:COUNT: scenes from --tiers only, no lead tier (like the main corpus)


def parse_plan_item(item):
    tier, _, count = str(item).partition(":")
    if tier not in (BASE_PLAN, *PLAN_TIERS) or not count.isdigit() or int(count) < 1:
        raise SystemExit(f"--scene_plan items are TIER:COUNT with TIER in {(BASE_PLAN, *PLAN_TIERS)}, got {item!r}")
    return tier, int(count)


def scene_specs(args):
    """[(scene index, tiers, lead tier)] per CT: --scene_plan blocks after --first_scene, else --scenes_per_ct
    scenes with --tiers."""
    if not getattr(args, "scene_plan", None):
        first = getattr(args, "first_scene", 0)
        return [(first + offset, tuple(args.tiers), None) for offset in range(args.scenes_per_ct)]
    specs, index = [], args.first_scene
    for tier, count in args.scene_plan:
        base = tier == BASE_PLAN
        tiers = tuple(args.tiers) if base else tuple(dict.fromkeys((*args.tiers, tier)))
        for _ in range(count):
            specs.append((index, tiers, None if base else tier))
            index += 1
    return specs


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--source_manifest", required=False)
    parser.add_argument("--cases_root", help="Local bundle (<case>/ct.nii.gz + <structure>.nii.gz) instead of "
                                             "--source_manifest, e.g. the CT-RATE preview cases")
    parser.add_argument("--ct_path_map", nargs="*", metavar="OLD=NEW",
                        help="Rewrite CT paths that start with OLD to start with NEW (moved scan folders)")
    parser.add_argument("--ct_search_roots", nargs="*", metavar="DIR",
                        help="For CT files that are missing (e.g. broken symlinks), look in DIR/<name> and in the "
                             "CT-RATE layout DIR/train_12/train_12_a/<name>")
    parser.add_argument("--ctrate_fetch_root", metavar="DIR",
                        help="Download missing CT-RATE CTs from Hugging Face (gated: `hf auth login`) into "
                             "DIR/dataset/train_fixed/... while the previous CT generates")
    parser.add_argument("--ctrate_keep", action="store_true",
                        help="Keep downloaded CTs (default: delete each once its scenes are written)")
    parser.add_argument("--check_fetch", type=int, default=0, metavar="N",
                        help="Download N missing CT-RATE CTs, check them against their segmentations and report "
                             "the download speed; no generation")
    parser.add_argument("--output", required=True)
    parser.add_argument("--scenes_per_ct", type=int, default=8)
    parser.add_argument("--tiers", nargs="+", default=["T1", "T2"], choices=["T1", "T2", "T2near", "T1wide"])
    parser.add_argument("--first_scene", type=int, default=0,
                        help="Index of the first scene per CT (extra corpora use indices after the main corpus's, "
                             "so their scene seeds differ)")
    parser.add_argument("--scene_plan", nargs="+", metavar="TIER:COUNT",
                        help="Extra-corpus scenes per CT, e.g. T1wide:2 T2near:2: COUNT scenes whose changes come "
                             "from --tiers plus TIER, the first change always from TIER; base:COUNT = scenes from "
                             "--tiers only; replaces --scenes_per_ct")
    parser.add_argument("--split", choices=("train", "val"), default="train",
                        help="CTs of this split of --source_manifest: val = a held-out corpus (patients no training "
                             "run sees) for validating the training missions")
    parser.add_argument("--like_corpus", metavar="DIR",
                        help="Copy the data and nuisance settings (source manifest, CT paths and downloads, "
                             "segmentations, supervoxels, changes per scene, inspiration and devices) of the corpus "
                             "in DIR and reuse its supervoxel cache")
    parser.add_argument("--supervoxel_cache", metavar="DIR", help="Default: <output>/_supervoxels")
    parser.add_argument("--changes_per_scene", nargs=2, type=int, default=[1, 3])
    parser.add_argument("--empty_scene_prob", type=float, default=0.1)
    parser.add_argument("--inspiration_prob", type=float, default=0.3)
    parser.add_argument("--devices_prob", type=float, default=0.8)
    parser.add_argument("--device_calls_per_ct", type=int, default=1,
                        help="ExternalDevices calls per CT; each gives a prior/current overlay pair reused by its scenes")
    parser.add_argument("--gpu_slots", type=int, default=1,
                        help="Max concurrent device insertions per GPU across the workers of one PC (0 = no limit); "
                             "one insertion can take ~13 GB on a 24 GB card")
    parser.add_argument("--device_threads", type=int, default=12,
                        help="CPU threads for the (exclusive, partly CPU-bound) device insertion; 0 = unchanged")
    parser.add_argument("--n_supervoxels", type=int, default=1500)
    parser.add_argument("--slice_index", type=int, default=0)
    parser.add_argument("--num_slices", type=int, default=1)
    parser.add_argument("--max_cases", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seg_root", default=SEG_ROOT)
    parser.add_argument("--build_manifest", action="store_true")
    parser.add_argument("--status", action="store_true", help="Progress, measured rate and ETA of --output")
    parser.add_argument("--check_inputs", action="store_true",
                        help="Count train CTs whose CT file and lobe segmentations exist, per source; no generation")
    parser.add_argument("--benchmark", action="store_true",
                        help="Time a few CTs (default --max_cases 3) and project the full corpus; use a scratch --output")
    parser.add_argument("--target_scenes_per_ct", type=int, default=8, help="Corpus size for the --benchmark projection")
    args = parser.parse_args(argv)
    if args.like_corpus:
        reference = json.loads((Path(args.like_corpus) / "generator_config.json").read_text(encoding="utf-8"))["args"]
        for key in LIKE_CORPUS_KEYS:
            if key in reference:
                setattr(args, key, reference[key])
        args.supervoxel_cache = args.supervoxel_cache or str(Path(args.like_corpus) / "_supervoxels")
    if args.scene_plan:
        args.scene_plan = [parse_plan_item(item) for item in args.scene_plan]
        args.scenes_per_ct = sum(count for _, count in args.scene_plan)
    if not (args.build_manifest or args.status) and not (args.source_manifest or args.cases_root):
        parser.error("--source_manifest or --cases_root is required for generation")
    if not 0 <= args.slice_index < args.num_slices:
        parser.error("Invalid slice")
    if args.check_fetch and not args.ctrate_fetch_root:
        parser.error("--check_fetch needs --ctrate_fetch_root")
    if args.benchmark and not args.max_cases:
        args.max_cases = 3
    return args


def _out_of_memory(error):
    """torch.cuda.OutOfMemoryError or cupy's OutOfMemoryError (gryds in the device insertion)."""
    return type(error).__name__ == "OutOfMemoryError" or "out of memory" in str(error).lower()


def check_environment(args):
    """Fail at startup (not once per CT) when a dependency or the GPU is missing."""
    import torch

    try:
        import skimage.segmentation  # noqa: F401  (SLIC supervoxels)
    except ImportError as error:
        raise SystemExit(f"Missing {error.name}: pip install scikit-image") from error
    if str(args.device).startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("--device cuda but torch sees no GPU (check LD_LIBRARY_PATH / CUDA_VISIBLE_DEVICES)")
    if args.devices_prob > 0:
        sys.path.insert(0, str(CT_ENTITIES))
        sys.path.insert(0, str(CT_ENTITIES.parent))
        hint = ("pip install kornia cupy-cuda12x 'git+https://github.com/tueimage/gryds' in this venv "
                "(the PyPI gryds fork has no CUDA classes), use FCD_VENV=<DRR venv>, or pass --devices_prob 0")
        try:
            from External_Devices import ExternalDevices  # noqa: F401
            import gryds
        except ImportError as error:
            raise SystemExit(f"Device nuisance needs the DRR generator dependencies (missing {error.name}): "
                             + hint) from error
        if not all(hasattr(gryds, name) for name in ("BSplineTransformationCuda", "BSplineInterpolatorCuda")):
            raise SystemExit("gryds has no BSplineTransformationCuda / BSplineInterpolatorCuda (needs cupy and the "
                             "tueimage gryds): " + hint)
        try:
            import cupy

            int((cupy.arange(8) * 2).sum())  # compiles a kernel: needs NVRTC on LD_LIBRARY_PATH
        except Exception as error:
            raise SystemExit(f"cupy cannot run a kernel ({type(error).__name__}: {error}); run through "
                             "training/run_few_shot.sh (adds the venv's nvidia/cuda_nvrtc/lib) or check CUDA") from error


def main(argv=None):
    args = parse_args(argv)
    output = Path(args.output)
    if args.build_manifest:
        print(json.dumps(build_manifest(output), indent=1))
        return 0
    if args.status:
        print(json.dumps(status(output), indent=1))
        return 0
    if args.check_fetch:
        print(json.dumps(check_fetch(args, args.check_fetch), indent=1))
        return 0
    if args.check_inputs:
        print(json.dumps(check_inputs(args), indent=1))
        return 0
    check_environment(args)
    args.ctrate_revision = ctrate_revision() if args.ctrate_fetch_root else None
    templates = seg_templates(args)
    every = all_cases(args)
    cases = every[args.slice_index::args.num_slices]
    if args.max_cases:
        cases = cases[:args.max_cases]
    output.mkdir(parents=True, exist_ok=True)
    (output / "generator_config.json").write_text(json.dumps(dict(
        args=vars(args), code_sha256=code_hashes(), version=GENERATOR_VERSION), indent=1) + "\n",
        encoding="utf-8")
    donors = DonorBank(seed=args.slice_index)
    started = time.time()
    setups, timings, gpu_peaks, banks = [], [], [], []
    downloads = ThreadPoolExecutor(1) if args.ctrate_fetch_root else None
    fetching = {}
    to_fetch = fetch_list(cases, args)

    def pending_scenes(case):
        return [spec for spec in scene_specs(args)
                if not (output / case / f"scene{spec[0]:04d}" / "params.json").is_file()]

    def prefetch(start):
        """Download the next CT that still has scenes to generate while this one generates."""
        for case, _, _ in cases[start:]:
            if pending_scenes(case):
                if case in to_fetch and case not in fetching:
                    fetching[case] = downloads.submit(fetch_ctrate, case, args.ctrate_fetch_root,
                                                      args.ctrate_revision)
                return

    for number, (case, ct_path, patient) in enumerate(cases):
        pending = pending_scenes(case)
        if not pending:
            if case in to_fetch and not args.ctrate_keep:  # left over by an earlier run
                with contextlib.suppress(OSError):
                    os.remove(ctrate_target(case, args.ctrate_fetch_root))
            continue
        downloaded, download_wait = None, 0.0
        try:
            setup_started = time.time()
            if case in to_fetch:
                if case not in fetching:
                    prefetch(number)
                ct_path = downloaded = fetching.pop(case).result()
                download_wait = time.time() - setup_started
            if downloads:
                prefetch(number + 1)
            ct, segs, affine, missing = load_case(case, ct_path, templates, verify={} if downloaded else None)
            cache = Path(args.supervoxel_cache or output / "_supervoxels") / f"{case}_mm.npy"
            try:
                supervoxels = np.load(cache) if cache.is_file() else None
            except (OSError, ValueError):  # truncated by a killed worker: recompute
                supervoxels = None
            ctx = tasks.CTContext(ct, segs, spacing=spacing_from_affine(affine), supervoxels=supervoxels,
                                  n_supervoxels=args.n_supervoxels, seed=scene_seed(case, 0))
            if supervoxels is None or supervoxels is not ctx.supervoxels:
                cache.parent.mkdir(parents=True, exist_ok=True)
                partial = cache.with_name(f"{cache.stem}.{os.getpid()}.tmp.npy")
                np.save(partial, ctx.supervoxels)
                os.replace(partial, cache)
            if args.devices_prob > 0:
                bank = DeviceBank(ctx, args.device_calls_per_ct, args.devices_prob, scene_seed(case, 9999),
                                  args.device, args.gpu_slots, args.device_threads)
                banks.append(dict(seconds=bank.seconds, wait=bank.wait_seconds, peaks=bank.gpu_peaks))
                render.drop_device_volumes(ctx)
                render.release_gpu(args.device)
            else:
                bank = None
            setups.append(time.time() - setup_started - download_wait
                          - (banks[-1]["seconds"] + banks[-1]["wait"] if bank else 0.0))
            for index, tiers, lead_tier in pending:
                record = with_oom_retry(
                    lambda: generate_scene(ctx, case, patient, index, args, affine, bank, donors,
                                           output / case / f"scene{index:04d}", tiers, lead_tier),
                    f"{case} scene{index:04d}", args.device)
                timings.append(record["timing_s"])
                gpu_peaks.append(record["gpu_peak_gb"])
                render.drop_device_volumes(ctx)  # idle workers keep only their CUDA context on the GPU
                render.release_gpu(args.device)
            donors.add(ctx)
            held = render.gpu_held_gb(args.device)
            print(f"[{number + 1}/{len(cases)}] {case}: {len(pending)} scenes, setup {setups[-1]:.0f}s, "
                  + (f"download wait {download_wait:.0f}s, " if downloaded else "")
                  + (f"devices {banks[-1]['seconds']:.0f}s (+{banks[-1]['wait']:.0f}s waiting for a GPU slot), "
                     if bank else "")
                  + f"missing segs={missing}, elapsed {time.time() - started:.0f}s, "
                  f"{3600 * len(timings) / (time.time() - started):.0f} scenes/h"
                  + (f", GPU held {held:.2f} GB" if held is not None else ""), flush=True)
            del ctx, bank
        except CTRateAccessError as error:  # every later CT-RATE download would fail too
            print(f"[fatal] {error}", flush=True)
            break
        except Exception as error:  # keep going; record the failure
            print(f"[error] {case}: {type(error).__name__}: {error}", flush=True)
            with (output / f"errors_slice{args.slice_index}.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(dict(case=case, error=repr(error))) + "\n")
            ctx = bank = None
            render.release_gpu(args.device)
        finally:
            if downloaded and not args.ctrate_keep:
                with contextlib.suppress(OSError):
                    os.remove(downloaded)
    if downloads:
        downloads.shutdown(wait=True, cancel_futures=True)
    summary = speed_summary(setups, timings, time.time() - started, args.device, gpu_peaks, banks)
    (output / "logs").mkdir(exist_ok=True)
    (output / "logs" / f"speed_slice{args.slice_index}.json").write_text(json.dumps(summary, indent=1) + "\n",
                                                                         encoding="utf-8")
    print("[speed] " + json.dumps(summary), flush=True)
    if args.benchmark and timings:
        print("[projection] " + json.dumps(projection(summary, len(every), args.target_scenes_per_ct,
                                                      args.gpu_slots), indent=1), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
