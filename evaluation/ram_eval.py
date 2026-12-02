"""
RAM++ Live Model Evaluation and Snapshot Generation Engine for ModelShield.

Executes reproducible, deterministic evaluation of RAM++ foundational vision-language models,
computes multi-label tagging agreement and consistency under clean and random-noise conditions,
inference latency, and trust checks, and generates standardized EvaluationSnapshot objects
for the Model Security Regression Gate.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import random
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple, Union

import torch
from PIL import Image

from evaluation.regression_gate import (
    EvaluationMetadata,
    EvaluationSnapshot,
    RegressionGateResult,
    RegressionThresholds,
    TaskType,
    evaluate_regression_gate,
    validate_snapshot_integrity,
)
from evaluation.trust_checks import (
    check_metric_consistency,
    check_perturbation_budget,
    check_pixel_range,
)
from evaluation.trust_flag import generate_trust_flag


from evaluation.semantic_consistency import (
    _normalize_tags,
    compare_tag_sets,
)
from evaluation.ground_truth import evaluate_benchmark_quality

_normalize_tag_set = _normalize_tags

BENCHMARK_MANIFEST_FILENAME = "manifest.json"
BENCHMARK_SOURCE_ID = "cifar-10-batches-py/data_batch_1"
DEFAULT_RAM_IMAGE_DIR = Path("ram-plus") / "upstream" / "images"
# Official torchvision.datasets.CIFAR10.train_list[0][1] MD5 for data_batch_1
OFFICIAL_CIFAR10_DATA_BATCH_1_MD5 = "c99cafc152244af753f735de768cd75f"
BENCHMARK_SPECS = [
    ("01_airplane.png", 0, "airplane"),
    ("02_automobile.png", 1, "automobile"),
    ("03_bird.png", 2, "bird"),
    ("04_cat.png", 3, "cat"),
    ("05_deer.png", 4, "deer"),
    ("06_dog.png", 5, "dog"),
    ("07_frog.png", 6, "frog"),
    ("08_ship.png", 8, "ship"),
]


def _sha256_file(file_path: Path) -> str:
    h = hashlib.sha256()
    with file_path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _md5_file(file_path: Path) -> str:
    h = hashlib.md5()
    with file_path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_verified_cifar10_benchmark_specs(
    cifar_dir: Union[str, Path] = "data/cifar-10-batches-py",
) -> Tuple[Path, str, Dict[str, Tuple[int, int, str, Image.Image]]]:
    """
    Verifies official CIFAR-10 data_batch_1 against torchvision's published MD5 checksum
    BEFORE unpickling, and extracts the deterministic benchmark images in memory.
    """
    cifar_batch = Path(cifar_dir) / "data_batch_1"
    if not cifar_batch.is_file():
        raise FileNotFoundError(
            f"Genuine CIFAR-10 data not found at '{cifar_batch}'. Synthetic placeholder "
            "image generation is disabled. Place CIFAR-10 python batches in "
            f"'{Path(cifar_dir)}' (e.g., via torchvision.datasets.CIFAR10(root='data', download=True)), "
            "or select 'Upload Custom Image Archive (.zip)' or 'Custom Local Directory'."
        )

    actual_md5 = _md5_file(cifar_batch)
    if actual_md5 != OFFICIAL_CIFAR10_DATA_BATCH_1_MD5:
        raise ValueError(
            f"CIFAR-10 batch '{cifar_batch}' failed official MD5 checksum verification "
            f"(expected {OFFICIAL_CIFAR10_DATA_BATCH_1_MD5}, got {actual_md5}); "
            "refusing to unpickle unverified or corrupt batch."
        )

    import pickle
    import numpy as np

    with cifar_batch.open("rb") as f:
        d = pickle.load(f, encoding="bytes")

    if not isinstance(d, dict) or b"data" not in d or b"labels" not in d:
        raise ValueError(
            f"CIFAR-10 batch '{cifar_batch}' is invalid or missing 'data'/'labels' keys."
        )

    c_data = d[b"data"]
    c_labels = d[b"labels"]
    target_label_ids = {label_id for _, label_id, _ in BENCHMARK_SPECS}
    cifar_images: Dict[int, Tuple[int, Image.Image]] = {}

    for idx, label in enumerate(c_labels):
        label_int = int(label)
        if label_int not in cifar_images and label_int in target_label_ids:
            raw = c_data[idx]
            r = raw[0:1024].reshape(32, 32)
            g = raw[1024:2048].reshape(32, 32)
            b = raw[2048:3072].reshape(32, 32)
            arr = np.stack([r, g, b], axis=-1).astype(np.uint8)
            img = Image.fromarray(arr).resize((384, 384), Image.Resampling.BICUBIC)
            cifar_images[label_int] = (idx, img)
        if len(cifar_images) == len(target_label_ids):
            break

    missing_classes = [name for _, lid, name in BENCHMARK_SPECS if lid not in cifar_images]
    if missing_classes:
        raise ValueError(
            f"CIFAR-10 batch '{cifar_batch}' did not contain required classes "
            f"({', '.join(missing_classes)}); no synthetic fallback will be created."
        )

    specs_map: Dict[str, Tuple[int, int, str, Image.Image]] = {}
    for filename, label_id, class_name in BENCHMARK_SPECS:
        cifar_idx, img = cifar_images[label_id]
        specs_map[filename] = (int(cifar_idx), label_id, class_name, img)

    return cifar_batch, actual_md5, specs_map


def verify_benchmark_directory(
    target_dir: Union[str, Path],
    cifar_dir: Union[str, Path] = "data/cifar-10-batches-py",
) -> Set[str]:
    """
    Verifies that target_dir contains genuine, untampered CIFAR-10 benchmark images
    whose manifest metadata (class_id, class_name, cifar_index, sha256) AND actual
    PNG pixel arrays match the checksum-verified official CIFAR-10 data_batch_1.
    Never trusts an unauthenticated manifest.json alone.
    """
    out_dir = Path(target_dir)
    manifest_path = out_dir / BENCHMARK_MANIFEST_FILENAME
    if not out_dir.is_dir() or not manifest_path.is_file():
        return set()

    try:
        cifar_batch, actual_md5, expected_specs = _load_verified_cifar10_benchmark_specs(cifar_dir)
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception:
        return set()

    if not isinstance(manifest, dict):
        return set()
    if manifest.get("source") != BENCHMARK_SOURCE_ID or manifest.get("verified_cifar10") is not True:
        return set()
    if manifest.get("batch_md5") is not None and manifest.get("batch_md5") != actual_md5:
        return set()
    if manifest.get("batch_sha256") is not None and manifest.get("batch_sha256") != _sha256_file(cifar_batch):
        return set()

    images_meta = manifest.get("images")
    if not isinstance(images_meta, dict):
        return set()

    import numpy as np

    verified: Set[str] = set()
    for filename, class_id, class_name in BENCHMARK_SPECS:
        expected_idx, expected_cid, expected_cname, expected_img = expected_specs[filename]
        entry = images_meta.get(filename)
        if not isinstance(entry, dict):
            return set()
        if (
            entry.get("cifar_class_id") != expected_cid
            or entry.get("cifar_class_name") != expected_cname
            or entry.get("cifar_index") != expected_idx
        ):
            return set()
        expected_sha = entry.get("sha256")
        if not isinstance(expected_sha, str) or not expected_sha:
            return set()
        file_path = out_dir / filename
        if not file_path.is_file():
            return set()
        if _sha256_file(file_path) != expected_sha:
            return set()
        try:
            with Image.open(file_path) as src:
                actual_arr = np.asarray(src.convert("RGB"))
            expected_arr = np.asarray(expected_img)
            if actual_arr.shape != expected_arr.shape or not np.array_equal(actual_arr, expected_arr):
                return set()
        except Exception:
            return set()
        verified.add(filename)

    return verified


class SimulatedDegradedRAMWrapper(torch.nn.Module):
    """
    Controlled demonstration wrapper that deterministically drops a fraction of
    predicted English tags at inference time (via ``generate_tag``).

    IMPORTANT: This is a controlled output-filtering simulation for Regression Gate
    validation and demonstrations — NOT a separately trained or fine-tuned model.
    """

    def __init__(self, model: torch.nn.Module, drop_fraction: float = 0.25, seed: int = 42):
        super().__init__()
        if not (0.0 <= float(drop_fraction) <= 1.0):
            raise ValueError(f"drop_fraction must be in [0.0, 1.0], got {drop_fraction}")
        self.model = model
        self.drop_fraction = float(drop_fraction)
        self.seed = int(seed)
        self._call_counter = 0

    def _drop_tags(self, tag_string: str) -> str:
        if not tag_string or not tag_string.strip() or self.drop_fraction == 0.0:
            return tag_string
        tags = [t.strip() for t in tag_string.split("|") if t.strip()]
        if not tags:
            return tag_string
        rng = random.Random(self.seed)
        n_keep = max(0, round(len(tags) * (1.0 - self.drop_fraction)))
        kept = rng.sample(tags, n_keep) if n_keep < len(tags) else tags
        return " | ".join(kept)

    def generate_tag(self, image: torch.Tensor):
        en_tags, cn_tags = self.model.generate_tag(image)
        self._call_counter += 1
        degraded_en = [self._drop_tags(t) for t in en_tags]
        return degraded_en, cn_tags

    def forward(self, x: torch.Tensor):
        return self.model(x)

    def to(self, *args, **kwargs):
        self.model = self.model.to(*args, **kwargs)
        return self

    def eval(self):
        self.model.eval()
        return self

    def parameters(self, recurse: bool = True):
        return self.model.parameters(recurse=recurse)


def ensure_benchmark_dataset(
    target_dir: Union[str, Path] = "data/ram_benchmark",
    cifar_dir: Union[str, Path] = "data/cifar-10-batches-py",
) -> List[Tuple[str, Image.Image]]:
    """
    Loads verified CIFAR-10 photographic benchmark images from target_dir, or extracts
    them from real CIFAR-10 python batches into a clean directory with a SHA-256
    provenance manifest.

    Never generates synthetic placeholder images, never trusts unverified pre-existing
    files by filename or size, and never deletes or overwrites existing user files.
    """
    out_dir = Path(target_dir)

    # 1. Verify persisted PNGs + manifest against checksum-verified official CIFAR-10 batch
    verified_names = verify_benchmark_directory(out_dir, cifar_dir=cifar_dir)
    if len(verified_names) == len(BENCHMARK_SPECS):
        loaded: List[Tuple[str, Image.Image]] = []
        for filename, _, _ in BENCHMARK_SPECS:
            with Image.open(out_dir / filename) as src:
                loaded.append((filename, src.convert("RGB")))
        return loaded

    # 2. Preserve existing user data: never overwrite or trust unverified files
    image_exts = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
    if out_dir.exists():
        existing_entries = [
            p for p in out_dir.iterdir()
            if p.is_file() and (
                p.name == BENCHMARK_MANIFEST_FILENAME
                or p.suffix.lower() in image_exts
                or any(p.name == spec[0] for spec in BENCHMARK_SPECS)
            )
        ]
        if existing_entries:
            raise ValueError(
                f"Benchmark directory '{out_dir}' contains unverified or legacy placeholder "
                "files that could not be verified against an official CIFAR-10 batch. Existing "
                "files were preserved and will NOT be overwritten or trusted as CIFAR-10. Remove "
                "or move those files, or select a custom directory / ZIP upload."
            )

    # 3. Require genuine, checksum-verified CIFAR-10 batch data - no synthetic fallback
    cifar_batch, batch_md5, specs_map = _load_verified_cifar10_benchmark_specs(cifar_dir)

    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_images: Dict[str, Dict[str, Any]] = {}
    loaded_out: List[Tuple[str, Image.Image]] = []

    for filename, label_id, class_name in BENCHMARK_SPECS:
        cifar_idx, _, _, img = specs_map[filename]
        file_path = out_dir / filename
        img.save(file_path, "PNG")
        manifest_images[filename] = {
            "cifar_class_id": label_id,
            "cifar_class_name": class_name,
            "cifar_index": int(cifar_idx),
            "sha256": _sha256_file(file_path),
        }
        with Image.open(file_path) as src:
            loaded_out.append((filename, src.convert("RGB")))

    manifest = {
        "source": BENCHMARK_SOURCE_ID,
        "verified_cifar10": True,
        "batch_md5": batch_md5,
        "batch_sha256": _sha256_file(cifar_batch),
        "images": manifest_images,
    }
    (out_dir / BENCHMARK_MANIFEST_FILENAME).write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return loaded_out

def load_dataset_images(
    source: str = "directory",
    uploaded_zip: Optional[Any] = None,
    dir_path: Optional[Union[str, Path, List[Tuple[str, Image.Image]]]] = None,
    max_samples: int = 16,
    *,
    directory: Optional[Union[str, Path, List[Tuple[str, Image.Image]]]] = None,
    zip_file_or_bytes: Optional[Any] = None,
) -> Tuple[List[Tuple[str, Image.Image]], str]:
    """
    Loads dataset images from the specified source:
      - "benchmark": optional legacy CIFAR-10 image benchmark (data/ram_benchmark)
      - "zip": Uploaded ZIP archive containing images
      - "directory": Local directory path

    Accepts directory / dir_path and uploaded_zip / zip_file_or_bytes interchangeably.
    Discovers supported extensions: .png, .jpg, .jpeg, .webp, .bmp.
    Sorts image files deterministically and limits to max_samples.
    """
    effective_dir = directory if directory is not None else dir_path
    effective_zip = zip_file_or_bytes if zip_file_or_bytes is not None else uploaded_zip
    if source == "directory" and effective_dir is None and effective_zip is None:
        from config import get_ram_plus_paths
        effective_dir = get_ram_plus_paths()["ram_root"] / "upstream" / "images"

    # If an already-loaded list of (name, image) tuples was passed
    if isinstance(effective_dir, list):
        loaded_subset = effective_dir[:max_samples]
        return loaded_subset, f"Preloaded Dataset ({len(loaded_subset)} images)"

    SUPPORTED_EXTS = (".png", ".jpg", ".jpeg", ".webp", ".bmp")

    if effective_zip is not None or source == "zip":
        if effective_zip is None:
            raise ValueError("No ZIP file or bytes provided for ZIP dataset source.")
        images: List[Tuple[str, Image.Image]] = []
        zip_bytes = effective_zip.getvalue() if hasattr(effective_zip, "getvalue") else effective_zip
        with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as z:
            names = sorted([n for n in z.namelist() if n.lower().endswith(SUPPORTED_EXTS)])
            for name in names[:max_samples]:
                with z.open(name) as f:
                    img = Image.open(io.BytesIO(f.read())).convert("RGB")
                    images.append((Path(name).name, img))
        if len(images) == 0:
            raise ValueError("No valid image files (JPG, PNG, WEBP, BMP) found in uploaded ZIP archive.")
        return images, f"Uploaded ZIP ({len(images)} images)"

    elif effective_dir is not None and (source == "directory" or str(effective_dir) != "data/ram_benchmark"):
        dir_p = Path(effective_dir)
        if not dir_p.is_dir():
            raise ValueError(f"Directory '{effective_dir}' does not exist or is not a valid directory.")
        files = sorted([f for f in dir_p.iterdir() if f.is_file() and f.suffix.lower() in SUPPORTED_EXTS])
        images = []
        for f in files[:max_samples]:
            img = Image.open(f).convert("RGB")
            images.append((f.name, img))
        if len(images) == 0:
            raise ValueError(f"No valid images (PNG, JPG, WEBP, BMP) found in directory: {effective_dir}")
        return images, f"Directory ({dir_p.name}, {len(images)} images)"

    else:
        # Optional legacy CIFAR-10 image benchmark
        target = effective_dir if effective_dir is not None else "data/ram_benchmark"
        bench = ensure_benchmark_dataset(target)
        images = bench[:max_samples]
        return images, f"Legacy CIFAR-10 Image Benchmark ({len(images)} images)"


def perturb_image_tensor(
    tensor: torch.Tensor,
    epsilon: float = 8.0 / 255.0,
    seed: int = 42,
) -> torch.Tensor:
    """
    Applies deterministic, bounded L_inf random sign noise (not an adversarial attack):
      x_adv = clamp(x + eps * sign(noise), 0.0, 1.0)
    Guarantees strict compliance with the epsilon perturbation budget.
    """
    if not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("Noise epsilon must be finite and positive.")
    generator = torch.Generator(device=tensor.device).manual_seed(seed)
    noise = torch.randn(tensor.shape, device=tensor.device, dtype=tensor.dtype, generator=generator).sign()
    perturbed = tensor + float(epsilon) * noise
    return torch.clamp(perturbed, 0.0, 1.0)


def _dataset_fingerprint(dataset_images: List[Tuple[str, Image.Image]]) -> str:
    """Hash the ordered names and RGB pixels actually used by the evaluator."""
    digest = hashlib.sha256()
    for name, image in dataset_images:
        name_bytes = str(name).encode("utf-8")
        pixels = image.convert("RGB").resize((384, 384)).tobytes()
        digest.update(len(name_bytes).to_bytes(8, "big"))
        digest.update(name_bytes)
        digest.update(pixels)
    return digest.hexdigest()


def evaluate_ram_model_live(
    model: torch.nn.Module,
    preprocess: Any,
    model_name: str,
    dataset_images: List[Tuple[str, Image.Image]],
    dataset_name: str = "RAM++ Benchmark Suite",
    epsilon: float = 8.0 / 255.0,
    evaluate_adversarial: bool = True,
    device: Optional[torch.device] = None,
    progress_callback: Optional[Callable[[str, float], None]] = None,
    model_load_time_ms: Optional[float] = None,
    num_latency_repetitions: int = 3,
    compute_gt_quality: bool = False,
    verified_gt_filenames: Optional[Set[str]] = None,
    architecture: str = "ram_plus_swin_large",
    backbone: str = "Swin-Large",
    checkpoint_name: Optional[str] = None,
) -> Tuple[EvaluationSnapshot, Dict[str, Any]]:
    """
    Evaluates a live RAM++ vision-language model across a dataset of images,
    measuring clean tag predictions and tag retention under seeded random sign noise,
    tag loss/injection rates, latency (with warm-up and median reporting), and trust checks.

    Class-synonym smoke checks (Category C):
        These are computed only for filenames passed in ``verified_gt_filenames``;
        the caller must first verify that the images match the official CIFAR-10
        batch. A dataset name or ``compute_gt_quality`` alone does not establish
        provenance. The overlap metrics are not full multi-label precision, recall,
        or accuracy. Results are stored in ``raw_results["gt_quality"]`` and, when
        available, in the snapshot's ``class_synonym_match_*`` metrics and
        ``subject_recall_rate``.

    Note: GT metrics are NOT added to SUPPORTED_METRICS in regression_gate.py
    because they are dataset-specific and cannot be compared cross-model without
    identical ground-truth annotations.
    """
    target_device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(target_device).eval()

    try:
        from ram import inference
    except ImportError:
        inference = None

    if inference is None:
        # Check if caller passed a mock in sys.modules
        import sys
        if "ram" in sys.modules and hasattr(sys.modules["ram"], "inference"):
            inference = sys.modules["ram"].inference
        else:
            raise ImportError("The 'ram' package is required for live RAM++ evaluation. Please activate .venv-ram311.")

    num_samples = len(dataset_images)
    if num_samples == 0:
        raise ValueError("Cannot evaluate model on an empty dataset.")

    clean_tag_records: List[List[str]] = []
    adv_tag_records: List[List[str]] = []
    latencies_ms: List[float] = []
    jaccard_scores: List[float] = []
    retention_rates: List[float] = []
    tags_lost_list: List[int] = []
    new_tags_list: List[int] = []
    per_image_records: List[Dict[str, Any]] = []

    budget_checks: List[Dict[str, Any]] = []
    pixel_checks: List[Dict[str, Any]] = []

    from torchvision.transforms.functional import to_tensor as tv_to_tensor
    from torchvision import transforms

    imagenet_norm = transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    )

    # 0. Warm-up passes to prime GPU kernels and avoid timing outliers on CUDA
    is_mock_inference = hasattr(inference, "inference_ram") and hasattr(inference.inference_ram, "assert_called")
    if not is_mock_inference:
        with torch.no_grad():
            dummy_tensor = imagenet_norm(torch.zeros((1, 3, 384, 384))).to(target_device)
            for _ in range(2 if target_device.type == "cuda" else 1):
                try:
                    _ = inference.inference_ram(dummy_tensor, model)
                except Exception:
                    pass
            if target_device.type == "cuda":
                torch.cuda.synchronize(target_device)

    effective_reps = 1 if is_mock_inference or target_device.type == "cpu" else max(1, num_latency_repetitions)

    for idx, (img_name, pil_img) in enumerate(dataset_images):
        if progress_callback:
            frac = float(idx) / float(num_samples)
            progress_callback(f"Evaluating image {idx + 1}/{num_samples}: {img_name}...", frac)

        # 1. Base [0, 1] Pixel Tensor & Inference Input
        rgb_img = pil_img.convert("RGB").resize((384, 384))
        raw_pixel_tensor = tv_to_tensor(rgb_img).unsqueeze(0)  # [1, 3, 384, 384] in [0, 1]
        clean_tensor = imagenet_norm(raw_pixel_tensor.clone()).to(target_device)

        # Timed inference with multiple repetitions; record median latency for this sample
        rep_latencies: List[float] = []
        clean_en = ""
        for rep in range(effective_reps):
            if target_device.type == "cuda":
                torch.cuda.synchronize(target_device)
            t0 = time.perf_counter()
            with torch.no_grad():
                out_en, _ = inference.inference_ram(clean_tensor, model)
            if not isinstance(out_en, str):
                raise TypeError(f"RAM++ inference returned invalid clean tags for '{img_name}': expected a string.")
            if target_device.type == "cuda":
                torch.cuda.synchronize(target_device)
            t1 = time.perf_counter()
            rep_latencies.append((t1 - t0) * 1000.0)
            if rep == 0:
                clean_en = out_en

        median_img_latency = float(sorted(rep_latencies)[len(rep_latencies) // 2])
        latencies_ms.append(median_img_latency)

        c_tags = _normalize_tag_set(clean_en)
        clean_tag_records.append(c_tags)

        # 2. Random-noise stability evaluation (if enabled)
        if evaluate_adversarial:
            adv_pixel_tensor = perturb_image_tensor(raw_pixel_tensor, epsilon=epsilon, seed=idx + 100)
            adv_tensor = imagenet_norm(adv_pixel_tensor.clone()).to(target_device)

            budget_checks.append(check_perturbation_budget(raw_pixel_tensor, adv_pixel_tensor, epsilon))
            pixel_checks.append(check_pixel_range(adv_pixel_tensor))

            with torch.no_grad():
                adv_en, _ = inference.inference_ram(adv_tensor, model)
            if not isinstance(adv_en, str):
                raise TypeError(f"RAM++ inference returned invalid noisy-image tags for '{img_name}': expected a string.")

            a_tags = _normalize_tag_set(adv_en)
            adv_tag_records.append(a_tags)

            # Compare clean vs adv for this image
            c_set = set(c_tags)
            a_set = set(a_tags)
            overlap = c_set.intersection(a_set)
            lost = c_set.difference(a_set)
            new = a_set.difference(c_set)
            union = c_set.union(a_set)

            jaccard = len(overlap) / float(len(union)) * 100.0 if union else None
            retention = len(overlap) / float(len(c_set)) * 100.0 if c_set else None
            if jaccard is not None:
                jaccard_scores.append(jaccard)
            if retention is not None:
                retention_rates.append(retention)
            tags_lost_list.append(len(lost))
            new_tags_list.append(len(new))
            diff_tensor = (adv_pixel_tensor - raw_pixel_tensor).abs()
            per_image_records.append({
                "image_name": img_name,
                "clean_tags": c_tags,
                "adv_tags": a_tags,
                "overlap_tags": sorted(overlap),
                "lost_tags": sorted(lost),
                "new_tags": sorted(new),
                "jaccard": round(jaccard, 2) if jaccard is not None else None,
                "retention": round(retention, 2) if retention is not None else None,
                "latency_ms": round(median_img_latency, 2),
                "perturbation_evaluated": True,
                "adversarial_evaluated": False,
                "perturbation_linf": round(float(diff_tensor.max().item()), 6),
                "perturbation_l2": round(float(diff_tensor.pow(2).sum().sqrt().item()), 4),
                "perturbation_mean_abs": round(float(diff_tensor.mean().item()), 6),
            })
        else:
            pixel_checks.append(check_pixel_range(raw_pixel_tensor))
            per_image_records.append({
                "image_name": img_name,
                "clean_tags": c_tags,
                "adv_tags": None,
                "overlap_tags": None,
                "lost_tags": None,
                "new_tags": None,
                "jaccard": None,
                "retention": None,
                "latency_ms": round(median_img_latency, 2),
                "adversarial_evaluated": False,
                "perturbation_evaluated": False,
            })

    if progress_callback:
        progress_callback("Computing aggregate RAM++ metrics and running trust checks...", 0.9)

    # Ground-Truth Quality (Category C)
    # Available only for filenames supplied by a caller that verified CIFAR-10 images.
    _verified_set = set(verified_gt_filenames) if verified_gt_filenames else set()
    _want_gt = bool(_verified_set)
    gt_quality: Dict[str, Any] = {
        "per_image": {},
        "aggregate": {
            "mean_precision": None,
            "mean_recall": None,
            "mean_f1": None,
            "subject_recall_rate": None,
            "n_images_with_gt": 0,
            "metric_scope": "unavailable",
            "limitation_note": (
                "Ground-truth metrics unavailable: images are not verified against the "
                "official CIFAR-10 batch."
            ),
        },
    }
    if _want_gt:
        image_name_to_tags: Dict[str, List[str]] = {
            img_name: clean_tag_records[i]
            for i, (img_name, _) in enumerate(dataset_images)
        }
        gt_quality = evaluate_benchmark_quality(
            image_name_to_tags,
            verified_filenames=_verified_set,
        )
    agg_gt = gt_quality.get("aggregate", {})
    has_ground_truth = bool(gt_quality and agg_gt.get("n_images_with_gt", 0) > 0)

    # Aggregate Metrics
    mean_jaccard = float(sum(jaccard_scores) / len(jaccard_scores)) if jaccard_scores else None
    mean_retention = float(sum(retention_rates) / len(retention_rates)) if retention_rates else None
    median_latency = float(sorted(latencies_ms)[len(latencies_ms) // 2]) if latencies_ms else 0.0
    mean_latency = float(sum(latencies_ms) / len(latencies_ms)) if latencies_ms else 0.0
    avg_tags = float(sum(len(t) for t in clean_tag_records) / float(num_samples))
    mean_lost = float(sum(tags_lost_list) / len(tags_lost_list)) if tags_lost_list else None
    mean_new = float(sum(new_tags_list) / len(new_tags_list)) if new_tags_list else None
    semantic_consistency = mean_jaccard

    # Images with two empty tag sets have no meaningful overlap denominator.
    high_agreement_count = sum(1 for j in jaccard_scores if j >= 50.0)
    tag_agreement_rate = (float(high_agreement_count) / len(jaccard_scores)) * 100.0 if jaccard_scores else None

    # Trust Checks
    checks: Dict[str, Dict[str, Any]] = {}
    if budget_checks:
        checks["Perturbation budget"] = {
            "passed": all(check["passed"] for check in budget_checks),
            "details": f"Checked {len(budget_checks)} perturbed images; "
                       f"{sum(not check['passed'] for check in budget_checks)} failed the budget.",
        }
    checks["Pixel range"] = {
        "passed": all(check["passed"] for check in pixel_checks),
        "details": f"Checked {len(pixel_checks)} images; "
                   f"{sum(not check['passed'] for check in pixel_checks)} failed the pixel-range check.",
    }

    # Output validity check
    all_tags_valid = all(isinstance(tags, list) for tags in clean_tag_records)
    has_finite_latency = math.isfinite(median_latency) and median_latency > 0.0
    checks["Prediction outputs"] = {
        "passed": all_tags_valid and has_finite_latency,
        "details": f"Mean tags: {avg_tags:.1f}, median latency: {median_latency:.1f}ms",
    }

    # Metric consistency check
    measured_rates = [v for v in (mean_jaccard, mean_retention, tag_agreement_rate) if v is not None]
    metrics_valid = all(0.0 <= v <= 100.0 for v in measured_rates)
    checks["Metric consistency"] = {
        "passed": metrics_valid,
        "details": "All measured rates lie within [0, 100]" if measured_rates else "No perturbation rates were available.",
    }

    trust_flag = generate_trust_flag(checks)

    try:
        param_count = int(sum(p.numel() for p in model.parameters()))
        if param_count <= 1:
            param_count = None
    except Exception:
        param_count = None

    arch_str = str(architecture or "ram_plus_swin_large")
    is_orig_ram = arch_str.strip().lower() in ("ram", "ram_swin_large")

    extra_meta: Dict[str, Any] = {
        "model_output_mode": (
            "simulated_tag_drop" if isinstance(model, SimulatedDegradedRAMWrapper)
            else "unmodified_model_output"
        ),
        "adversarial_evaluated": False,
        "perturbation_evaluated": evaluate_adversarial,
        "perturbation_method": "seeded_random_sign_noise_v1" if evaluate_adversarial else "not_run",
        "perturbation_is_adversarial": False,
        "perturbation_seed_rule": "100 + image index" if evaluate_adversarial else None,
        "dataset_sha256": _dataset_fingerprint(dataset_images),
        "jaccard_sample_count": len(jaccard_scores),
        "retention_sample_count": len(retention_rates),
        "mean_latency_ms": round(mean_latency, 2),
        "median_latency_ms": round(median_latency, 2),
        "has_ground_truth": has_ground_truth,
        "backbone": str(backbone or "Swin-Large"),
        "device": str(target_device),
        "architecture_display": "RAM (ram)" if is_orig_ram else "RAM++ (ram_plus)",
    }
    if isinstance(model, SimulatedDegradedRAMWrapper):
        extra_meta["simulation"] = {
            "method": "deterministic_predicted_tag_drop",
            "drop_fraction": model.drop_fraction,
            "seed": model.seed,
        }
    if checkpoint_name:
        extra_meta["checkpoint_name"] = str(checkpoint_name)
    if param_count is not None:
        extra_meta["total_parameters"] = param_count
    if model_load_time_ms is not None:
        extra_meta["model_load_time_ms"] = round(float(model_load_time_ms), 2)

    metadata = EvaluationMetadata(
        model_name=str(model_name),
        dataset_name=str(dataset_name),
        num_samples=num_samples,
        epsilon=float(epsilon),
        task_type=TaskType.RAM_TAGGING.value,
        architecture=arch_str,
        evaluation_protocol="ram_standard_384",
        tag_vocabulary_name="ram_4585_tag_list",
        num_tags=4585,
        timestamp=datetime.now(timezone.utc).isoformat(),
        extra=extra_meta,
    )

    metrics = {
        "avg_tags_detected": round(avg_tags, 2),
        "mean_latency_ms": round(mean_latency, 2),
        "median_latency_ms": round(median_latency, 2),
    }
    for key, value in {
        "tag_agreement_rate": tag_agreement_rate,
        "mean_jaccard_similarity": mean_jaccard,
        "mean_tag_retention_rate": mean_retention,
        "tags_lost_per_image": mean_lost,
        "new_tags_per_image": mean_new,
        "semantic_consistency": semantic_consistency,
    }.items():
        if value is not None:
            metrics[key] = round(value, 2)
    # Category C: Partial class-synonym smoke-check metrics (verified benchmark only)
    if has_ground_truth:
        extra_meta["gt_quality_scope"] = agg_gt.get("metric_scope", "partial_class_synonym_smoke_check")
        metrics["class_synonym_match_precision"] = round(agg_gt.get("mean_precision") or 0.0, 4)
        metrics["class_synonym_match_recall"] = round(agg_gt.get("mean_recall") or 0.0, 4)
        metrics["class_synonym_match_f1"] = round(agg_gt.get("mean_f1") or 0.0, 4)
        metrics["subject_recall_rate"] = round(agg_gt.get("subject_recall_rate") or 0.0, 2)
        metrics["n_images_with_gt"] = int(agg_gt.get("n_images_with_gt") or 0)

    clean_trust_flag = {
        "status": str(trust_flag.get("status", "UNKNOWN")),
        "summary": str(trust_flag.get("summary", "")),
        "passed": int(trust_flag.get("passed", 0)),
        "failed": int(trust_flag.get("failed", 0)),
        "total": int(trust_flag.get("total", 0)),
    }

    snapshot = EvaluationSnapshot(
        metadata=metadata,
        metrics=metrics,
        trust_flag=clean_trust_flag,
        gradient_masking={
            "status": "NOT_RUN",
            "summary": "Gradient-masking diagnostics were not run for this evaluation.",
        },
        raw_checks=checks,
    )

    raw_results = {
        "clean_tags": clean_tag_records,
        "adv_tags": adv_tag_records,
        "latencies_ms": latencies_ms,
        "median_latency_ms": median_latency,
        "jaccard_scores": jaccard_scores,
        "retention_rates": retention_rates,
        "gt_quality": gt_quality,
        "per_image": per_image_records,
        "perturbation_method": extra_meta["perturbation_method"],
    }
    if model_load_time_ms is not None:
        raw_results["model_load_time_ms"] = float(model_load_time_ms)

    return snapshot, raw_results


def run_live_ram_regression_pipeline(
    baseline_model: torch.nn.Module,
    candidate_model: torch.nn.Module,
    preprocess: Optional[Any] = None,
    baseline_name: str = "Official_RAM++_Pretrained",
    candidate_name: str = "Candidate_RAM++_Model",
    dataset_source: str = "directory",
    uploaded_zip: Optional[Any] = None,
    dir_path: Optional[Union[str, Path]] = None,
    max_samples: int = 8,
    epsilon: float = 8.0 / 255.0,
    evaluate_adversarial: bool = True,
    existing_baseline_snapshot: Optional[EvaluationSnapshot] = None,
    thresholds: Optional[RegressionThresholds] = None,
    device: Optional[Union[str, torch.device]] = None,
    progress_callback: Optional[Callable[[str, float], None]] = None,
    *,
    directory: Optional[Union[str, Path]] = None,
    zip_file_or_bytes: Optional[Any] = None,
    dataset_images: Optional[List[Tuple[str, Image.Image]]] = None,
    images: Optional[Any] = None,
    image_names: Optional[Any] = None,
    dataset_name: Optional[str] = None,
    baseline_architecture: str = "ram_plus_swin_large",
    candidate_architecture: str = "ram_plus_swin_large",
    baseline_checkpoint_name: Optional[str] = None,
    candidate_checkpoint_name: Optional[str] = None,
    forensic_out: Optional[Dict[str, Any]] = None,
    verified_gt_filenames: Optional[Set[str]] = None,
) -> Tuple[EvaluationSnapshot, EvaluationSnapshot, RegressionGateResult]:
    """
    Orchestrates the complete live RAM++ model evaluation and regression gate pipeline.
    Accepts pre-loaded dataset_images/images or loads them via load_dataset_images.
    New evaluations use identical ordered images and seeded random noise for both models.
    The legacy ``evaluate_adversarial`` flag enables noise, not an adversarial attack.
    """
    if isinstance(device, str):
        target_device = torch.device(device)
    else:
        target_device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if thresholds is None:
        thresholds = RegressionThresholds()

    # Resolve images
    resolved_images: List[Tuple[str, Image.Image]]
    resolved_ds_name: str

    if dataset_images is not None:
        resolved_images = dataset_images[:max_samples]
        resolved_ds_name = dataset_name or f"Preloaded Dataset ({len(resolved_images)} images)"
    elif images is not None:
        if isinstance(images, list) and len(images) > 0 and isinstance(images[0], tuple):
            resolved_images = images[:max_samples]
        elif isinstance(images, list) and image_names is not None and isinstance(image_names, list):
            resolved_images = list(zip(image_names, images))[:max_samples]
        elif isinstance(images, list):
            resolved_images = [(f"image_{i+1:02d}.png", img) for i, img in enumerate(images[:max_samples])]
        else:
            resolved_images = []
        resolved_ds_name = dataset_name or f"Custom Dataset ({len(resolved_images)} images)"
    else:
        if progress_callback:
            progress_callback("Loading standardized RAM++ dataset images...", 0.05)
        resolved_images, auto_name = load_dataset_images(
            source=dataset_source,
            uploaded_zip=uploaded_zip,
            dir_path=dir_path,
            directory=directory,
            zip_file_or_bytes=zip_file_or_bytes,
            max_samples=max_samples,
        )
        resolved_ds_name = dataset_name or auto_name
        if (
            verified_gt_filenames is None
            and dataset_source == "benchmark"
            and uploaded_zip is None
            and zip_file_or_bytes is None
        ):
            bench_target = dir_path if dir_path is not None else (directory if directory is not None else "data/ram_benchmark")
            if isinstance(bench_target, (str, Path)):
                verified_gt_filenames = verify_benchmark_directory(bench_target)

    # 1. Baseline Evaluation (or reuse existing)
    base_raw: Dict[str, Any] = {}
    if existing_baseline_snapshot is not None:
        base_snap = existing_baseline_snapshot
    else:
        if progress_callback:
            progress_callback(f"Evaluating Baseline model ({baseline_name})...", 0.15)
        base_snap, base_raw = evaluate_ram_model_live(
            model=baseline_model,
            preprocess=preprocess,
            model_name=baseline_name,
            dataset_images=resolved_images,
            dataset_name=resolved_ds_name,
            epsilon=epsilon,
            evaluate_adversarial=evaluate_adversarial,
            device=target_device,
            progress_callback=progress_callback,
            verified_gt_filenames=verified_gt_filenames,
            architecture=baseline_architecture,
            checkpoint_name=baseline_checkpoint_name,
        )

    # 2. Candidate Evaluation
    if progress_callback:
        progress_callback(f"Evaluating Candidate model ({candidate_name})...", 0.55)
    cand_snap, cand_raw = evaluate_ram_model_live(
        model=candidate_model,
        preprocess=preprocess,
        model_name=candidate_name,
        dataset_images=resolved_images,
        dataset_name=resolved_ds_name,
        epsilon=epsilon,
        evaluate_adversarial=evaluate_adversarial,
        device=target_device,
        progress_callback=progress_callback,
        verified_gt_filenames=verified_gt_filenames,
        architecture=candidate_architecture,
        checkpoint_name=candidate_checkpoint_name,
    )
    if existing_baseline_snapshot is None and baseline_model is candidate_model:
        cand_snap.metadata.extra["comparison_mode"] = "self_consistency"

    if forensic_out is not None:
        forensic_out["images"] = resolved_images
        forensic_out["epsilon"] = float(epsilon)
        forensic_out["perturbation_evaluated"] = bool(evaluate_adversarial)
        forensic_out["perturbation_method"] = "seeded_random_sign_noise_v1" if evaluate_adversarial else "not_run"
        forensic_out["baseline_per_image"] = base_raw.get("per_image", [])
        forensic_out["candidate_per_image"] = cand_raw.get("per_image", [])

    # 3. Security Regression Gate Decision
    if progress_callback:
        progress_callback("Executing Model Security Regression Gate on snapshots...", 0.95)

    gate_result = evaluate_regression_gate(base_snap, cand_snap, thresholds=thresholds)

    return base_snap, cand_snap, gate_result
