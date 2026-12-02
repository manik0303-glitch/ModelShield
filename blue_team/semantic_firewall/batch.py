"""
Secure ZIP-based Batch Image Inspection for the Semantic Security Firewall.

Security guarantees:
  - Inspects ZIP central directory before reading any entry.
  - Rejects path traversal (.. / absolute paths / drive letters / null bytes).
  - Rejects symlinks, nested archives (.zip/.tar/.gz/.7z/.rar), and zip bombs.
  - Enforces configurable max image count, compressed size, and uncompressed size.
  - Reads and processes entries sequentially in-memory (never extracts to disk,
    never loads all images into RAM at once, never executes archive contents).
  - Validates every image via validate_image_input() (never trusts extension alone).
"""

from __future__ import annotations

import io
import os
import posixpath
import stat
import time
import uuid
import zipfile
from dataclasses import dataclass, field
from pathlib import PurePosixPath
from typing import Callable, List, Optional, Tuple

from PIL import Image

from blue_team.semantic_firewall.image_validation import DEFAULT_MAX_FILE_SIZE_BYTES
from blue_team.semantic_firewall.schemas import BatchSummary, FirewallResult
from blue_team.semantic_firewall.time_utils import utc_now_iso

SUPPORTED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
NESTED_ARCHIVE_EXTENSIONS = {".zip", ".tar", ".gz", ".tgz", ".bz2", ".xz", ".7z", ".rar"}

DEFAULT_MAX_BATCH_IMAGES = 100
DEFAULT_MAX_ZIP_BYTES = 100 * 1024 * 1024  # 100 MB compressed
DEFAULT_MAX_UNCOMPRESSED_BYTES = 250 * 1024 * 1024  # 250 MB total uncompressed
DEFAULT_MAX_COMPRESSION_RATIO = 50.0


class ZipSecurityError(ValueError):
    """Raised when a ZIP archive violates security or resource limits."""


@dataclass
class ZipInspectionResult:
    valid: bool
    error: Optional[str] = None
    image_entries: List[str] = field(default_factory=list)
    unsupported_entries: List[str] = field(default_factory=list)
    total_uncompressed_bytes: int = 0
    compressed_bytes: int = 0


def _is_unsafe_zip_path(name: str) -> bool:
    if not name or "\x00" in name:
        return True
    normalized = name.replace("\\", "/")
    if normalized.startswith("/") or (len(normalized) >= 2 and normalized[1] == ":"):
        return True
    parts = PurePosixPath(normalized).parts
    if ".." in parts:
        return True
    clean = posixpath.normpath(normalized)
    if clean.startswith("../") or clean == "..":
        return True
    return False


def _is_symlink_entry(info: zipfile.ZipInfo) -> bool:
    mode = (info.external_attr >> 16) & 0o170000
    return mode == stat.S_IFLNK


def _is_ignored_metadata_entry(name: str) -> bool:
    normalized = name.replace("\\", "/")
    base = posixpath.basename(normalized)
    return (
        normalized.startswith("__MACOSX/")
        or "/__MACOSX/" in normalized
        or base in (".DS_Store", "Thumbs.db")
    )


def inspect_zip_archive(
    zip_bytes: bytes,
    max_images: int = DEFAULT_MAX_BATCH_IMAGES,
    max_zip_bytes: int = DEFAULT_MAX_ZIP_BYTES,
    max_uncompressed_bytes: int = DEFAULT_MAX_UNCOMPRESSED_BYTES,
    max_single_file_bytes: int = DEFAULT_MAX_FILE_SIZE_BYTES,
) -> ZipInspectionResult:
    """
    Safely inspects a ZIP archive in memory without extracting to disk.
    Raises no unhandled exceptions; returns ZipInspectionResult(valid=False, error=...) on rejection.
    """
    if not isinstance(zip_bytes, (bytes, bytearray)) or len(zip_bytes) == 0:
        return ZipInspectionResult(valid=False, error="Empty or invalid ZIP payload.")

    raw = bytes(zip_bytes)
    if len(raw) > max_zip_bytes:
        return ZipInspectionResult(
            valid=False,
            error=f"ZIP archive size ({len(raw) / (1024 * 1024):.1f} MB) exceeds limit ({max_zip_bytes / (1024 * 1024):.1f} MB).",
            compressed_bytes=len(raw),
        )

    try:
        zf = zipfile.ZipFile(io.BytesIO(raw), "r")
    except (zipfile.BadZipFile, OSError, ValueError) as exc:
        return ZipInspectionResult(
            valid=False,
            error=f"Invalid or corrupted ZIP archive: {exc}",
            compressed_bytes=len(raw),
        )

    image_entries: List[str] = []
    unsupported_entries: List[str] = []
    total_uncompressed = 0

    with zf:
        infos = zf.infolist()
        if not infos:
            return ZipInspectionResult(
                valid=False,
                error="ZIP archive is empty.",
                compressed_bytes=len(raw),
            )

        for info in infos:
            if _is_unsafe_zip_path(info.filename):
                return ZipInspectionResult(
                    valid=False,
                    error=f"Security rejection: unsafe path traversal entry '{info.filename}'.",
                    compressed_bytes=len(raw),
                )

            if _is_symlink_entry(info):
                return ZipInspectionResult(
                    valid=False,
                    error=f"Security rejection: symbolic link entry '{info.filename}' is not allowed.",
                    compressed_bytes=len(raw),
                )

            if info.is_dir() or _is_ignored_metadata_entry(info.filename):
                continue

            total_uncompressed += info.file_size
            if total_uncompressed > max_uncompressed_bytes:
                return ZipInspectionResult(
                    valid=False,
                    error=(
                        f"Security rejection: total uncompressed size exceeds limit "
                        f"({max_uncompressed_bytes / (1024 * 1024):.1f} MB)."
                    ),
                    compressed_bytes=len(raw),
                    total_uncompressed_bytes=total_uncompressed,
                )

            if info.compress_size > 0 and info.file_size > 1024 * 1024:
                ratio = info.file_size / info.compress_size
                if ratio > DEFAULT_MAX_COMPRESSION_RATIO:
                    return ZipInspectionResult(
                        valid=False,
                        error=f"Security rejection: suspicious compression ratio ({ratio:.1f}x) on '{info.filename}'.",
                        compressed_bytes=len(raw),
                    )

            ext = os.path.splitext(info.filename)[1].lower()
            if ext in NESTED_ARCHIVE_EXTENSIONS:
                return ZipInspectionResult(
                    valid=False,
                    error=f"Security rejection: nested archive '{info.filename}' is not allowed.",
                    compressed_bytes=len(raw),
                )

            # Peek at first 4 bytes to catch disguised nested ZIPs even with renamed extensions
            try:
                with zf.open(info, "r") as entry_stream:
                    magic = entry_stream.read(4)
                if magic.startswith(b"PK\x03\x04"):
                    return ZipInspectionResult(
                        valid=False,
                        error=f"Security rejection: nested ZIP signature detected in '{info.filename}'.",
                        compressed_bytes=len(raw),
                    )
            except RuntimeError as exc:
                return ZipInspectionResult(
                    valid=False,
                    error=f"Security rejection: cannot read encrypted or restricted entry '{info.filename}': {exc}",
                    compressed_bytes=len(raw),
                )

            if ext in SUPPORTED_IMAGE_EXTENSIONS:
                if info.file_size > max_single_file_bytes:
                    # Still include it so per-image validation records an explicit error rather than crashing
                    pass
                image_entries.append(info.filename)
            else:
                unsupported_entries.append(info.filename)

        if len(image_entries) > max_images:
            return ZipInspectionResult(
                valid=False,
                error=f"Image count ({len(image_entries)}) exceeds configured maximum ({max_images}).",
                compressed_bytes=len(raw),
                total_uncompressed_bytes=total_uncompressed,
            )

        if not image_entries:
            return ZipInspectionResult(
                valid=False,
                error="No supported image files (JPG, JPEG, PNG, WEBP, BMP) found in ZIP archive.",
                unsupported_entries=unsupported_entries,
                compressed_bytes=len(raw),
                total_uncompressed_bytes=total_uncompressed,
            )

    return ZipInspectionResult(
        valid=True,
        error=None,
        image_entries=image_entries,
        unsupported_entries=unsupported_entries,
        total_uncompressed_bytes=total_uncompressed,
        compressed_bytes=len(raw),
    )


def execute_zip_batch(
    firewall,
    zip_bytes: bytes,
    archive_name: str,
    infer_fn: Optional[Callable[[Image.Image], Tuple[str, str]]],
    model_identity: str = "RAM++_SwinLarge_Official",
    max_images: int = DEFAULT_MAX_BATCH_IMAGES,
    max_zip_bytes: int = DEFAULT_MAX_ZIP_BYTES,
    max_uncompressed_bytes: int = DEFAULT_MAX_UNCOMPRESSED_BYTES,
    progress_callback: Optional[Callable[[int, int, int, int, str], None]] = None,
) -> Tuple[BatchSummary, List[FirewallResult]]:
    """
    Validates a ZIP archive and processes each supported image sequentially,
    linking every persisted request to a shared Batch ID.
    """
    inspection = inspect_zip_archive(
        zip_bytes=zip_bytes,
        max_images=max_images,
        max_zip_bytes=max_zip_bytes,
        max_uncompressed_bytes=max_uncompressed_bytes,
    )
    if not inspection.valid:
        raise ZipSecurityError(inspection.error or "Invalid ZIP archive.")

    batch_id = f"batch-{uuid.uuid4().hex[:10]}"
    created_at = utc_now_iso()
    profile = firewall.get_active_profile()

    total_images = len(inspection.image_entries)
    validated_count = 0
    processed_count = 0
    error_count = 0
    results: List[FirewallResult] = []
    request_ids: List[str] = []

    with zipfile.ZipFile(io.BytesIO(bytes(zip_bytes)), "r") as zf:
        for entry_name in inspection.image_entries:
            t0 = time.perf_counter()
            entry_bytes = zf.read(entry_name)
            val_res, fw_res = firewall.inspect_and_enforce(
                image_bytes=entry_bytes,
                filename=entry_name,
                infer_fn=infer_fn,
                model_identity=model_identity,
                batch_id=batch_id,
                processing_time_ms=(time.perf_counter() - t0) * 1000.0,
            )
            # Release raw bytes and RGB image reference promptly
            del entry_bytes
            val_res.rgb_image = None

            if val_res.valid:
                validated_count += 1
            if fw_res.error is not None:
                error_count += 1
            processed_count += 1
            results.append(fw_res)
            request_ids.append(fw_res.request_id)

            if progress_callback is not None:
                progress_callback(
                    processed_count,
                    total_images,
                    validated_count,
                    error_count,
                    entry_name,
                )

    summary = BatchSummary(
        batch_id=batch_id,
        created_at_utc=created_at,
        completed_at_utc=utc_now_iso(),
        archive_name=archive_name,
        policy_id=profile.policy_id,
        policy_version=profile.version,
        total_discovered=total_images + len(inspection.unsupported_entries),
        supported_count=total_images,
        unsupported_files=list(inspection.unsupported_entries),
        validated_count=validated_count,
        processed_count=processed_count,
        error_count=error_count,
        request_ids=request_ids,
    )
    firewall.storage.append_batch(summary)
    return summary, results
