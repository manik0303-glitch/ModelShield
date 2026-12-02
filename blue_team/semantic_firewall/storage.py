"""
Safe JSON persistence for Semantic Security Firewall policy profiles, audit events,
and batch metadata.

Uses JSON only (no pickle). Stores SHA-256 input fingerprints and metadata,
never raw uploaded image contents.

Windows-safe atomic persistence:
  - Serializes read-modify-write operations per target file with a re-entrant lock.
  - Writes to a uniquely named temporary file in the same directory, flushes, fsyncs,
    and closes before replacing.
  - Retries os.replace() on transient Windows PermissionError (WinError 5) with
    bounded exponential backoff.
  - Cleans up temporary files on both success and failure without ever truncating
    or deleting the existing target file before replacement succeeds.
"""

from __future__ import annotations

import io
import json
import os
import tempfile
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

from PIL import Image, ImageOps

from blue_team.semantic_firewall.policy import build_default_profiles
from blue_team.semantic_firewall.schemas import BatchSummary, PolicyProfile, SecurityEvent

DEFAULT_STORAGE_DIR = Path("data/semantic_firewall")

_LOCKS_GUARD = threading.Lock()
_PATH_LOCKS: Dict[Path, threading.RLock] = {}


class StoragePersistenceError(RuntimeError):
    """Raised when atomic JSON persistence fails after bounded retries."""


def _get_path_lock(target: Path) -> threading.RLock:
    resolved = target.resolve()
    with _LOCKS_GUARD:
        lock = _PATH_LOCKS.get(resolved)
        if lock is None:
            lock = threading.RLock()
            _PATH_LOCKS[resolved] = lock
        return lock


def _atomic_write_json(
    target: Path,
    payload: object,
    *,
    max_retries: int = 8,
    base_delay_s: float = 0.01,
    max_delay_s: float = 0.15,
) -> None:
    """
    Atomically writes JSON payload to `target` using a unique temporary file,
    explicit flush/fsync/close, and bounded exponential backoff on PermissionError.
    """
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=str(target.parent),
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as tmp_file:
            tmp_path = Path(tmp_file.name)
            json.dump(payload, tmp_file, indent=2)
            tmp_file.flush()
            os.fsync(tmp_file.fileno())

        last_exc: OptionalError = None
        for attempt in range(max_retries):
            try:
                os.replace(str(tmp_path), str(target))
                tmp_path = None
                return
            except PermissionError as exc:
                last_exc = exc
                if attempt == max_retries - 1:
                    break
                delay = min(base_delay_s * (2 ** attempt), max_delay_s)
                time.sleep(delay)

        raise StoragePersistenceError(
            f"Failed to persist '{target.name}' after {max_retries} attempts due to file lock: {last_exc}"
        ) from last_exc
    except StoragePersistenceError:
        raise
    except OSError as exc:
        raise StoragePersistenceError(f"Failed to persist '{target.name}': {exc}") from exc
    finally:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


OptionalError = Union[PermissionError, None]


class FirewallStorage:
    """Manages thread-safe, Windows-compatible JSON persistence."""

    def __init__(
        self,
        base_dir: Union[str, Path] = DEFAULT_STORAGE_DIR,
        max_review_images: int = 500,
        max_review_storage_bytes: int = 250 * 1024 * 1024,
    ):
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.policies_path = self.base_dir / "policies.json"
        self.events_path = self.base_dir / "events.json"
        self.batches_path = self.base_dir / "batches.json"
        self.review_images_dir = self.base_dir / "review_images"
        self.review_images_dir.mkdir(parents=True, exist_ok=True)
        self.max_review_images = max_review_images
        self.max_review_storage_bytes = max_review_storage_bytes

    def save_review_image(
        self,
        event_id: str,
        rgb_image: Optional[Image.Image] = None,
        raw_bytes: Optional[bytes] = None,
        image_format: Optional[str] = None,
    ) -> Optional[str]:
        """
        Persists original uploaded image bytes (preferred) or validated RGB image
        under a generated filename for sharp, full-resolution visual human review.
        Enforces retention count and storage byte limits.
        """
        safe_id = "".join(ch for ch in str(event_id) if ch.isalnum() or ch in "-_")
        if not safe_id:
            return None

        ext_map = {"JPEG": ".jpg", "JPG": ".jpg", "PNG": ".png", "WEBP": ".webp", "BMP": ".bmp"}
        if raw_bytes is not None and len(raw_bytes) > 0:
            ext = ext_map.get((image_format or "").upper(), ".png")
            filename = f"{safe_id}{ext}"
            target = self.review_images_dir / filename
            try:
                target.write_bytes(bytes(raw_bytes))
                self._enforce_review_image_limits()
                return filename
            except OSError:
                return None

        if rgb_image is None:
            return None
        filename = f"{safe_id}.png"
        target = self.review_images_dir / filename
        try:
            rgb_image.convert("RGB").save(target, format="PNG")
            self._enforce_review_image_limits()
            return filename
        except OSError:
            return None

    def load_review_image_bytes(self, image_ref: Optional[str]) -> Optional[bytes]:
        """Returns the exact persisted original image bytes for a generated image_ref."""
        if not image_ref or "/" in image_ref or "\\" in image_ref or ".." in image_ref:
            return None
        target = self.review_images_dir / image_ref
        if not target.is_file():
            return None
        try:
            return target.read_bytes()
        except OSError:
            return None

    def load_review_image(self, image_ref: Optional[str]) -> Optional[Image.Image]:
        """
        Loads a persisted review image at full original resolution with EXIF
        orientation applied; returns None if unavailable or corrupted.
        """
        if not image_ref or "/" in image_ref or "\\" in image_ref or ".." in image_ref:
            return None
        target = self.review_images_dir / image_ref
        if not target.is_file():
            return None
        try:
            with Image.open(target) as img:
                img.load()
                transposed = ImageOps.exif_transpose(img)
                if transposed.mode in ("RGBA", "LA", "PA") or (
                    transposed.mode == "P" and "transparency" in transposed.info
                ):
                    return transposed.convert("RGBA")
                return transposed.convert("RGB")
        except Exception:
            return None

    def _enforce_review_image_limits(self) -> None:
        files = sorted(
            (p for p in self.review_images_dir.iterdir() if p.is_file()),
            key=lambda p: p.stat().st_mtime,
        )
        total_bytes = sum(p.stat().st_size for p in files)
        while files and (len(files) > self.max_review_images or total_bytes > self.max_review_storage_bytes):
            oldest = files.pop(0)
            try:
                sz = oldest.stat().st_size
                oldest.unlink()
                total_bytes -= sz
            except OSError:
                break

    def load_policies(self) -> Tuple[str, Dict[str, PolicyProfile]]:
        """Loads persisted policy profiles and active policy_id, or defaults if absent."""
        defaults = build_default_profiles()
        lock = _get_path_lock(self.policies_path)
        with lock:
            if not self.policies_path.is_file():
                self.save_policies("balanced_default", defaults)
                return "balanced_default", defaults

            try:
                with open(self.policies_path, "r", encoding="utf-8") as f:
                    payload = json.load(f)
                active_id = str(payload.get("active_policy_id", "balanced_default"))
                raw_profiles = payload.get("profiles", {})
                profiles: Dict[str, PolicyProfile] = {}
                for pid, pdata in raw_profiles.items():
                    if isinstance(pdata, dict):
                        profiles[pid] = PolicyProfile.from_dict(pdata)
                if not profiles:
                    return "balanced_default", defaults
                if active_id not in profiles:
                    active_id = next(iter(profiles))
                return active_id, profiles
            except Exception:
                return "balanced_default", defaults

    def save_policies(self, active_policy_id: str, profiles: Dict[str, PolicyProfile]) -> None:
        payload = {
            "active_policy_id": active_policy_id,
            "profiles": {pid: prof.to_dict() for pid, prof in profiles.items()},
        }
        with _get_path_lock(self.policies_path):
            _atomic_write_json(self.policies_path, payload)

    def load_events(self) -> List[SecurityEvent]:
        with _get_path_lock(self.events_path):
            if not self.events_path.is_file():
                return []
            try:
                with open(self.events_path, "r", encoding="utf-8") as f:
                    raw = json.load(f)
                if not isinstance(raw, list):
                    return []
                return [SecurityEvent.from_dict(item) for item in raw if isinstance(item, dict)]
            except Exception:
                return []

    def save_events(self, events: List[SecurityEvent]) -> None:
        payload = [e.to_dict() for e in events]
        with _get_path_lock(self.events_path):
            _atomic_write_json(self.events_path, payload)

    def append_event(self, event: SecurityEvent) -> None:
        with _get_path_lock(self.events_path):
            events = self.load_events()
            events.append(event)
            self.save_events(events)

    def update_event(self, updated_event: SecurityEvent) -> bool:
        with _get_path_lock(self.events_path):
            events = self.load_events()
            for idx, ev in enumerate(events):
                if ev.event_id == updated_event.event_id:
                    events[idx] = updated_event
                    self.save_events(events)
                    return True
            return False

    def load_batches(self) -> List[BatchSummary]:
        with _get_path_lock(self.batches_path):
            if not self.batches_path.is_file():
                return []
            try:
                with open(self.batches_path, "r", encoding="utf-8") as f:
                    raw = json.load(f)
                if not isinstance(raw, list):
                    return []
                return [BatchSummary.from_dict(item) for item in raw if isinstance(item, dict)]
            except Exception:
                return []

    def save_batches(self, batches: List[BatchSummary]) -> None:
        payload = [b.to_dict() for b in batches]
        with _get_path_lock(self.batches_path):
            _atomic_write_json(self.batches_path, payload)

    def append_batch(self, batch: BatchSummary) -> None:
        with _get_path_lock(self.batches_path):
            batches = self.load_batches()
            batches.append(batch)
            self.save_batches(batches)

    def reset_history(self) -> int:
        """
        Deletes all persisted events, batches, and firewall-owned review images
        while preserving policies.json. Returns the number of deleted image files.
        """
        self.save_events([])
        self.save_batches([])
        deleted_images = 0
        if self.review_images_dir.is_dir():
            for item in self.review_images_dir.iterdir():
                if item.is_file():
                    try:
                        item.unlink()
                        deleted_images += 1
                    except OSError:
                        pass
        return deleted_images

    def reset_all(self) -> int:
        """
        Deletes all test history (events, batches, review images) AND restores
        default policy profiles.
        """
        deleted = self.reset_history()
        defaults = build_default_profiles()
        self.save_policies("balanced_default", defaults)
        return deleted
