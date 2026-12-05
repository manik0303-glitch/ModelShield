"""Shared, bounded loading of image uploads and ZIP archives."""

import io
import zipfile
from pathlib import PurePosixPath

from blue_team.semantic_firewall.batch import (
    DEFAULT_MAX_BATCH_IMAGES,
    DEFAULT_MAX_UNCOMPRESSED_BYTES,
    SUPPORTED_IMAGE_EXTENSIONS,
    inspect_zip_archive,
)
from blue_team.semantic_firewall.image_validation import DEFAULT_MAX_FILE_SIZE_BYTES
from ui.workspace_kit import upload_bytes


def batch_sources(uploads, archive: bool):
    """Read bounded image uploads or a security-inspected ZIP without extraction."""
    if archive:
        raw, _ = upload_bytes(uploads)
        inspection = inspect_zip_archive(raw)
        if not inspection.valid:
            raise ValueError(inspection.error)
        entries = []
        with zipfile.ZipFile(io.BytesIO(raw)) as zf:
            for info in zf.infolist():
                if info.is_dir() or info.filename not in inspection.image_entries:
                    continue
                if info.file_size > DEFAULT_MAX_FILE_SIZE_BYTES:
                    raise ValueError(f"Image '{info.filename}' exceeds the 20 MB per-image limit.")
                with zf.open(info) as source:
                    entries.append((info.filename, source.read()))
        return entries, inspection.unsupported_entries

    if len(uploads) > DEFAULT_MAX_BATCH_IMAGES:
        raise ValueError(f"At most {DEFAULT_MAX_BATCH_IMAGES} images can be processed at once.")
    entries = []
    total = 0
    for uploaded in uploads:
        raw, name = upload_bytes(uploaded)
        if PurePosixPath(name.replace("\\", "/")).suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
            raise ValueError(f"Unsupported image file: {name}")
        if len(raw) > DEFAULT_MAX_FILE_SIZE_BYTES:
            raise ValueError(f"Image '{name}' exceeds the 20 MB per-image limit.")
        total += len(raw)
        if total > DEFAULT_MAX_UNCOMPRESSED_BYTES:
            raise ValueError("Images exceed the 250 MB total size limit.")
        entries.append((name, raw))
    return entries, []
