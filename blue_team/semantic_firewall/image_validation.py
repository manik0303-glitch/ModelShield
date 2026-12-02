"""
Input image validation and SHA-256 fingerprinting for the Semantic Security Firewall.

Never trusts user-supplied filenames or extensions alone; verifies image decodability,
format, dimensions, and RGB conversion before allowing model inference.
"""

from __future__ import annotations

import hashlib
import io
import os
from pathlib import Path
from typing import Tuple

from PIL import Image, ImageOps, UnidentifiedImageError

from blue_team.semantic_firewall.schemas import ImageValidationResult

SUPPORTED_IMAGE_FORMATS = {"JPEG", "PNG", "WEBP", "BMP"}
DEFAULT_MAX_FILE_SIZE_BYTES = 20 * 1024 * 1024  # 20 MB
MIN_IMAGE_DIM = 16
MAX_IMAGE_DIM = 8192


def _sanitize_filename(filename: str) -> str:
    base = Path(str(filename or "uploaded_image")).name
    cleaned = "".join(ch if (ch.isalnum() or ch in "._-") else "_" for ch in base)
    return cleaned[:120] or "uploaded_image"


def validate_image_input(
    image_bytes: bytes,
    filename: str = "uploaded_image",
    max_file_size_bytes: int = DEFAULT_MAX_FILE_SIZE_BYTES,
    min_dim: int = MIN_IMAGE_DIM,
    max_dim: int = MAX_IMAGE_DIM,
) -> ImageValidationResult:
    """
    Validates raw uploaded image bytes before RAM++ inference.

    Checks:
      1. Non-empty bytes and file size limit.
      2. Image decodability via PIL verify() + full load().
      3. Format in SUPPORTED_IMAGE_FORMATS (JPEG, PNG, WEBP, BMP).
      4. Dimensions within [min_dim, max_dim].
      5. Clean RGB conversion.
      6. SHA-256 fingerprint of raw bytes.
    """
    safe_name = _sanitize_filename(filename)

    if not isinstance(image_bytes, (bytes, bytearray)) or len(image_bytes) == 0:
        return ImageValidationResult(
            valid=False,
            error="Empty or invalid image payload.",
            filename=safe_name,
            file_size_bytes=0,
        )

    raw = bytes(image_bytes)
    size_bytes = len(raw)
    sha256_hex = hashlib.sha256(raw).hexdigest()

    if size_bytes > max_file_size_bytes:
        max_mb = max_file_size_bytes / (1024 * 1024)
        return ImageValidationResult(
            valid=False,
            error=f"File size ({size_bytes / (1024 * 1024):.2f} MB) exceeds limit ({max_mb:.1f} MB).",
            filename=safe_name,
            file_size_bytes=size_bytes,
            sha256=sha256_hex,
        )

    try:
        with Image.open(io.BytesIO(raw)) as probe:
            img_format = (probe.format or "").upper()
            probe.verify()
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        return ImageValidationResult(
            valid=False,
            error=f"Invalid or corrupted image file: {exc}",
            filename=safe_name,
            file_size_bytes=size_bytes,
            sha256=sha256_hex,
        )

    if img_format not in SUPPORTED_IMAGE_FORMATS:
        return ImageValidationResult(
            valid=False,
            error=f"Unsupported image format '{img_format or 'UNKNOWN'}'. Allowed: {', '.join(sorted(SUPPORTED_IMAGE_FORMATS))}.",
            filename=safe_name,
            file_size_bytes=size_bytes,
            format=img_format or None,
            sha256=sha256_hex,
        )

    try:
        with Image.open(io.BytesIO(raw)) as img:
            img.load()
            img = ImageOps.exif_transpose(img)
            width, height = img.size
            if width < min_dim or height < min_dim:
                return ImageValidationResult(
                    valid=False,
                    error=f"Image dimensions ({width}×{height}) below minimum ({min_dim}×{min_dim}).",
                    filename=safe_name,
                    file_size_bytes=size_bytes,
                    format=img_format,
                    width=width,
                    height=height,
                    sha256=sha256_hex,
                )
            if width > max_dim or height > max_dim:
                return ImageValidationResult(
                    valid=False,
                    error=f"Image dimensions ({width}×{height}) exceed maximum ({max_dim}×{max_dim}).",
                    filename=safe_name,
                    file_size_bytes=size_bytes,
                    format=img_format,
                    width=width,
                    height=height,
                    sha256=sha256_hex,
                )
            if img.mode in ("RGBA", "LA", "PA") or (img.mode == "P" and "transparency" in img.info):
                rgba = img.convert("RGBA")
                bg = Image.new("RGB", rgba.size, (255, 255, 255))
                bg.paste(rgba, mask=rgba.split()[-1])
                rgb_img = bg
            else:
                rgb_img = img.convert("RGB")
    except Exception as exc:
        return ImageValidationResult(
            valid=False,
            error=f"Failed RGB image decoding: {exc}",
            filename=safe_name,
            file_size_bytes=size_bytes,
            format=img_format,
            sha256=sha256_hex,
        )

    return ImageValidationResult(
        valid=True,
        error=None,
        filename=safe_name,
        file_size_bytes=size_bytes,
        format=img_format,
        width=width,
        height=height,
        sha256=sha256_hex,
        rgb_image=rgb_img,
    )
