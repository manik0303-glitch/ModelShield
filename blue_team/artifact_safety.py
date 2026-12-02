"""Static artifact safety & integrity verification without executing untrusted checkpoints."""

from __future__ import annotations

import hashlib
import io
import json
import pickletools
import struct
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

from blue_team.models import StaticSafetyReport

# Conservative allowlist of globals required to reconstruct pure tensor state dicts.
# Any global outside this set causes static inspection to flag the checkpoint as unsafe.
SAFE_TORCH_PICKLE_GLOBALS: Set[str] = {
    "collections.OrderedDict",
    "torch._utils._rebuild_tensor",
    "torch._utils._rebuild_tensor_v2",
    "torch._utils._rebuild_parameter",
    "torch.Size",
    "torch.BFloat16Storage",
    "torch.BoolStorage",
    "torch.ByteStorage",
    "torch.CharStorage",
    "torch.DoubleStorage",
    "torch.FloatStorage",
    "torch.HalfStorage",
    "torch.IntStorage",
    "torch.LongStorage",
    "torch.ShortStorage",
    "torch.storage._load_from_bytes",
    "_codecs.encode",
    "numpy.core.multiarray._reconstruct",
    "numpy._core.multiarray._reconstruct",
    "numpy.ndarray",
    "numpy.dtype",
}

SUSPICIOUS_GLOBAL_PREFIXES: Tuple[str, ...] = (
    "os.",
    "posix.",
    "nt.",
    "subprocess.",
    "builtins.",
    "sys.",
    "importlib.",
    "pty.",
    "socket.",
    "urllib.",
    "http.",
    "shutil.",
    "marshal.",
    "types.",
    "operator.",
    "webbrowser.",
)

SUPPORTED_EXTENSIONS: Set[str] = {".pth", ".pt", ".bin", ".safetensors"}
MAX_PICKLE_STREAM_SCAN_BYTES = 16 * 1024 * 1024  # 16 MB metadata stream safety cap


def compute_file_sha256(file_path: str | Path) -> str:
    """Compute SHA-256 hex digest using bounded streaming reads."""
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint file not found: {path}")
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _scan_pickle_opcodes(stream: io.BufferedReader | io.BytesIO) -> Tuple[int, List[str], List[str], List[str]]:
    """
    Scan pickle opcodes without executing unpickling.

    Returns (op_count, referenced_globals, blocked_globals, errors).
    """
    op_count = 0
    referenced: List[str] = []
    seen: Set[str] = set()
    blocked: List[str] = []
    errors: List[str] = []
    stack_strings: List[Optional[str]] = []

    def _record_global(fqn: str) -> None:
        if fqn not in seen:
            seen.add(fqn)
            referenced.append(fqn)
        if fqn not in SAFE_TORCH_PICKLE_GLOBALS and fqn not in blocked:
            blocked.append(fqn)

    try:
        for opcode, arg, _pos in pickletools.genops(stream):
            op_count += 1
            name = opcode.name
            if name in ("SHORT_BINUNICODE", "BINUNICODE", "BINUNICODE8", "UNICODE", "SHORT_BINSTRING", "BINSTRING", "STRING"):
                stack_strings.append(str(arg) if isinstance(arg, str) else None)
                if len(stack_strings) > 16:
                    stack_strings.pop(0)
            elif name == "GLOBAL":
                # arg is "module\nname" or "module name"
                parts = str(arg).replace("\n", " ").split()
                if len(parts) >= 2:
                    _record_global(f"{parts[0]}.{parts[1]}")
                else:
                    _record_global(str(arg))
                stack_strings.clear()
            elif name == "INST":
                parts = str(arg).replace("\n", " ").split()
                if len(parts) >= 2:
                    _record_global(f"{parts[0]}.{parts[1]}")
                else:
                    _record_global(str(arg))
                stack_strings.clear()
            elif name == "STACK_GLOBAL":
                if len(stack_strings) >= 2 and stack_strings[-2] and stack_strings[-1]:
                    _record_global(f"{stack_strings[-2]}.{stack_strings[-1]}")
                else:
                    blocked.append("<unresolved.STACK_GLOBAL>")
                stack_strings.clear()
            elif name in ("REDUCE", "BUILD", "NEWOBJ", "NEWOBJ_EX", "OBJ"):
                # Keep stack tidy after object construction opcodes
                stack_strings.clear()
            elif name in ("MARK", "EMPTY_DICT", "EMPTY_LIST", "EMPTY_TUPLE"):
                pass
    except Exception as exc:
        errors.append(f"Malformed pickle opcode stream: {exc}")

    return op_count, referenced, blocked, errors


def _inspect_safetensors_header(path: Path) -> Tuple[bool, List[str], List[str]]:
    """Safely validate a .safetensors JSON metadata header without loading tensors."""
    warnings: List[str] = []
    errors: List[str] = []
    with path.open("rb") as handle:
        len_bytes = handle.read(8)
        if len(len_bytes) < 8:
            return False, warnings, ["Truncated safetensors file (missing 8-byte header length)."]
        header_len = struct.unpack("<Q", len_bytes)[0]
        if header_len <= 0 or header_len > MAX_PICKLE_STREAM_SCAN_BYTES:
            return False, warnings, [f"Invalid safetensors header size: {header_len} bytes."]
        header_raw = handle.read(header_len)
        if len(header_raw) != header_len:
            return False, warnings, ["Truncated safetensors JSON header."]
    try:
        header = json.loads(header_raw.decode("utf-8"))
    except Exception as exc:
        return False, warnings, [f"Invalid safetensors JSON header: {exc}"]
    if not isinstance(header, dict) or not header:
        return False, warnings, ["Safetensors header must be a non-empty JSON object."]
    tensor_keys = [k for k in header.keys() if k != "__metadata__"]
    if not tensor_keys:
        warnings.append("Safetensors header contains no tensor entries.")
    return True, warnings, errors


def inspect_checkpoint_safety(checkpoint_path: str | Path) -> StaticSafetyReport:
    """
    Perform non-executing static safety & integrity inspection of a checkpoint artifact.

    Does NOT call torch.load() or pickle.load() so arbitrary code inside untrusted
    checkpoints is never executed during inspection.
    """
    path = Path(checkpoint_path)
    if not path.is_file():
        return StaticSafetyReport(
            safe=False,
            format_type="missing",
            sha256="",
            file_size_bytes=0,
            errors=[f"Checkpoint file does not exist: {path}"],
        )

    file_size = path.stat().st_size
    sha256 = compute_file_sha256(path)
    suffix = path.suffix.lower()
    warnings: List[str] = []
    errors: List[str] = []

    if suffix not in SUPPORTED_EXTENSIONS:
        warnings.append(f"Unusual checkpoint extension '{suffix}'; expected one of {sorted(SUPPORTED_EXTENSIONS)}.")

    if file_size == 0:
        return StaticSafetyReport(
            safe=False,
            format_type="empty",
            sha256=sha256,
            file_size_bytes=0,
            warnings=warnings,
            errors=["Checkpoint file is empty (0 bytes)."],
        )

    if suffix == ".safetensors":
        ok, st_warn, st_err = _inspect_safetensors_header(path)
        return StaticSafetyReport(
            safe=ok and not st_err,
            format_type="safetensors",
            sha256=sha256,
            file_size_bytes=file_size,
            warnings=warnings + st_warn,
            errors=errors + st_err,
        )

    # Check PyTorch ZIP container first
    if zipfile.is_zipfile(path):
        try:
            with zipfile.ZipFile(path, "r") as zf:
                entries = zf.namelist()
                pkl_entries = [name for name in entries if name.endswith("data.pkl") or name.endswith(".pkl")]
                if not pkl_entries:
                    return StaticSafetyReport(
                        safe=False,
                        format_type="pytorch_zip_missing_pickle",
                        sha256=sha256,
                        file_size_bytes=file_size,
                        warnings=warnings,
                        errors=["PyTorch ZIP archive does not contain a data.pkl state descriptor."],
                        archive_entries=entries[:50],
                    )

                total_ops = 0
                all_refs: List[str] = []
                all_blocked: List[str] = []
                for pkl_name in pkl_entries:
                    info = zf.getinfo(pkl_name)
                    if info.file_size > MAX_PICKLE_STREAM_SCAN_BYTES:
                        errors.append(
                            f"Pickle stream '{pkl_name}' exceeds static scan bound ({info.file_size} bytes)."
                        )
                        continue
                    with zf.open(pkl_name, "r") as member:
                        pkl_bytes = member.read()
                    ops, refs, blocked, pkl_errs = _scan_pickle_opcodes(io.BytesIO(pkl_bytes))
                    total_ops += ops
                    for g in refs:
                        if g not in all_refs:
                            all_refs.append(g)
                    for b in blocked:
                        if b not in all_blocked:
                            all_blocked.append(b)
                    errors.extend(pkl_errs)

                if all_blocked:
                    errors.append(
                        "Disallowed pickle globals detected (potential arbitrary code execution / AML.T0010): "
                        + ", ".join(all_blocked)
                    )
                if total_ops == 0:
                    errors.append("Pickle metadata stream contained 0 opcodes.")

                return StaticSafetyReport(
                    safe=(len(errors) == 0 and len(all_blocked) == 0 and total_ops > 0),
                    format_type="pytorch_zip",
                    sha256=sha256,
                    file_size_bytes=file_size,
                    pickle_ops_scanned=total_ops,
                    referenced_globals=all_refs,
                    blocked_globals=all_blocked,
                    warnings=warnings,
                    errors=errors,
                    archive_entries=entries[:50],
                )
        except zipfile.BadZipFile as exc:
            return StaticSafetyReport(
                safe=False,
                format_type="corrupt_zip",
                sha256=sha256,
                file_size_bytes=file_size,
                warnings=warnings,
                errors=[f"Corrupt PyTorch ZIP archive: {exc}"],
            )

    # Check raw legacy pickle stream (magic proto 0x80)
    with path.open("rb") as handle:
        head = handle.read(4)
    if head[:1] == b"\x80":
        warnings.append("Legacy raw pickle format detected (non-ZIP); inspecting opcodes statically.")
        if file_size > MAX_PICKLE_STREAM_SCAN_BYTES:
            return StaticSafetyReport(
                safe=False,
                format_type="legacy_pickle_oversized",
                sha256=sha256,
                file_size_bytes=file_size,
                warnings=warnings,
                errors=["Legacy non-ZIP pickle file exceeds safe static metadata scan limit."],
            )
        with path.open("rb") as handle:
            ops, refs, blocked, pkl_errs = _scan_pickle_opcodes(handle)
        errors.extend(pkl_errs)
        if blocked:
            errors.append(
                "Disallowed pickle globals detected in legacy pickle stream: " + ", ".join(blocked)
            )
        return StaticSafetyReport(
            safe=(len(errors) == 0 and len(blocked) == 0 and ops > 0),
            format_type="legacy_pickle",
            sha256=sha256,
            file_size_bytes=file_size,
            pickle_ops_scanned=ops,
            referenced_globals=refs,
            blocked_globals=blocked,
            warnings=warnings,
            errors=errors,
        )

    return StaticSafetyReport(
        safe=False,
        format_type="unrecognized",
        sha256=sha256,
        file_size_bytes=file_size,
        warnings=warnings,
        errors=["Unrecognized or corrupted checkpoint format (neither PyTorch ZIP, safetensors, nor pickle)."],
    )
