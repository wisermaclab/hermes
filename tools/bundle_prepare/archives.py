# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Wireless System Research Group, McMaster University

"""Resource-bounded extraction for portable bundle archives."""

from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Protocol
from typing import BinaryIO
import zipfile

from .paths import portable_relative_path, safe_bundle_destination

_MAX_BUNDLE_ZIP_MEMBERS = 4096
_MAX_BUNDLE_ZIP_MEMBER_BYTES = 2 * 1024**3
_MAX_BUNDLE_ZIP_TOTAL_BYTES = 4 * 1024**3
_MAX_BUNDLE_ZIP_COMPRESSION_RATIO = 200.0

_ZIP_COMPRESSION_METHODS = {
    zipfile.ZIP_STORED,
    zipfile.ZIP_DEFLATED,
    zipfile.ZIP_BZIP2,
    zipfile.ZIP_LZMA,
}
if hasattr(zipfile, "ZIP_ZSTANDARD"):
    _ZIP_COMPRESSION_METHODS.update((20, zipfile.ZIP_ZSTANDARD))


class ZipResourceLimits(Protocol):
    max_zip_members: int
    max_zip_member_bytes: int
    max_zip_total_bytes: int
    max_zip_compression_ratio: float


@dataclass(frozen=True)
class ZipExtractionLimits:
    max_zip_members: int = _MAX_BUNDLE_ZIP_MEMBERS
    max_zip_member_bytes: int = _MAX_BUNDLE_ZIP_MEMBER_BYTES
    max_zip_total_bytes: int = _MAX_BUNDLE_ZIP_TOTAL_BYTES
    max_zip_compression_ratio: float = _MAX_BUNDLE_ZIP_COMPRESSION_RATIO


def validated_zip_members(archive: zipfile.ZipFile, limits: ZipResourceLimits):
    """Validate a ZIP directory before reading member contents."""

    members = archive.infolist()
    if not members:
        raise ValueError("bundle ZIP is empty")
    if len(members) > limits.max_zip_members:
        raise ValueError(
            f"bundle ZIP contains too many members: {len(members):,} > {limits.max_zip_members:,}"
        )
    declared_total = sum(int(member.file_size) for member in members if not member.is_dir())
    if declared_total > limits.max_zip_total_bytes:
        raise ValueError(
            "bundle ZIP uncompressed size exceeds the limit: "
            f"{declared_total:,} > {limits.max_zip_total_bytes:,} bytes"
        )
    seen: set[str] = set()
    for member in members:
        name = member.filename
        relative = portable_relative_path(
            name, label="unsafe bundle ZIP member", directory=member.is_dir()
        )
        # Case-insensitive filesystems would otherwise allow overwrites.
        portable_name = relative.as_posix().casefold()
        if portable_name in seen:
            raise ValueError(f"duplicate bundle ZIP member: {name!r}")
        seen.add(portable_name)
        file_type = (member.external_attr >> 16) & 0o170000
        if file_type == 0o120000:
            raise ValueError(f"bundle ZIP members must not be symlinks: {name}")
        if member.flag_bits & 0x1:
            raise ValueError(f"encrypted bundle ZIP members are not supported: {name}")
        if member.compress_type not in _ZIP_COMPRESSION_METHODS:
            raise ValueError(f"unsupported ZIP compression method {member.compress_type}: {name}")
        if member.file_size > limits.max_zip_member_bytes:
            raise ValueError(f"bundle ZIP member exceeds the size limit: {name!r}")
        if (
            member.file_size > 0
            and member.file_size / max(member.compress_size, 1) > limits.max_zip_compression_ratio
        ):
            raise ValueError(f"bundle ZIP member has an unsafe compression ratio: {name!r}")
        yield member, relative


def extract_bundle_zip(
    source: str | Path | BinaryIO,
    destination: Path,
    *,
    limits: ZipResourceLimits | None = None,
    cancel_check=None,
) -> tuple[PurePosixPath, ...]:
    """Extract a portable bundle ZIP and return exact archive file paths."""

    limits = ZipExtractionLimits() if limits is None else limits
    destination = Path(destination)
    if destination.is_symlink():
        raise ValueError("bundle ZIP destination must not be a symlink")
    files = []
    with zipfile.ZipFile(source) as archive:
        extracted_total = 0
        for member, relative in validated_zip_members(archive, limits):
            if cancel_check is not None and cancel_check():
                raise InterruptedError("ZIP extraction cancelled")
            destination.mkdir(parents=True, exist_ok=True)
            target = safe_bundle_destination(
                destination, relative.as_posix(), label="bundle ZIP member"
            )
            if member.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            member_bytes = 0
            with archive.open(member) as source_handle, target.open("wb") as output:
                while chunk := source_handle.read(1024 * 1024):
                    if cancel_check is not None and cancel_check():
                        raise InterruptedError("ZIP extraction cancelled")
                    member_bytes += len(chunk)
                    extracted_total += len(chunk)
                    if member_bytes > limits.max_zip_member_bytes:
                        raise ValueError(
                            "bundle ZIP member exceeded the size limit while "
                            f"extracting: {member.filename!r}"
                        )
                    if extracted_total > limits.max_zip_total_bytes:
                        raise ValueError(
                            "bundle ZIP exceeded the total size limit while extracting"
                        )
                    output.write(chunk)
            files.append(relative)
    return tuple(files)
