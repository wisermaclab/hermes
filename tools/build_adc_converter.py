# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Wireless System Research Group, McMaster University

"""Build the independent ADC converter from the same reader/converter sources."""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

PUBLIC_ROOT = Path(__file__).resolve().parents[1]
SHARED_MODULES = ("adc", "adc_arrays", "errors", "matlab", "paths", "safe_npz")
LICENSE_FILES = (
    "LICENSE",
    "LICENSE-DOCS-DATA",
    "NOTICE",
    "COMMERCIAL-LICENSING.md",
    "THIRD_PARTY_NOTICES.md",
)


def stage_converter(destination: Path) -> None:
    """Stage a self-contained distribution without copying simulator packages."""
    package = destination / "hermes_adc"
    package.mkdir(parents=True)
    for name in SHARED_MODULES:
        shutil.copyfile(
            PUBLIC_ROOT / "tools" / "bundle_prepare" / f"{name}.py", package / f"{name}.py"
        )
    for name in LICENSE_FILES:
        shutil.copyfile(PUBLIC_ROOT / name, destination / name)
    for name in ("pyproject.toml", "README.md"):
        shutil.copyfile(PUBLIC_ROOT / "tools" / "adc_converter" / name, destination / name)
    header = (
        "# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0\n"
        "# Copyright (c) 2026 Wireless System Research Group, McMaster University\n\n"
    )
    (package / "__init__.py").write_text(
        header
        + '"""Standalone HERMES ADC reading and MATLAB conversion."""\n\n'
        + "from .adc import ADCArtifact, load_adc_npz\n"
        + "from .matlab import adc_npz_to_mat\n\n"
        + '__all__ = ["ADCArtifact", "load_adc_npz", "adc_npz_to_mat"]\n'
    )
    (package / "__main__.py").write_text(
        header
        + '"""Run the standalone ADC converter."""\n\n'
        + "from .matlab import main\n\nraise SystemExit(main())\n"
    )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outdir", type=Path, default=PUBLIC_ROOT / "dist")
    parser.add_argument("--no-isolation", action="store_true", help="Use installed build tools")
    args = parser.parse_args(argv)
    output = args.outdir.expanduser().resolve()
    with TemporaryDirectory(prefix="hermes-adc-build-") as directory:
        stage_converter(Path(directory))
        command = [sys.executable, "-m", "build", "--outdir", str(output)]
        if args.no_isolation:
            command.append("--no-isolation")
        subprocess.run(command, cwd=directory, check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
