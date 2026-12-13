# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Wireless System Research Group, McMaster University

"""Dataset-neutral bundle contract and preparation integrity checks."""

from importlib import import_module

_EXPORTS = {
    "Bundle": "contract",
    "BundleSensorConfig": "contract",
    "FrameRecord": "contract",
    "BundleWriter": "writer",
    "ADCArtifact": "adc",
    "load_adc_npz": "adc",
}


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(name)
    value = getattr(import_module(f"{__name__}.{_EXPORTS[name]}"), name)
    globals()[name] = value
    return value


def check_bundle_integrity(*args, **kwargs):
    """Lazily import the checker so ``python -m ...integrity`` stays warning-free."""

    from .integrity import check_bundle_integrity as check

    return check(*args, **kwargs)


__all__ = [
    "Bundle",
    "BundleSensorConfig",
    "FrameRecord",
    "BundleWriter",
    "ADCArtifact",
    "load_adc_npz",
    "check_bundle_integrity",
]
