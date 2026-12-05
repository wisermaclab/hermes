# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Wireless System Research Group, McMaster University

"""Semantic validation errors shared by standalone readers and bundle tools."""


class BundleValidationError(ValueError):
    """A semantic failure with a stable machine-readable location and code."""

    def __init__(self, message, *, file="bundle.json", field="", code="bundle.integrity"):
        super().__init__(message)
        self.file, self.field, self.code = file, field, code
