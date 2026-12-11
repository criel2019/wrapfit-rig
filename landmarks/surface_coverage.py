# Copyright 2026 criel2019
# SPDX-License-Identifier: MPL-2.0
"""Reject a disconnected fragment posing as the complete body analysis surface."""

try:
    from parameters import DEFAULTS
except ImportError:
    from parameters import DEFAULTS
import numpy as np


def body_span_coverage(source, analysis):
    source_span = np.ptp(np.asarray(source, dtype=float), axis=0)
    analysis_span = np.ptp(np.asarray(analysis, dtype=float), axis=0)
    ratios = analysis_span / np.maximum(source_span, np.finfo(float).eps)
    # Height and lateral reach must survive component selection. The two
    # longest world axes also handle a supplied horizontal forward rotation.
    axes = np.argsort(source_span)[-2:]
    return ratios, axes


def require_body_coverage(source, analysis):
    ratios, axes = body_span_coverage(source, analysis)
    if np.any(ratios[axes] < DEFAULTS.body_span_coverage):
        raise ValueError(
            "The selected connected surface does not span the whole body "
            f"(axis coverage {ratios.tolist()}). Use the Blender analysis-volume "
            "preparation for disconnected body parts; no fragment skeleton was accepted."
        )
    return ratios.tolist()
