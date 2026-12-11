# Copyright 2026 criel2019
# SPDX-License-Identifier: MPL-2.0
"""Unit-aware numerical and production policies, independent of Blender.

These are explicit application tolerances/budgets, not coefficients attributed
to a paper. Geometric coordinates use the input's world unit; angles use degrees.
See the project README and NOTICE.md for the scope of this placement subset.
Set MOTIONROOM_RIG_CONFIG to a JSON object to override named fields for a job.
All subprocesses inherit the same immutable policy; unknown keys fail closed.
"""

from dataclasses import asdict, dataclass, fields, replace
import json
import math
import os
from pathlib import Path


@dataclass(frozen=True)
class RigParameters:
    topology_relative_tolerance: float = 1e-8
    guide_weld_relative_tolerance: float = 1e-7
    minimum_segment_length: float = 1e-6
    absolute_geometry_tolerance: float = 1e-8
    absolute_length_floor: float = 1e-12
    edge_relative_floor: float = 1e-9
    surface_relative_tolerance: float = 1e-7
    surface_absolute_tolerance: float = 1e-9
    surface_determinant_relative_tolerance: float = 1e-14
    surface_barycentric_tolerance: float = 1e-8
    ray_parameter_tolerance: float = 1e-7
    ray_determinant_relative_tolerance: float = 1e-12
    barycentric_tolerance: float = 1e-10
    linear_residual_tolerance: float = 1e-7
    negative_weight_roundoff: float = 1e-10
    normalized_weight_tolerance: float = 1e-6
    matrix_tolerance: float = 1e-8
    optimizer_tolerance: float = 1e-12
    holdout_position_tolerance: float = 1e-8
    fit_improvement_squared_tolerance: float = 1e-16
    baseline_relative_tolerance: float = 1e-5
    baseline_absolute_tolerance: float = 1e-7
    pose_matrix_tolerance: float = 1e-6
    export_weight_tolerance: float = 1e-5
    source_scale_relative_tolerance: float = 1e-5
    pose_scale_tolerance: float = 1e-4
    source_translation_tolerance: float = 1e-4
    sample_time_relative_tolerance: float = 1e-7
    unit_direction_minimum: float = 0.99
    seam_normal_cosine_tolerance: float = 1e-6
    ui_minimum_distance: float = 1e-5
    triangle_area_margin: float = 1e-4
    triangle_collapse_ratio: float = 1e-6
    triangle_area_relative_floor: float = 1e-12
    triangle_area_absolute_floor: float = 1e-20
    body_span_coverage: float = 0.75
    analysis_grid_cells: int = 192
    analysis_body_coverage_edge_samples: float = 2.0
    # Distance confidence for covered garments, measured in body mesh edge spacings.
    garment_transfer_edge_samples: float = 2.0
    hand_analysis_grid_cells: int = 384
    hand_forearm_reach_ratio: float = 1.1
    hand_branch_forearm_reach_ratio: float = 0.95
    hand_roi_radial_margin: float = 1.15
    hand_roi_proximal_ratio: float = 0.35
    sphere_fit_relative_tolerance: float = 0.01
    sphere_axis_coverage: float = 0.9
    attachment_screening_relative_length: float = 0.015
    finger_domain_margin_ratio: float = 0.35
    finger_domain_proximal_ratio: float = 0.6
    garment_max_distance: float = 0.03
    garment_max_angle_degrees: float = 30.0
    corrective_strength: float = 0.5
    corrective_iterations: int = 5
    fit_max_iterations: int = 60
    holdout_stride: int = 4
    reference_sample_fps: int = 30
    fbx_sample_fps: int = 60
    max_influences: int = 8
    landmark_marker_size: float = 0.012
    direction_marker_size: float = 0.004
    view_distance_ratio: float = 1.4
    neck_section_count: int = 33
    section_ray_count: int = 12
    neck_smoothing_taps: int = 5
    symmetry_quantile: float = 0.99
    symmetry_relative_tolerance: float = 1e-5
    symmetry_edge_fraction: float = 0.5
    symmetry_max_edge_samples: float = 1.0
    symmetry_region_samples: int = 512
    symmetry_region_min_samples: int = 32
    symmetry_coherent_edge_fraction: float = 0.05
    symmetry_center_surface_radius: float = 3.0
    symmetry_center_chain_fraction: float = 0.75
    symmetry_plane_sections: int = 9
    symmetry_plane_rays: int = 5
    symmetry_plane_inner_fraction: float = 0.2
    symmetry_plane_spread_width_fraction: float = 0.025
    anatomical_section_samples: int = 33
    anatomical_neck_samples: int = 65
    anatomical_trunk_samples: int = 49
    anatomical_axis_samples: int = 25
    anatomical_contour_samples: int = 256
    anatomical_distance_batch: int = 32
    knee_profile_oversampling: int = 4
    knee_hollow_rise_fraction: float = 0.1
    # Posterior/anterior move of the ankle estimate, as a fraction of the leg
    # radius, under which a straight-leg knee must stay within one section step.
    knee_endpoint_perturbation: float = 0.25
    neck_radius_expansion_fraction: float = 0.25
    trunk_relocation_volume_gain: float = 2.0
    hip_socket_above_crotch_radius: float = 0.8
    hip_socket_inset_radius: float = 0.1
    crotch_sweep_samples: int = 161
    crotch_section_height_fraction: float = 0.02
    crotch_section_radius_ratio: float = 1.5

    def validate(self):
        for field in fields(self):
            value = getattr(self, field.name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value <= 0
            ):
                raise ValueError("Parameter must be finite and positive: " + field.name)
            if field.type is int and not isinstance(value, int):
                raise ValueError("Parameter requires an integer: " + field.name)
        if (
            not 0 < self.triangle_area_margin < 1
            or not 0 < self.body_span_coverage <= 1
        ):
            raise ValueError("Area margin and coverage must be fractions")
        if (
            not 0 < self.symmetry_quantile <= 1
            or not 0 < self.sphere_axis_coverage <= 1
        ):
            raise ValueError("Quantile and sphere coverage must be fractions")
        if (
            self.symmetry_region_min_samples < 8
            or self.symmetry_region_samples < self.symmetry_region_min_samples
        ):
            raise ValueError("Regional symmetry samples must cover both sides")
        if self.symmetry_coherent_edge_fraction > self.symmetry_edge_fraction:
            raise ValueError(
                "Coherent symmetry displacement must be below the surface-distance budget"
            )
        if (
            self.symmetry_plane_sections < 3
            or self.symmetry_plane_rays < 3
            or self.symmetry_plane_sections * self.symmetry_plane_rays
            < self.symmetry_region_min_samples
            or not 0 < self.symmetry_plane_inner_fraction < 0.5
            or not 0 < self.symmetry_plane_spread_width_fraction < 0.5
        ):
            raise ValueError("Invalid body symmetry plane section policy")
        if self.garment_max_angle_degrees > 180 or self.corrective_strength > 1:
            raise ValueError("Angle/strength is outside its domain")
        if not 1 <= self.max_influences <= 8 or self.holdout_stride < 2:
            raise ValueError("Invalid influence budget or holdout stride")
        if (
            self.neck_section_count < 3
            or self.section_ray_count < 4
            or self.neck_smoothing_taps % 2 != 1
        ):
            raise ValueError("Invalid section sampling policy")
        if (
            self.neck_smoothing_taps > self.neck_section_count
            or self.section_ray_count % 2
        ):
            raise ValueError(
                "Section smoothing must fit samples and rays require opposed pairs"
            )
        if (
            min(
                self.anatomical_section_samples,
                self.anatomical_neck_samples,
                self.anatomical_trunk_samples,
                self.anatomical_axis_samples,
            )
            < 9
            or self.anatomical_contour_samples < 4
        ):
            raise ValueError(
                "Anatomical profiles need at least nine sections and four contour samples"
            )
        if self.knee_hollow_rise_fraction >= 1 or self.knee_endpoint_perturbation >= 1:
            raise ValueError(
                "Knee hollow rise and endpoint perturbation must be fractions"
            )
        if (
            self.neck_radius_expansion_fraction > 1
            or self.trunk_relocation_volume_gain <= 1
        ):
            raise ValueError("Invalid anatomical transition or relocation policy")
        if (
            self.hip_socket_above_crotch_radius > 3
            or self.hip_socket_inset_radius >= 1
            or self.crotch_sweep_samples < 9
            or self.crotch_section_height_fraction >= 0.1
            or self.crotch_section_radius_ratio <= 1
        ):
            raise ValueError("Invalid pelvic placement policy")
        if not 0 < self.unit_direction_minimum <= 1:
            raise ValueError("Unit direction minimum must be a fraction")
        return self

    def to_dict(self):
        return asdict(self)


def load_parameters(path=None):
    path = path or os.environ.get("MOTIONROOM_RIG_CONFIG")
    values = {} if not path else json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(values, dict):
        raise ValueError("Configuration must be a JSON object")
    known = {f.name for f in fields(RigParameters)}
    if set(values) - known:
        raise ValueError(
            "Unknown rig parameters: " + ", ".join(sorted(set(values) - known))
        )
    return replace(RigParameters(), **values).validate()


DEFAULTS = load_parameters()
