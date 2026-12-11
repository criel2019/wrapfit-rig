# Copyright 2026 criel2019
# SPDX-License-Identifier: MPL-2.0
"""Readonly mesh NPZ to editable body landmark JSON worker."""

import argparse
import json
from pathlib import Path
import sys
import subprocess
import numpy as np

try:
    from .global_landmarks import propose_body_landmarks
    from .automatic_hands import add_hand_landmarks
except ImportError:
    from global_landmarks import propose_body_landmarks
    from automatic_hands import add_hand_landmarks


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--diagnostics", type=Path, required=True)
    parser.add_argument("--fingers", action="store_true")
    parser.add_argument("--body-proposal", type=Path)
    parser.add_argument("--body-diagnostics", type=Path)
    args = parser.parse_args(argv)
    try:
        if len({p.resolve() for p in (args.input, args.output, args.diagnostics)}) != 3:
            raise ValueError("Input, output and diagnostics must be distinct.")
        if not args.output.parent.is_dir() or not args.diagnostics.parent.is_dir():
            raise ValueError("Output directories must already exist.")
        if args.output.exists() or args.diagnostics.exists():
            raise ValueError("Output and diagnostics must not already exist.")
        with np.load(args.input, allow_pickle=False) as data:
            if (args.body_proposal is None) != (args.body_diagnostics is None):
                raise ValueError(
                    "Prepared body proposal and diagnostics must be supplied together."
                )
            if args.body_proposal is not None:
                if not args.fingers:
                    raise ValueError(
                        "Prepared body reuse is only for the same request hand stage."
                    )
                diagnostics = json.loads(
                    args.body_diagnostics.read_text(encoding="utf-8")
                )
                if diagnostics.get("status") != "complete":
                    raise ValueError("Cannot reuse an incomplete body proposal.")
                result = {
                    "points": json.loads(
                        args.body_proposal.read_text(encoding="utf-8")
                    ),
                    "diagnostics": diagnostics,
                }
            else:
                result = propose_body_landmarks(
                    data["body_vertices"],
                    data["body_triangles"],
                    neck_point=data["neck_point"]
                    if "neck_point" in data.files
                    else None,
                    forward=data["forward"] if "forward" in data.files else (0, -1, 0),
                    analysis_vertices=data["analysis_body_vertices"]
                    if "analysis_body_vertices" in data.files
                    else None,
                    analysis_triangles=data["analysis_body_triangles"]
                    if "analysis_body_triangles" in data.files
                    else None,
                )
            if args.fingers:
                side_surfaces = None
                if "Left_hand_vertices" in data.files:
                    side_surfaces = {
                        side: (
                            data[side + "_hand_vertices"],
                            data[side + "_hand_triangles"],
                        )
                        for side in ("Left", "Right")
                    }
                result["points"], hands = add_hand_landmarks(
                    data["body_vertices"],
                    data["body_triangles"],
                    result["points"],
                    side_surfaces=side_surfaces,
                    analysis_surface=(
                        data["analysis_body_vertices"],
                        data["analysis_body_triangles"],
                    )
                    if "analysis_body_vertices" in data.files
                    else None,
                    original_roi_sides=tuple(
                        side
                        for side in ("Left", "Right")
                        if side + "_hand_original_roi" in data.files
                        and bool(data[side + "_hand_original_roi"])
                    ),
                )
                result["diagnostics"]["automatic_hands"] = hands
                try:
                    from .anatomical_sections import refine_observed_bends
                    from .joint_surface import JointSurface
                except ImportError:
                    from anatomical_sections import refine_observed_bends
                    from joint_surface import JointSurface
                measured = (
                    result["diagnostics"]
                    .get("local_anatomical_refinement", {})
                    .get("source_joint_features", {})
                    .get("joints", {})
                )
                result["points"], bends = refine_observed_bends(
                    data["analysis_body_vertices"]
                    if "analysis_body_vertices" in data.files
                    else data["body_vertices"],
                    data["analysis_body_triangles"]
                    if "analysis_body_triangles" in data.files
                    else data["body_triangles"],
                    result["points"],
                    surface=JointSurface(data["body_vertices"], data["body_triangles"]),
                    protected=measured,
                )
                result["diagnostics"]["final_observed_bends"] = bends
                # Hand fitting can refine wrists and palms too. Reapply the
                # measured source constraint to the final automatic draft.
                symmetry = result["diagnostics"].get("surface_symmetry")
                if symmetry is not None and (
                    symmetry["supported"]
                    or any(
                        region["supported"]
                        for region in symmetry.get("regions", {}).values()
                    )
                ):
                    try:
                        from .landmark_symmetry import constrain_automatic_landmarks
                        from .joint_surface import JointSurface
                    except ImportError:
                        from landmark_symmetry import constrain_automatic_landmarks
                        from joint_surface import JointSurface
                    result["points"], projection = constrain_automatic_landmarks(
                        result["points"],
                        symmetry,
                        surface=JointSurface(
                            data["body_vertices"], data["body_triangles"]
                        ),
                        support_surface=JointSurface(
                            data["analysis_body_vertices"],
                            data["analysis_body_triangles"],
                        )
                        if "analysis_body_vertices" in data.files
                        else None,
                        protected=("neck",)
                        if result["diagnostics"].get("artist_neck_preserved")
                        else (),
                    )
                    result["diagnostics"]["final_symmetry"] = projection
        args.output.write_text(json.dumps(result["points"], indent=2), encoding="utf-8")
        args.diagnostics.write_text(
            json.dumps({"status": "complete", **result["diagnostics"]}, indent=2),
            encoding="utf-8",
        )
        return 0
    except (
        ValueError,
        KeyError,
        OSError,
        IndexError,
        FloatingPointError,
        subprocess.SubprocessError,
    ) as error:
        report = {"status": "failed", "error": str(error)}
        if (
            not args.diagnostics.exists()
            and args.diagnostics.resolve() != args.input.resolve()
            and args.diagnostics.resolve() != args.output.resolve()
            and args.diagnostics.parent.is_dir()
        ):
            args.diagnostics.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
