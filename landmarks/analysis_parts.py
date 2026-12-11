# Copyright 2026 criel2019
# SPDX-License-Identifier: MPL-2.0
"""Choose anatomical analysis surfaces without changing the displayed asset.

Independent metadata/coverage policy, not a published semantic segmentation
method. Explicit roles override label hints. Names do not segment unlabelled,
fused decorations; that limitation is retained in the decision receipt.
"""

from __future__ import annotations
import re
import hashlib
import json
import numpy as np
from parameters import DEFAULTS

_ATTACHMENT_LABELS = (
    "hair",
    "wig",
    "ponytail",
    "pigtail",
    "eyelash",
    "eyebrow",
    "eye",
    "tooth",
    "teeth",
    "tongue",
    "beard",
    "moustache",
    "mustache",
    "hat",
    "helmet",
    "visor",
    "accessor",
    "jewel",
    "earring",
    "ribbon",
    "weapon",
    "sword",
    "gun",
    "backpack",
    "bag",
    "cape",
    "머리카락",
    "가발",
    "모자",
    "장식",
    "髪",
    "帽子",
    "飾り",
)
_BODY_LABELS = ("body", "skin", "character", "face", "몸", "피부", "顔", "肌")
_HEAD_ATTACHMENT_LABELS = (
    "hair",
    "wig",
    "ponytail",
    "pigtail",
    "eyelash",
    "eyebrow",
    "eye",
    "tooth",
    "teeth",
    "tongue",
    "beard",
    "moustache",
    "mustache",
    "hat",
    "helmet",
    "visor",
    "earring",
    "머리카락",
    "가발",
    "모자",
    "髪",
    "帽子",
)
_VALID_ROLES = {"auto", "anatomy", "support", "attachment"}
MESH_ROLES = {"body", "body_substitute", "garment", "hair_accessory", "rigid_prop"}
_GARMENT_LABELS = (
    "garment",
    "cloth",
    "wear",
    "dress",
    "shirt",
    "skirt",
    "shoe",
    "boot",
    "glove",
    "sock",
    "tight",
    "pant",
    "trouser",
    "uniform",
    "coat",
    "bra",
    "underwear",
    "服",
    "靴",
    "衣",
    "옷",
    "신발",
)


def mesh_part_inventory(parts):
    """Return stable part identities and editable hints, never body certification."""
    from mesh_recommendation import recommend_placement_parts

    # Existing complete declarations are authoritative.  Avoid recomputing the
    # geometric recommendation after every preview/strip/save round trip.
    geometry = (
        {}
        if all(p.get("binding_role") in MESH_ROLES for p in parts)
        else recommend_placement_parts(parts)
    )
    rows = []
    for part in parts:
        explicit = bool(part.get("explicit_mesh_role"))
        legacy, reason = label_role(
            part.get("name", ""), part.get("material", ""), part.get("role", "auto")
        )
        suggestion = {
            "anatomy": "body",
            "support": "garment",
            "attachment": "hair_accessory",
        }[legacy]
        observation = geometry.get(part["part_id"])
        if observation:
            if observation["selected"]:
                suggestion = "body" if legacy == "anatomy" else "body_substitute"
            elif suggestion == "body":
                suggestion = "garment"
            reason = observation["reason"]
        current = (
            part.get("binding_role")
            if part.get("binding_role") in MESH_ROLES
            else suggestion
        )
        reviewed = bool(part.get("binding_reviewed", False))
        garment_hint = any(
            _label_matches(part.get(key, ""), _GARMENT_LABELS)
            for key in ("name", "material")
        )
        head_hint = any(
            _label_matches(part.get(key, ""), _HEAD_ATTACHMENT_LABELS)
            for key in ("name", "material")
        )
        uncertain = (
            current == "rigid_prop"
            or current == "garment"
            and not garment_hint
            or current == "hair_accessory"
            and not head_hint
        )
        rows.append(
            {
                "part_id": part["part_id"],
                "name": str(part.get("name", "")),
                "material": str(part.get("material", "")),
                "role": current,
                "suggested_role": suggestion,
                "confirmed": explicit,
                "suggestion_reason": reason,
                "suggestion_confidence": observation["confidence"]
                if observation
                else "declared",
                "suggestion_evidence": observation["evidence"] if observation else {},
                "binding_reviewed": reviewed,
                "binding_review_required": uncertain and not reviewed,
                "binding_reason": "nonbody_binding_is_not_observed_from_geometry"
                if uncertain
                else "placement_or_existing_surface_hint",
                "attachment_bone_suggestion": "",
                "attachment_bone": part.get("attachment_bone", ""),
                "vertices": len(part["vertices"]),
                "triangles": len(part["triangles"]),
            }
        )
    return rows


def apply_mesh_roles(parts, overrides=None):
    """Validate a complete artist declaration; persist it only in output copies.

    Surface roles declare what the user wants to analyse, not whether the union
    is an anatomically complete humanoid. A stored complete declaration can be
    reused across preview/strip/bind because part IDs survive graph rewriting.
    """
    ids = [part["part_id"] for part in parts]
    if any(not isinstance(key, str) or not key for key in ids):
        raise ValueError("Mesh part IDs must be nonempty strings")
    if len(set(ids)) != len(ids):
        raise ValueError("Mesh part IDs must be unique")
    stored = [part.get("binding_role") in MESH_ROLES for part in parts]
    authority = "request" if overrides is not None else "output_metadata"
    if overrides is None:
        if any(stored) and not all(stored):
            raise ValueError(
                "Stored mesh roles are incomplete; classify every mesh part"
            )
        if not all(stored):
            return {
                "explicit": False,
                "signature": None,
                "authority": "legacy_hints",
                "parts": mesh_part_inventory(parts),
            }
        overrides = [
            {
                "part_id": p["part_id"],
                "role": p["binding_role"],
                "attachment_bone": p.get("attachment_bone", ""),
                "binding_reviewed": p.get("binding_reviewed", False),
            }
            for p in parts
        ]
    if not isinstance(overrides, list) or not overrides:
        raise ValueError("mesh_roles must classify every mesh part")
    indexed = {}
    for row in overrides:
        if not isinstance(row, dict) or not isinstance(row.get("part_id"), str):
            raise ValueError("Invalid mesh role declaration")
        if set(row) - {"part_id", "role", "attachment_bone", "binding_reviewed"}:
            raise ValueError("Unknown mesh role declaration field")
        key = row["part_id"]
        if key in indexed:
            raise ValueError("Duplicate mesh role part ID: " + key)
        if key not in ids:
            raise ValueError("Unknown mesh role part ID: " + key)
        role = row.get("role")
        if role not in MESH_ROLES:
            raise ValueError("Unknown mesh role: " + str(role))
        bone = row.get("attachment_bone", "")
        if not isinstance(bone, str) or len(bone) > 128:
            raise ValueError("Invalid attachment bone for " + key)
        if bone and role not in ("hair_accessory", "rigid_prop"):
            raise ValueError("Attachment bone requires an accessory or prop role")
        if role == "rigid_prop" and not bone:
            raise ValueError("A rigid prop needs an explicit attachment bone: " + key)
        reviewed = row.get("binding_reviewed", True)
        if not isinstance(reviewed, bool):
            raise ValueError("binding_reviewed must be a boolean: " + key)
        indexed[key] = {
            "part_id": key,
            "role": role,
            "attachment_bone": bone,
            "binding_reviewed": reviewed,
        }
    missing = set(ids) - set(indexed)
    if missing:
        raise ValueError("Missing mesh role part IDs: " + ", ".join(sorted(missing)))
    if not any(row["role"] in ("body", "body_substitute") for row in indexed.values()):
        raise ValueError(
            "Select body surfaces or necessary body-substitute surfaces for placement"
        )
    for part in parts:
        row = indexed[part["part_id"]]
        part.update(
            binding_role=row["role"],
            attachment_bone=row["attachment_bone"],
            binding_reviewed=row["binding_reviewed"],
            explicit_mesh_role=True,
            role="anatomy"
            if row["role"] in ("body", "body_substitute")
            else "support"
            if row["role"] == "garment"
            else "attachment",
        )
    # Confirmation changes the bind declaration, not the placement surface.
    # Keep the existing geometry signature stable when only review is toggled.
    canonical = [
        {name: indexed[key][name] for name in ("part_id", "role", "attachment_bone")}
        for key in sorted(indexed)
    ]
    signature = hashlib.sha256(
        json.dumps(
            canonical, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        ).encode("utf-8")
    ).hexdigest()
    return {
        "explicit": True,
        "signature": signature,
        "authority": authority,
        "parts": mesh_part_inventory(parts),
        "whole_humanoid_certified": False,
        "final_geometry_policy": "preserve_all_original_parts",
    }


def binding_equivalence_proofs(
    parts, bones, analysis, *, complete_components=False, retained_parts=()
):
    """Retain review requirements when no explicit binding was supplied.

    Native heat has no inferred whole-part fixed rows. Geometry alone therefore
    cannot certify a rigid attachment before the body field is solved. Keep the
    existing caller contract without preparing donors or manufacturing weights.
    """
    rows = mesh_part_inventory(parts)
    receipt = {
        "method": "explicit_attachment_or_retained_binding",
        "body_weight_solves": 0,
        "fallback_weight_solves": 0,
        "parts": [],
        "scope": "No inferred attachment equivalence under native heat.",
    }
    donors = {i for i, row in enumerate(analysis["parts"]) if row["role"] == "anatomy"}
    retained = set(retained_parts)
    for index, (part, row) in enumerate(zip(parts, rows)):
        if not row["binding_review_required"]:
            continue
        proof = {
            "index": index,
            "part_id": part["part_id"],
            "proven": False,
            "binding_reviewed": row["binding_reviewed"],
        }
        receipt["parts"].append(proof)
        if index in donors or index in retained or part.get("attachment_bone"):
            proof["reason"] = "explicit_or_retained_binding_has_priority"
            continue
        proof["reason"] = "attachment_requires_explicit_review"
    return rows, {}, receipt


def _label_matches(label, terms):
    label = re.sub(r"([a-z])([A-Z])", r"\1 \2", str(label)).casefold()
    tokens = re.findall(r"[^\W_]+", label, flags=re.UNICODE)
    return any(
        token.startswith(term)
        or (
            term in {"helmet", "visor", "ponytail", "eyelash", "eyebrow"}
            and token.endswith(term)
        )
        for token in tokens
        for term in terms
    )


def label_role(name, material="", role="auto"):
    """Explicit role > attachment name/material > anatomical name/material."""
    if role not in _VALID_ROLES:
        raise ValueError("Unknown rig analysis role: " + str(role))
    if role != "auto":
        return role, "explicit_role"
    if _label_matches(name, _ATTACHMENT_LABELS):
        return "attachment", "object_label"
    if _label_matches(material, _ATTACHMENT_LABELS):
        return "attachment", "material_label"
    if _label_matches(name, _BODY_LABELS) or _label_matches(material, _BODY_LABELS):
        return "anatomy", "body_label"
    return "support", "unclassified_surface"


def attachment_bone(name, material="", role="auto"):
    """A labelled head accessory follows Head; explicit skin/support wins.

    Other accessories retain the existing connected-component transfer path.
    This is a rigid attachment, not hair simulation or an extra body bone.
    """
    if label_role(name, material, role)[0] != "attachment":
        return None
    return (
        "Head"
        if (
            _label_matches(name, _HEAD_ATTACHMENT_LABELS)
            or _label_matches(material, _HEAD_ATTACHMENT_LABELS)
        )
        else None
    )


def _connected_body_extent(parts, margin):
    """A bounding box alone must not certify disconnected visible skin."""
    v = np.concatenate([p["vertices"] for p in parts])
    offsets = np.cumsum([0] + [len(p["vertices"]) for p in parts])
    f = np.concatenate([p["triangles"] + offsets[i] for i, p in enumerate(parts)])
    scale = float(np.ptp(v, axis=0).max())
    if scale <= DEFAULTS.absolute_geometry_tolerance:
        return False
    _, first, inverse = np.unique(
        np.rint(v / (scale * DEFAULTS.topology_relative_tolerance)).astype(np.int64),
        axis=0,
        return_index=True,
        return_inverse=True,
    )
    q = v[first]
    f = inverse[f]
    parent = np.arange(len(q))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a, b, c in f:
        ra, rb, rc = root(a), root(b), root(c)
        parent[rb] = ra
        parent[rc] = ra
    labels = np.array([root(i) for i in range(len(q))])
    lo = np.full((len(q), 3), np.inf)
    hi = np.full((len(q), 3), -np.inf)
    np.minimum.at(lo, labels, q)
    np.maximum.at(hi, labels, q)
    return bool(
        np.any(
            np.all(lo <= q.min(0) + margin, axis=1)
            & np.all(hi >= q.max(0) - margin, axis=1)
        )
    )


def select_analysis_parts(parts, *, for_hands=False):
    """Compact anatomical triangles and return auditable per-part decisions.

    Parts have vertices, triangles, name, optional material and role. Labelled
    body surfaces replace clothing only when their XYZ extents cover remaining
    parts within two measured body edge spacings. Explicit support stays.
    """
    explicit = any(p.get("explicit_mesh_role") for p in parts)
    if explicit and not all(p.get("explicit_mesh_role") for p in parts):
        raise ValueError("Explicit mesh roles must cover every part")
    prepared = []
    for part in parts:
        v = np.asarray(part["vertices"], dtype=float)
        f = np.asarray(part["triangles"], dtype=np.int64)
        if not len(f):
            continue
        if (
            v.ndim != 2
            or v.shape[1] != 3
            or f.ndim != 2
            or f.shape[1] != 3
            or not np.isfinite(v).all()
        ):
            raise ValueError(
                "Analysis parts need finite XYZ vertices and triangle faces"
            )
        if f.min() < 0 or f.max() >= len(v):
            raise ValueError("Analysis part face index is out of range")
        used, inverse = np.unique(f, return_inverse=True)
        v = v[used]
        f = inverse.reshape(-1, 3)
        role, reason = label_role(
            part.get("name", ""), part.get("material", ""), part.get("role", "auto")
        )
        prepared.append(
            dict(
                vertices=v,
                triangles=f,
                role=role,
                reason=reason,
                name=str(part.get("name", "")),
                material=str(part.get("material", "")),
                part_id=part.get("part_id", ""),
                binding_role=part.get("binding_role", ""),
                attachment_bone=part.get("attachment_bone", ""),
            )
        )
    candidates = [p for p in prepared if p["role"] != "attachment"]
    if not candidates:
        raise ValueError(
            "No anatomical analysis surface remains; assign an anatomy or support role"
        )
    anatomy = [p for p in candidates if p["role"] == "anatomy"]
    complete = False
    spacing = 0.0
    if anatomy:
        body = np.concatenate([p["vertices"] for p in anatomy])
        lengths = np.concatenate(
            [
                np.linalg.norm(
                    p["vertices"][p["triangles"][:, 1]]
                    - p["vertices"][p["triangles"][:, 0]],
                    axis=1,
                )
                for p in anatomy
            ]
        )
        nonzero = lengths[lengths > 0]
        spacing = float(np.median(nonzero)) if len(nonzero) else 0.0
        bounds = np.stack([body.min(0), body.max(0)])
        margin = DEFAULTS.analysis_body_coverage_edge_samples * spacing
        complete = not explicit and all(
            np.all(p["vertices"].min(0) >= bounds[0] - margin)
            and np.all(p["vertices"].max(0) <= bounds[1] + margin)
            for p in candidates
        )
        # A coarse skin patch's large edges cannot excuse a missing torso.
        connected_margin = (
            float(np.ptp(body, axis=0).max()) * DEFAULTS.topology_relative_tolerance
        )
        complete = complete and _connected_body_extent(anatomy, connected_margin)
    rows = []
    vertices = []
    triangles = []
    offset = 0
    for p in prepared:
        selected = (
            p["binding_role"] in ("body", "body_substitute")
            if explicit
            else p["role"] != "attachment"
            and (
                not (complete or (for_hands and anatomy))
                or p["role"] == "anatomy"
                or p["reason"] == "explicit_role"
            )
        )
        reason = (
            "explicit_placement_surface"
            if explicit and selected
            else "excluded_from_placement_by_explicit_role"
            if explicit
            else p["reason"]
            if selected or p["role"] == "attachment"
            else "prefer_anatomical_hand_surface"
            if for_hands and not complete
            else "covered_by_body_surface"
        )
        rows.append(
            dict(
                name=p["name"],
                material=p["material"],
                role=p["role"],
                selected=selected,
                part_id=p["part_id"],
                binding_role=p["binding_role"],
                attachment_bone=p["attachment_bone"],
                reason=reason,
                vertices=len(p["vertices"]),
                triangles=len(p["triangles"]),
            )
        )
        if selected:
            vertices.append(p["vertices"])
            triangles.append(p["triangles"] + offset)
            offset += len(p["vertices"])
    if not vertices:
        raise ValueError("No body or body-substitute triangles selected for placement")
    v = np.concatenate(vertices)
    f = np.concatenate(triangles)
    return (
        v,
        f,
        dict(
            schema=1,
            purpose="hands" if for_hands else "body",
            parts=rows,
            labelled_body_covers_support=complete,
            explicit_mesh_roles=explicit,
            whole_humanoid_certified=False,
            body_median_edge_length=spacing,
            vertices=len(v),
            triangles=len(f),
            unclassified_parts=[
                p["name"] for p in prepared if p["reason"] == "unclassified_surface"
            ],
            original_mesh_changed=False,
        ),
    )
