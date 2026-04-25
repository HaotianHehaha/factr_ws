#!/usr/bin/env python3
"""Compute inertia from an STL mesh with a user-specified mass.

Example:
  python3 scripts/compute_stl_inertia.py \
      src/factr_teleop/urdf/meshes/link_1.STL \
      --mass 0.85

If the mesh units are millimeters, convert them to meters first:
  python3 scripts/compute_stl_inertia.py mesh.STL --mass 0.85 --scale 0.001
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import trimesh


def _load_as_mesh(mesh_path: Path) -> trimesh.Trimesh:
    loaded = trimesh.load(mesh_path, force="mesh")
    if isinstance(loaded, trimesh.Scene):
        if not loaded.geometry:
            raise ValueError(f"Mesh file contains an empty scene: {mesh_path}")
        loaded = trimesh.util.concatenate(tuple(loaded.geometry.values()))
    if not isinstance(loaded, trimesh.Trimesh):
        raise TypeError(f"Unsupported mesh type: {type(loaded)!r}")
    return loaded


def _format_matrix(matrix: np.ndarray) -> str:
    rows = []
    for row in matrix:
        rows.append("[" + ", ".join(f"{value: .9e}" for value in row) + "]")
    return "\n".join(rows)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Compute a mesh inertia matrix using trimesh and a manually specified mass."
    )
    parser.add_argument("mesh", type=Path, help="Path to an STL mesh file.")
    parser.add_argument(
        "--mass",
        type=float,
        required=True,
        help="Target mass in kg.",
    )
    parser.add_argument(
        "--scale",
        type=float,
        default=1.0,
        help="Uniform scale applied to the mesh before computation. Use 0.001 for mm -> m.",
    )
    args = parser.parse_args()

    if args.mass <= 0.0:
        raise ValueError("--mass must be > 0")
    if args.scale <= 0.0:
        raise ValueError("--scale must be > 0")
    if not args.mesh.exists():
        raise FileNotFoundError(f"Mesh file not found: {args.mesh}")

    mesh = _load_as_mesh(args.mesh)
    mesh = mesh.copy()
    mesh.apply_scale(args.scale)

    if not mesh.is_watertight:
        print(
            "[WARN] Mesh is not watertight. Volume and inertia may be inaccurate.",
            file=sys.stderr,
        )

    props = mesh.mass_properties
    volume = float(props["volume"])
    reference_mass = float(props["mass"])
    center_mass = np.asarray(props["center_mass"], dtype=float)
    reference_inertia = np.asarray(props["inertia"], dtype=float)

    if volume <= 0.0:
        raise ValueError(
            "Computed mesh volume is <= 0. Check face winding, watertightness, or unit scale."
        )
    if reference_mass <= 0.0:
        raise ValueError("Reference mass returned by trimesh is <= 0")

    density = args.mass / volume
    scale = args.mass / reference_mass
    inertia = reference_inertia * scale

    print(f"mesh_path: {args.mesh}")
    print(f"scale: {args.scale}")
    print(f"mass_kg: {args.mass:.9f}")
    print(f"volume_m3: {volume:.9e}")
    print(f"density_kg_m3: {density:.9f}")
    print("center_of_mass_m:")
    print("[" + ", ".join(f"{value: .9e}" for value in center_mass) + "]")
    print("inertia_matrix_about_com_kg_m2:")
    print(_format_matrix(inertia))

    ixx = inertia[0, 0]
    ixy = inertia[0, 1]
    ixz = inertia[0, 2]
    iyy = inertia[1, 1]
    iyz = inertia[1, 2]
    izz = inertia[2, 2]

    print("urdf_origin_xyz:")
    print(" ".join(f"{value:.9g}" for value in center_mass))
    print("urdf_inertia:")
    print(
        f'ixx="{ixx:.9g}" ixy="{ixy:.9g}" ixz="{ixz:.9g}" '
        f'iyy="{iyy:.9g}" iyz="{iyz:.9g}" izz="{izz:.9g}"'
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


