#!/usr/bin/env python3
"""
scale_sensitivity_demo.py

Self-contained metrological sensitivity demo illustrating how relative vs.
absolute voxel pitch affects 3D geometric lacunarity comparisons across mesh groups.

Usage:
  1) Run out-of-the-box with built-in synthetic meshes:
       python scale_sensitivity_demo.py

  2) Run on a custom directory of user-supplied meshes (.ply, .stl, .obj):
       python scale_sensitivity_demo.py --mesh-dir /path/to/your/meshes
"""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import trimesh
from scipy.ndimage import uniform_filter
from scipy.stats import kruskal
from sklearn.decomposition import PCA


def generate_synthetic_corpus(n_per_group: int = 30, seed: int = 42) -> list[dict]:
    """Generate two synthetic mesh groups differing in overall physical scale."""
    rng = np.random.default_rng(seed)
    records = []

    group_specs = {
        "Group_A_Compact": {"base_radius": 18.0, "roughness": 0.08},
        "Group_B_Large": {"base_radius": 34.0, "roughness": 0.08},
    }

    for group_name, spec in group_specs.items():
        for i in range(n_per_group):
            mesh = trimesh.creation.icosphere(subdivisions=3, radius=1.0)
            # Apply anisotropic scaling and deterministic surface perturbation
            axes_scale = spec["base_radius"] * rng.uniform(0.85, 1.25, size=3)
            vertices = mesh.vertices * axes_scale
            radial_noise = 1.0 + rng.normal(0.0, spec["roughness"], size=(len(vertices), 1))
            mesh.vertices = vertices * radial_noise

            records.append(
                {
                    "group": group_name,
                    "mesh_id": f"{group_name}_{i:03d}",
                    "mesh": mesh,
                }
            )
    return records


def load_custom_meshes(mesh_dir: Path) -> list[dict]:
    """
    Load user-supplied 3D meshes (.ply, .stl, .obj) from a directory.
    If subdirectories exist, subfolder names are used as group labels;
    otherwise meshes are split into two size-based cohorts for comparison.
    """
    supported = {".ply", ".stl", ".obj"}
    files = sorted([p for p in mesh_dir.rglob("*") if p.suffix.lower() in supported])
    if not files:
        raise FileNotFoundError(f"No supported mesh files ({supported}) found in {mesh_dir}")

    records = []
    for path in files:
        mesh = trimesh.load(path, process=False)
        if isinstance(mesh, trimesh.Scene):
            mesh = trimesh.util.concatenate(tuple(mesh.geometry.values()))
        group = path.parent.name if path.parent != mesh_dir else "Custom_Cohort"
        records.append(
            {
                "group": group,
                "mesh_id": path.stem,
                "mesh": mesh,
            }
        )

    # Ensure at least two comparison groups if all files sit in a flat folder
    unique_groups = {r["group"] for r in records}
    if len(unique_groups) < 2 and len(records) >= 4:
        extents = np.array([np.linalg.norm(r["mesh"].extents) for r in records])
        median_extent = np.median(extents)
        for r, ext in zip(records, extents):
            r["group"] = "Cohort_Below_Median_Size" if ext <= median_extent else "Cohort_Above_Median_Size"

    return records


def split_pca_halves(mesh: trimesh.Trimesh):
    """Split a mesh along its minor PCA axis into two opposing face subsets."""
    try:
        pca = PCA(n_components=3).fit(mesh.vertices)
        minor_axis = pca.components_[2]
        dots = np.dot(mesh.face_normals, minor_axis)
        pos_idx = np.where(dots >= 0)[0]
        neg_idx = np.where(dots < 0)[0]

        ratio = len(pos_idx) / max(len(mesh.faces), 1)
        if ratio < 0.25 or ratio > 0.75:
            return None, None

        m_pos = mesh.submesh([pos_idx], append=True)
        m_neg = mesh.submesh([neg_idx], append=True)
        return m_pos, m_neg
    except Exception:
        return None, None


def compute_gliding_box_lacunarity(mesh: trimesh.Trimesh, pitch: float, n_scales: int = 12) -> float:
    """Compute mean 3D gliding-box lacunarity at a specified voxel pitch."""
    if mesh is None or mesh.is_empty or pitch <= 0:
        return np.nan
    try:
        voxelized = mesh.voxelized(pitch=pitch)
        if not hasattr(voxelized, "matrix"):
            return np.nan
        bm = voxelized.matrix.astype(bool)

        if min(bm.shape) < 4:
            pad_width = [(max(0, 4 - s), 0) for s in bm.shape]
            bm = np.pad(bm, pad_width, mode="constant", constant_values=False)

        max_box = min(bm.shape) // 2
        if max_box < 2:
            return np.nan

        box_sizes = np.unique(np.logspace(np.log10(2), np.log10(max_box), n_scales).astype(int))
        values = []
        for bs in box_sizes:
            if bs > min(bm.shape):
                continue
            mass_map = uniform_filter(bm.astype(float), size=bs, mode="constant") * (bs**3)
            valid = mass_map[bs // 2 : -bs // 2, bs // 2 : -bs // 2, bs // 2 : -bs // 2]
            counts = np.round(valid).astype(int).ravel()
            counts = counts[counts > 0]
            if len(counts) < 2:
                continue
            mu = np.mean(counts)
            if mu > 0:
                values.append(np.var(counts) / (mu**2))

        return float(np.mean(values)) if len(values) >= 3 else np.nan
    except Exception:
        return np.nan


def evaluate_condition(records: list[dict], mode: str, pitch_value: float) -> pd.DataFrame:
    """
    Evaluate asymmetry ratio across meshes under either:
      - 'relative': voxel pitch scales proportionally with object bounding extent
      - 'fixed': voxel pitch is locked in physical units (e.g., 0.5 mm, 0.3 mm)
    """
    rows = []
    for rec in records:
        mesh = rec["mesh"]
        m_a, m_b = split_pca_halves(mesh)
        if m_a is None or m_b is None:
            continue

        if mode == "relative":
            # Object-relative discretization (introduces scale-dependent bias)
            extent = float(np.max(mesh.extents))
            pitch = max(extent / pitch_value, 1e-4)
        else:
            pitch = pitch_value

        lac_a = compute_gliding_box_lacunarity(m_a, pitch=pitch)
        lac_b = compute_gliding_box_lacunarity(m_b, pitch=pitch)

        if np.isfinite(lac_a) and np.isfinite(lac_b) and lac_a > 1e-6:
            rows.append(
                {
                    "group": rec["group"],
                    "mesh_id": rec["mesh_id"],
                    "ratio": lac_b / lac_a,
                }
            )
    return pd.DataFrame(rows)


def summarize_groups(df: pd.DataFrame, label: str) -> dict:
    groups = [g["ratio"].values for _, g in df.groupby("group") if len(g) > 1]
    if len(groups) < 2:
        return {"Condition": label, "N": len(df), "Kruskal_H": np.nan, "p_value": np.nan}
    stat, p_val = kruskal(*groups)
    return {
        "Condition": label,
        "N": len(df),
        "Kruskal_H": round(float(stat), 4),
        "p_value": float(p_val),
    }


def main():
    parser = argparse.ArgumentParser(description="3D Metrological Scale-Sensitivity Demo")
    parser.add_argument(
        "--mesh-dir",
        type=Path,
        default=None,
        help="Optional directory containing user-supplied .ply/.stl/.obj meshes.",
    )
    parser.add_argument(
        "--n-synthetic",
        type=int,
        default=30,
        help="Number of synthetic meshes per group when --mesh-dir is omitted (default: 30).",
    )
    args = parser.parse_args()

    if args.mesh_dir is not None:
        print(f"Loading custom meshes from: {args.mesh_dir}")
        records = load_custom_meshes(args.mesh_dir)
    else:
        print(f"Generating synthetic 3D mesh corpus ({args.n_synthetic} meshes/group)...")
        records = generate_synthetic_corpus(n_per_group=args.n_synthetic)

    df_rel = evaluate_condition(records, mode="relative", pitch_value=45.0)
    df_fix_05 = evaluate_condition(records, mode="fixed", pitch_value=0.5)
    df_fix_03 = evaluate_condition(records, mode="fixed", pitch_value=0.3)

    common_ids = set(df_rel["mesh_id"]) & set(df_fix_05["mesh_id"]) & set(df_fix_03["mesh_id"])
    df_rel = df_rel[df_rel["mesh_id"].isin(common_ids)]
    df_fix_05 = df_fix_05[df_fix_05["mesh_id"].isin(common_ids)]
    df_fix_03 = df_fix_03[df_fix_03["mesh_id"].isin(common_ids)]

    summary = pd.DataFrame(
        [
            summarize_groups(df_rel, "Object-Relative Voxel Pitch (Uncalibrated)"),
            summarize_groups(df_fix_05, "Fixed Physical Voxel Pitch (0.50 units)"),
            summarize_groups(df_fix_03, "Fixed Physical Voxel Pitch (0.30 units)"),
        ]
    )

    print("\n=== Scale Sensitivity Summary (Common Mesh Subset) ===")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()