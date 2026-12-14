# 3D Metrological Scale-Sensitivity Demo

A minimal, self-contained demonstration of how **discretization scale** (object-relative vs. fixed physical voxel pitch) can induce apparent statistical differences between 3D mesh cohorts that disappear once measurement resolution is anchored in physical units.

## Purpose & Scope

In 3D geometric pipelines and Digital Twin ingestion workflows, apparent group-level differences can arise from how a mesh is voxelized or normalized rather than from intrinsic physical structure. This repository provides a portable, standalone verification script designed for reviewers and independent labs to test this behavior directly.

- **Included:** Synthetic 3D mesh generator, PCA-based geometric partitioning, gliding-box voxel lacunarity measurement, and a plug-and-play directory loader (`--mesh-dir`) for running the same check on custom `.ply`, `.stl`, or `.obj` meshes.
- **Excluded:** Custodial archaeological datasets under third-party agreements, manuscripts currently under peer review, and domain-specific calibration weights or proprietary production pipelines.

## Quickstart

### 1. Install dependencies

```bash
pip install numpy pandas scipy scikit-learn trimesh