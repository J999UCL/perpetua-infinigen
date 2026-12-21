# Changes from upstream Infinigen

This is a modified version of [Infinigen](https://github.com/princeton-vl/infinigen)
(Princeton University, BSD 3-Clause), based on upstream commit
`25a7d284dc21fdea6525cdfc6be4c10e4d79f28f`. It is maintained for
[Perpetua](https://github.com/J999UCL/perpetua) and is not endorsed by the
Infinigen authors. The upstream `LICENSE` is unchanged and applies to this fork.

## Scene generation

- Lifecycle hooks for indoor and outdoor generation, so Perpetua can add its own
  steps: [`generation_hooks.py`](src/infinigen_examples/generation_hooks.py), [`generate_indoors.py`](src/infinigen_examples/generate_indoors.py), [`generate_nature.py`](src/infinigen_examples/generate_nature.py)
- Indoor layouts are checked for usable space and retried with a new seed, with
  stable room IDs: [`generate_indoors.py`](src/infinigen_examples/generate_indoors.py), [`singleroom.gin`](src/infinigen_examples/configs_indoor/singleroom.gin), [`fast_solve.gin`](src/infinigen_examples/configs_indoor/fast_solve.gin)
- Configurable target area for each room type: [`home.py`](src/infinigen_examples/constraints/home.py)
- Wider doors and a coarser room layout by default: [`constants.py`](src/infinigen/core/constraints/constraint_language/constants.py)
- Progress reporting for each stage: [`pipeline.py`](src/infinigen/core/util/pipeline.py)

## Terrain and visibility

- Terrain assets are generated in parallel: [`asset_generation.py`](src/infinigen/terrain/elements/asset_generation.py)
- Terrain uses CUDA by default: [`core.py`](src/infinigen/terrain/core.py)
- Faster camera visibility checks for outdoor scenes: [`placement.py`](src/infinigen/core/placement/placement.py), [`split_in_view.py`](src/infinigen/core/placement/split_in_view.py)

## Rendering

- RGB and depth for a multi-camera sequence in one pass: `render_rgbd_multiview_sequence` in [`render.py`](src/infinigen/core/rendering/render.py)
- The Infinigen V2 exporter writes images as JPG instead of PNG: [`blender_render.py`](src/infinigen2/exporters/util/blender_render.py)

## Fixes and repository

- Blender 4.2 and empty-mesh fixes: [`blender.py`](src/infinigen/core/util/blender.py), [`mesh.py`](src/infinigen/terrain/utils/mesh.py), [`uniform_mesher.py`](src/infinigen/terrain/mesher/uniform_mesher.py)
- Sofa fabric uses the sofa's own UV coordinates: [`sofa.py`](src/infinigen/assets/objects/seating/sofa.py), [`sofa_fabric.py`](src/infinigen/assets/materials/fabric/sofa_fabric.py)
- Upstream GitHub Actions workflows removed

[Compare every change with upstream](https://github.com/J999UCL/perpetua-infinigen/compare/25a7d284dc21fdea6525cdfc6be4c10e4d79f28f...main).
