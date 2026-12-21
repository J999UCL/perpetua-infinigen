# Changes from upstream Infinigen

This is a modified version of [Infinigen](https://github.com/princeton-vl/infinigen)
(Princeton University, BSD 3-Clause), based on upstream commit
`25a7d284dc21fdea6525cdfc6be4c10e4d79f28f`. It is maintained for
[Perpetua](https://github.com/J999UCL/perpetua) and is not endorsed by the
Infinigen authors. The upstream `LICENSE` is unchanged and applies to this fork.

Main changes:

- indoor and outdoor generation lifecycle hooks (`infinigen_examples/generation_hooks.py`)
- indoor layout retries, room-area targets and stable room IDs
- parallel terrain asset generation, CUDA terrain by default
- faster outdoor camera visibility culling
- one-pass RGB-D sequence rendering
- Blender 4.2 and empty-mesh compatibility fixes
- stage progress reporting
- upstream GitHub Actions workflows removed
