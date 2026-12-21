import inspect

import bpy
import numpy as np

from infinigen.core.rendering.render import (
    RGBD_SEQUENCE_NODE_TAG,
    _configure_sequence_denoising,
    configure_rgbd_compositor,
    render_rgbd_multiview_sequence,
    set_deterministic_pass_indices,
)


def test_sequence_defaults_to_gpu_oidn_balanced_and_bump():
    parameters = inspect.signature(render_rgbd_multiview_sequence).parameters

    assert parameters["denoise"].default == "OPENIMAGEDENOISE"
    assert parameters["displacement"].default == "BUMP"

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"

    _configure_sequence_denoising(parameters["denoise"].default)

    assert scene.cycles.use_denoising
    assert scene.cycles.denoiser == "OPENIMAGEDENOISE"
    assert scene.cycles.denoising_use_gpu is True
    assert scene.cycles.denoising_quality == "BALANCED"


def test_object_indices_are_name_sorted():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.mesh.primitive_cube_add()
    bpy.context.object.name = "z_object"
    bpy.ops.mesh.primitive_cube_add()
    bpy.context.object.name = "a_object"

    table = set_deterministic_pass_indices()

    assert table == ["none", "a_object", "z_object"]
    assert bpy.data.objects["a_object"].pass_index == 1
    assert bpy.data.objects["z_object"].pass_index == 2


def test_rgbd_compositor_replaces_only_its_previous_nodes(tmp_path):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.use_nodes = True
    original = scene.node_tree.nodes.new("CompositorNodeValue")

    configure_rgbd_compositor(tmp_path / "first")
    first_count = sum(
        node.get(RGBD_SEQUENCE_NODE_TAG, False) for node in scene.node_tree.nodes
    )
    configure_rgbd_compositor(tmp_path / "second")
    tagged = [
        node
        for node in scene.node_tree.nodes
        if node.get(RGBD_SEQUENCE_NODE_TAG, False)
    ]

    assert first_count == len(tagged) == 4
    assert original in scene.node_tree.nodes[:]
    assert scene.view_layers["ViewLayer"].use_pass_z
    assert scene.view_layers["ViewLayer"].use_pass_object_index
    assert sorted(
        node.format.file_format for node in tagged if node.type == "OUTPUT_FILE"
    ) == ["JPEG", "OPEN_EXR", "OPEN_EXR"]


def test_rgb_only_compositor_has_no_numeric_outputs(tmp_path):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"

    configure_rgbd_compositor(tmp_path, output_passes=("rgb",))

    outputs = [
        node
        for node in scene.node_tree.nodes
        if node.get(RGBD_SEQUENCE_NODE_TAG, False) and node.type == "OUTPUT_FILE"
    ]
    assert [node.format.file_format for node in outputs] == ["JPEG"]
    assert not scene.view_layers["ViewLayer"].use_pass_z
    assert not scene.view_layers["ViewLayer"].use_pass_object_index


def test_native_multiview_rgbd_sequence(tmp_path):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.world = bpy.data.worlds.new("World")
    scene.world.color = (0.05, 0.05, 0.05)
    scene.cycles.debug_use_spatial_splits = True
    scene.cycles.debug_use_compact_bvh = True
    bpy.ops.mesh.primitive_cube_add()

    cameras = []
    for index in range(4):
        camera_data = bpy.data.cameras.new(f"Camera_View{index}")
        camera_data.lens = 50.0
        camera_data.sensor_width = 36.0
        camera = bpy.data.objects.new(f"Camera_View{index}", camera_data)
        scene.collection.objects.link(camera)
        camera.location = (index * 0.1, 0, 5)
        cameras.append(camera)
    cameras[0].location.x = 0
    cameras[0].keyframe_insert("location", frame=1)
    cameras[0].location.x = 1
    cameras[0].keyframe_insert("location", frame=2)

    render_initializations = []

    def record_render_initialization(_scene):
        render_initializations.append(_scene.frame_current)

    bpy.app.handlers.render_init.append(record_render_initialization)
    completed = []
    try:
        outputs = render_rgbd_multiview_sequence(
            cameras=cameras,
            output_root=tmp_path,
            frame_start=1,
            frame_end=2,
            resolution=(16, 16),
            samples=1,
            min_samples=1,
            device="CPU",
            denoise="NONE",
            displacement="NONE",
            on_frame_complete=lambda frame, paths: completed.append((frame, paths)),
        )
    finally:
        bpy.app.handlers.render_init.remove(record_render_initialization)

    assert render_initializations == [1, 2]
    assert [frame for frame, _ in completed] == [1, 2]
    assert scene.render.use_multiview
    assert scene.render.views_format == "MULTIVIEW"
    assert scene.render.use_persistent_data
    assert not scene.render.use_motion_blur
    assert not scene.cycles.debug_use_spatial_splits
    assert not scene.cycles.debug_use_compact_bvh
    assert [camera.data.sensor_width for camera in cameras] == [36.0] * 4
    assert [view.camera_suffix for view in scene.render.views if view.use] == [
        "_View0",
        "_View1",
        "_View2",
        "_View3",
    ]

    assert set(outputs["cameras"]) == {camera.name for camera in cameras}
    for camera in cameras:
        camera_root = tmp_path / camera.name
        assert sorted(path.name for path in camera_root.iterdir()) == [
            "0001.jpg",
            "0002.jpg",
            "camera.npz",
            "depth_0001.exr",
            "depth_0002.exr",
            "object_0001.exr",
            "object_0002.exr",
        ]
        with np.load(camera_root / "camera.npz") as calibration:
            assert calibration["K"].shape == (2, 3, 3)
            assert calibration["T"].shape == (2, 4, 4)
            assert calibration["HW"].tolist() == [[16, 16], [16, 16]]
    with np.load(tmp_path / "Camera_View0" / "camera.npz") as calibration:
        assert calibration["T"][:, 0, 3].tolist() == [0.0, 1.0]
        np.testing.assert_allclose(calibration["K"][:, 0, 0], 50.0 * 16 / 36.0)

    assert (tmp_path / "object-index-table.json").is_file()
    assert not list(tmp_path.glob("*discard*"))
    assert not list(tmp_path.glob("*.jpg"))
    assert not list(tmp_path.glob("*.exr"))
