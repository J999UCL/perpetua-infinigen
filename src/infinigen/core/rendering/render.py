# Copyright (C) 2023, Princeton University.
# This source code is licensed under the BSD 3-Clause license found in the LICENSE file in the root directory of this source tree.

# Authors:
# - Lahav Lipson - Render, flat shading, etc
# - Alex Raistrick - Compositing
# - Hei Law - Initial version


import json
import logging
import os
import re
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Literal

import bpy
import gin
import numpy as np
from imageio import imwrite

from infinigen.core import init
from infinigen.core.nodes.node_wrangler import Nodes, NodeWrangler
from infinigen.core.placement import camera as cam_util
from infinigen.core.rendering.post_render import (
    colorize_depth,
    colorize_flow,
    colorize_int_array,
    colorize_normals,
    load_depth,
    load_flow,
    load_normals,
    load_seg_mask,
    load_uniq_inst,
)
from infinigen.core.util.blender import set_geometry_option
from infinigen.core.util.logging import Timer
from infinigen.tools.datarelease_toolkit import reorganize_old_framesfolder
from infinigen.tools.suffixes import get_suffix

TRANSPARENT_SHADERS = {Nodes.TranslucentBSDF, Nodes.TransparentBSDF}

logger = logging.getLogger(__name__)
RGBD_SEQUENCE_NODE_TAG = "infinigen_rgbd_sequence"
MULTIVIEW_CAMERA_PATTERN = re.compile(r"^(?P<base>.+)(?P<suffix>_View(?P<index>\d+))$")


def set_deterministic_pass_indices():
    """Assign stable IndexOB values and return the matching lookup table."""
    objects = sorted(
        (obj for obj in bpy.context.view_layer.objects if not obj.hide_render),
        key=lambda obj: obj.name,
    )
    for index, obj in enumerate(objects, start=1):
        obj.pass_index = index
    return ["none", *(obj.name for obj in objects)]


def remove_translucency():
    # The asserts were added since these edge cases haven't appeared yet -Lahav
    for material in bpy.data.materials:
        nw = NodeWrangler(material.node_tree)
        for node in nw.nodes:
            if node.bl_idname == Nodes.MixShader:
                fac_soc, shader_1_soc, shader_2_soc = node.inputs
                assert shader_1_soc.is_linked and len(shader_1_soc.links) == 1
                assert shader_2_soc.is_linked and len(shader_2_soc.links) == 1
                shader_1_type = shader_1_soc.links[0].from_node.bl_idname
                shader_2_type = shader_2_soc.links[0].from_node.bl_idname
                assert not (
                    shader_1_type in TRANSPARENT_SHADERS
                    and shader_2_type in TRANSPARENT_SHADERS
                )
                if shader_1_type in TRANSPARENT_SHADERS:
                    assert not fac_soc.is_linked
                    fac_soc.default_value = 1.0
                elif shader_2_type in TRANSPARENT_SHADERS:
                    assert not fac_soc.is_linked
                    fac_soc.default_value = 0.0


def set_pass_indices():
    tree_output = {}
    index = 1
    for obj in bpy.data.objects:
        if obj.hide_render:
            continue
        if obj.pass_index == 0:
            obj.pass_index = index
            index += 1
        object_dict = {"type": obj.type, "object_index": obj.pass_index, "children": []}
        if obj.type == "MESH":
            object_dict["num_verts"] = len(obj.data.vertices)
            object_dict["num_faces"] = len(obj.data.polygons)
            object_dict["materials"] = obj.material_slots.keys()
            object_dict["unapplied_modifiers"] = obj.modifiers.keys()
        tree_output[obj.name] = object_dict
        for child_obj in obj.children:
            if child_obj.pass_index == 0:
                child_obj.pass_index = index
                index += 1
            object_dict["children"].append(child_obj.pass_index)
        index += 1
    return tree_output


def set_material_pass_indices():
    output_material_properties = {}
    mat_index = 1
    for mat in bpy.data.materials:
        if mat.pass_index == 0:
            mat.pass_index = mat_index
            mat_index += 1
        output_material_properties[mat.name] = {"pass_index": mat.pass_index}
    return output_material_properties


# Can be pasted directly into the blender console
def make_clay():
    clay_material = bpy.data.materials.new(name="clay")
    clay_material.diffuse_color = (0.2, 0.05, 0.01, 1)
    for obj in bpy.data.objects:
        if "atmosphere" not in obj.name.lower() and not obj.hide_render:
            if len(obj.material_slots) == 0:
                obj.active_material = clay_material
            else:
                for mat_slot in obj.material_slots:
                    mat_slot.material = clay_material


@gin.configurable
def compositor_postprocessing(
    nw,
    source,
    show=True,
    color_correct=True,
    distort=0,
    glare=False,
):
    if distort > 0:
        source = nw.new_node(
            Nodes.LensDistortion, input_kwargs={"Image": source, "Dispersion": distort}
        )

    if color_correct:
        source = nw.new_node(
            Nodes.BrightContrast,
            input_kwargs={"Image": source, "Bright": 1.0, "Contrast": 4.0},
        )

    if glare:
        source = nw.new_node(
            Nodes.Glare,
            input_kwargs={"Image": source},
            attrs={"glare_type": "GHOSTS", "threshold": 0.5, "mix": -0.99},
        )

    if show:
        nw.new_node(Nodes.Composite, input_kwargs={"Image": source})

    return source.outputs[0] if hasattr(source, "outputs") else source


@gin.configurable
def configure_compositor_output(
    nw,
    frames_folder,
    image_denoised,
    image_noisy,
    passes_to_save,
    saving_ground_truth,
):
    file_output_node_png = nw.new_node(
        Nodes.OutputFile,
        attrs={
            "base_path": str(frames_folder),
            "format.file_format": "PNG",
            "format.color_mode": "RGB",
        },
    )
    file_output_node_exr = nw.new_node(
        Nodes.OutputFile,
        attrs={
            "base_path": str(frames_folder),
            "format.file_format": "OPEN_EXR",
            "format.color_mode": "RGB",
        },
    )
    default_file_output_node = (
        file_output_node_exr if saving_ground_truth else file_output_node_png
    )
    file_slot_list = []
    viewlayer = bpy.context.scene.view_layers["ViewLayer"]
    render_layers = nw.new_node(Nodes.RenderLayers)
    for viewlayer_pass, socket_name in passes_to_save:
        if hasattr(viewlayer, f"use_pass_{viewlayer_pass}"):
            setattr(viewlayer, f"use_pass_{viewlayer_pass}", True)
        else:
            setattr(viewlayer.cycles, f"use_pass_{viewlayer_pass}", True)
        # must save the material pass index as EXR
        file_output_node = (
            default_file_output_node
            if viewlayer_pass != "material_index"
            else file_output_node_exr
        )

        slot_input = file_output_node.file_slots.new(socket_name)
        render_socket = render_layers.outputs[socket_name]
        match viewlayer_pass:
            case "vector":
                separate_color = nw.new_node(Nodes.CompSeparateColor, [render_socket])
                comnbine_color = nw.new_node(
                    Nodes.CompCombineColor,
                    [0, (separate_color, 3), (separate_color, 2), 0],
                )
                nw.links.new(comnbine_color.outputs[0], slot_input)
            case "normal":
                color = nw.new_node(
                    Nodes.CompositorMixRGB,
                    [None, render_socket, (0, 0, 0, 0)],
                    attrs={"blend_type": "ADD"},
                ).outputs[0]
                nw.links.new(color, slot_input)
            case _:
                nw.links.new(render_socket, slot_input)
        file_slot_list.append(file_output_node.file_slots[slot_input.name])

    slot_input = default_file_output_node.file_slots["Image"]
    image = image_denoised if image_denoised is not None else image_noisy
    nw.links.new(image, default_file_output_node.inputs["Image"])
    if saving_ground_truth:
        slot_input.path = "UniqueInstances"
    else:
        nw.links.new(image, file_output_node_exr.inputs["Image"])
        file_slot_list.append(file_output_node_exr.file_slots[slot_input.path])
    file_slot_list.append(default_file_output_node.file_slots[slot_input.path])

    return file_slot_list


def shader_random(nw: NodeWrangler):
    # Code generated using version 2.4.3 of the node_transpiler

    object_info = nw.new_node(Nodes.ObjectInfo_Shader)

    white_noise_texture = nw.new_node(
        Nodes.WhiteNoiseTexture, input_kwargs={"Vector": object_info.outputs["Random"]}
    )

    nw.new_node(
        Nodes.MaterialOutput,
        input_kwargs={"Surface": white_noise_texture.outputs["Color"]},
    )


def _replace_shader_with_randcolor(material: bpy.types.Material):
    nt = material.node_tree
    if nt is None:
        return
    logger.debug(f"Replacing shader with randcolor for {material.name}")
    nodes = nt.nodes
    object_info = nodes.new(type="ShaderNodeObjectInfo")
    white_noise_texture = nodes.new(type="ShaderNodeTexWhiteNoise")
    material_output = nodes["Material Output"]
    nt.links.new(object_info.outputs["Random"], white_noise_texture.inputs["Vector"])
    nt.links.new(
        white_noise_texture.outputs["Color"], material_output.inputs["Surface"]
    )


def _remove_volume_shading(material: bpy.types.Material):
    nt = material.node_tree
    if nt is None:
        return
    nw = NodeWrangler(nt)
    for output in nw.find(Nodes.MaterialOutput):
        if "Volume" not in output.inputs:
            continue
        vol_socket = output.inputs["Volume"]
        if len(vol_socket.links) > 0:
            nw.links.remove(vol_socket.links[0])


def _replace_materials_with_flat_shading(obj: bpy.types.Object):
    for i in range(len(obj.material_slots)):
        if obj.material_slots[i] is None or obj.material_slots[i].material is None:
            logger.debug(
                f"Skipping {obj.name} with empty material slot {i}/{len(obj.material_slots)}"
            )
            continue
        try:
            _replace_shader_with_randcolor(obj.material_slots[i].material)
        except Exception as e:
            mat = obj.material_slots[i].material
            raise RuntimeError(
                f"Error in blendergt flat_shading {_replace_shader_with_randcolor.__name__} for "
                f"{obj.name} with material slot {i} {mat.name}: {e}"
            )


def global_flat_shading():
    # Remove all volumes in the scene as they cause noisy depth
    for obj in bpy.context.scene.view_layers["ViewLayer"].objects:
        if "fire_system_type" in obj and obj["fire_system_type"] == "volume":
            continue
        if obj.name.lower() in {"atmosphere", "atmosphere_fine"}:
            bpy.data.objects.remove(obj)
            continue
        if obj.active_material is None:
            continue
        try:
            _remove_volume_shading(obj.active_material)
        except Exception as e:
            mat = obj.active_material
            raise RuntimeError(
                f"Error in blendergt flat_shading {_remove_volume_shading.__name__} for "
                f"{obj.name} with material {mat.name}: {e}"
            )

    bpy.context.view_layer.update()

    # Get rid of all nondiffuse materials. e.g. glass becomes solid, or else we get noisy depth (as of bl3.6 at least)
    for obj in bpy.context.scene.view_layers["ViewLayer"].objects:
        if obj.type != "MESH":
            logger.debug(
                f"{global_flat_shading.__name__} skipping {obj.name} with non-MESH type {obj.type}"
            )
            continue
        obj.hide_viewport = False
        if "fire_system_type" in obj and obj["fire_system_type"] == "gt_mesh":
            obj.hide_viewport = False
            obj.hide_render = False
        if (
            not hasattr(obj, "material_slots")
            or obj.material_slots is None
            or len(obj.material_slots) == 0
        ):
            logger.debug(
                f"{global_flat_shading.__name__} skipping {obj.name} with no material slots"
            )
            continue
        _replace_materials_with_flat_shading(obj)

    nw = NodeWrangler(bpy.data.worlds["World"].node_tree)
    for link in nw.links:
        nw.links.remove(link)


def postprocess_blendergt_outputs(frames_folder, output_stem, camera):
    # Save flow visualization
    flow_dst_path = frames_folder / f"Vector{output_stem}.exr"
    flow_array = load_flow(flow_dst_path)
    np.save(flow_dst_path.with_name(f"Flow{output_stem}.npy"), flow_array)

    flow_color = colorize_flow(flow_array)
    if flow_color is not None:
        imwrite(
            flow_dst_path.with_name(f"Flow{output_stem}.png"),
            flow_color,
        )
        flow_dst_path.unlink()

    # Save surface normal visualization
    normal_dst_path = frames_folder / f"Normal{output_stem}.exr"
    normal_array = load_normals(normal_dst_path, camera)
    np.save(flow_dst_path.with_name(f"SurfaceNormal{output_stem}.npy"), normal_array)
    imwrite(
        flow_dst_path.with_name(f"SurfaceNormal{output_stem}.png"),
        colorize_normals(normal_array),
    )
    normal_dst_path.unlink()

    # Save depth visualization
    depth_dst_path = frames_folder / f"Depth{output_stem}.exr"
    depth_array = load_depth(depth_dst_path)
    np.save(flow_dst_path.with_name(f"Depth{output_stem}.npy"), depth_array)
    imwrite(
        depth_dst_path.with_name(f"Depth{output_stem}.png"), colorize_depth(depth_array)
    )
    depth_dst_path.unlink()

    # Save segmentation visualization
    seg_dst_path = frames_folder / f"IndexOB{output_stem}.exr"
    seg_mask_array = load_seg_mask(seg_dst_path)
    np.save(
        flow_dst_path.with_name(f"ObjectSegmentation{output_stem}.npy"), seg_mask_array
    )
    imwrite(
        seg_dst_path.with_name(f"ObjectSegmentation{output_stem}.png"),
        colorize_int_array(seg_mask_array),
    )
    seg_dst_path.unlink()

    # Save unique instances visualization
    uniq_inst_path = frames_folder / f"UniqueInstances{output_stem}.exr"
    uniq_inst_array = load_uniq_inst(uniq_inst_path)
    np.save(
        flow_dst_path.with_name(f"InstanceSegmentation{output_stem}.npy"),
        uniq_inst_array,
    )
    imwrite(
        uniq_inst_path.with_name(f"InstanceSegmentation{output_stem}.png"),
        colorize_int_array(uniq_inst_array),
    )
    uniq_inst_path.unlink()


def postprocess_materialgt_output(frames_folder, output_stem):
    # Save material segmentation visualization if present
    ma_seg_dst_path = frames_folder / f"IndexMA{output_stem}.exr"
    if ma_seg_dst_path.is_file():
        ma_seg_mask_array = load_seg_mask(ma_seg_dst_path)
        np.save(
            ma_seg_dst_path.with_name(f"MaterialSegmentation{output_stem}.npy"),
            ma_seg_mask_array,
        )
        imwrite(
            ma_seg_dst_path.with_name(f"MaterialSegmentation{output_stem}.png"),
            colorize_int_array(ma_seg_mask_array),
        )
        ma_seg_dst_path.unlink()


def configure_compositor(
    frames_folder: Path,
    passes_to_save: list,
    flat_shading: bool,
):
    compositor_node_tree = bpy.context.scene.node_tree
    nw = NodeWrangler(compositor_node_tree)

    render_layers = nw.new_node(Nodes.RenderLayers)
    final_image_denoised = compositor_postprocessing(
        nw, source=render_layers.outputs["Image"]
    )

    final_image_noisy = (
        compositor_postprocessing(
            nw, source=render_layers.outputs["Noisy Image"], show=False
        )
        if bpy.context.scene.cycles.use_denoising
        else None
    )

    return configure_compositor_output(
        nw,
        frames_folder,
        image_denoised=final_image_denoised,
        image_noisy=final_image_noisy,
        passes_to_save=passes_to_save,
        saving_ground_truth=flat_shading,
    )


def configure_rgbd_compositor(
    frames_folder: Path,
    output_passes=("rgb", "depth", "object_index"),
):
    """Configure Infinigen's beauty image plus numeric depth and object IDs."""
    scene = bpy.context.scene
    scene.use_nodes = True
    nw = NodeWrangler(scene.node_tree)
    for node in list(nw.nodes):
        if node.get(RGBD_SEQUENCE_NODE_TAG, False):
            nw.nodes.remove(node)
    view_layer = scene.view_layers["ViewLayer"]
    view_layer.use_pass_z = "depth" in output_passes
    view_layer.use_pass_object_index = "object_index" in output_passes
    render_layers = nw.new_node(Nodes.RenderLayers)
    render_layers[RGBD_SEQUENCE_NODE_TAG] = True

    file_slots = []
    if "rgb" in output_passes:
        beauty = compositor_postprocessing(
            nw,
            source=render_layers.outputs["Image"],
            show=False,
            color_correct=False,
            distort=0,
            glare=False,
        )
        jpeg_output = nw.new_node(
            Nodes.OutputFile,
            attrs={
                "base_path": str(frames_folder),
                "format.file_format": "JPEG",
                "format.color_mode": "RGB",
                "format.quality": 95,
            },
        )
        jpeg_output[RGBD_SEQUENCE_NODE_TAG] = True
        jpeg_output.format.views_format = "INDIVIDUAL"
        jpeg_slot = jpeg_output.file_slots[0]
        jpeg_slot.path = "####"
        nw.links.new(beauty, jpeg_output.inputs[0])
        file_slots.append(jpeg_slot)

    numeric_passes = {
        "depth": ("depth_", "Depth"),
        "object_index": ("object_", "IndexOB"),
    }
    for pass_name in output_passes:
        if pass_name not in numeric_passes:
            continue
        prefix, socket_name = numeric_passes[pass_name]
        output = nw.new_node(
            Nodes.OutputFile,
            attrs={
                "base_path": str(frames_folder),
                "format.file_format": "OPEN_EXR",
                "format.color_mode": "RGB",
                "format.color_depth": "32",
                "format.exr_codec": "ZIP",
            },
        )
        output[RGBD_SEQUENCE_NODE_TAG] = True
        output.format.views_format = "INDIVIDUAL"
        slot = output.file_slots[0]
        slot.path = f"{prefix}####"
        nw.links.new(render_layers.outputs[socket_name], output.inputs[0])
        file_slots.append(slot)

    return tuple(file_slots)


def _configure_sequence_denoising(
    denoise: Literal["NONE", "OPTIX", "OPENIMAGEDENOISE"],
):
    scene = bpy.context.scene
    if denoise == "NONE":
        scene.cycles.use_denoising = False
        return
    if denoise not in {"OPTIX", "OPENIMAGEDENOISE"}:
        raise ValueError(f"Unsupported Cycles denoiser {denoise!r}")
    scene.cycles.denoiser = denoise
    if denoise == "OPENIMAGEDENOISE":
        scene.cycles.denoising_use_gpu = True
        scene.cycles.denoising_quality = "BALANCED"
    scene.cycles.use_denoising = True


def _configure_multiview_cameras(cameras: Sequence[bpy.types.Object]):
    camera_views = []
    camera_base = None
    for camera in cameras:
        match = MULTIVIEW_CAMERA_PATTERN.fullmatch(camera.name)
        if match is None:
            raise ValueError(
                f"Multi-View camera {camera.name!r} must end in '_ViewN'"
            )
        if camera.type != "CAMERA":
            raise TypeError(f"Multi-View object {camera.name!r} is not a camera")
        base = match.group("base")
        if camera_base is None:
            camera_base = base
        elif camera_base != base:
            raise ValueError("Multi-View cameras must share the same name base")
        camera_views.append((int(match.group("index")), camera, match.group("suffix")))

    if not camera_views:
        raise ValueError("At least one Multi-View camera is required")
    camera_views.sort(key=lambda item: item[0])
    if len({index for index, _, _ in camera_views}) != len(camera_views):
        raise ValueError("Multi-View camera indices must be unique")

    scene = bpy.context.scene
    scene.render.use_multiview = True
    scene.render.views_format = "MULTIVIEW"
    render_views = scene.render.views
    while len(render_views) < len(camera_views):
        render_views.new(f"__infinigen_view_{len(render_views)}")
    for index, render_view in enumerate(render_views):
        render_view.name = f"__infinigen_view_{index}"
        render_view.use = False
    for render_view, (_, _, suffix) in zip(render_views, camera_views, strict=False):
        render_view.name = suffix.removeprefix("_")
        render_view.camera_suffix = suffix
        render_view.file_suffix = suffix
        render_view.use = True
    scene.camera = camera_views[0][1]
    return [(camera, suffix) for _, camera, suffix in camera_views]


def _capture_camera_parameters(cameras: Sequence[bpy.types.Object]):
    scene = bpy.context.scene
    cv_axes = np.diag((1.0, -1.0, -1.0, 1.0))
    return {
        camera.name: (
            np.asarray(
                cam_util.camera.get_calibration_matrix_K_from_blender(camera.data),
                dtype=np.float32,
            ),
            np.asarray(camera.matrix_world, dtype=np.float32) @ cv_axes,
            (scene.render.resolution_y, scene.render.resolution_x),
        )
        for camera in cameras
    }


def _multiview_frame_outputs(
    output_root: Path,
    camera_views,
    frame: int,
    output_passes,
):
    specifications = {
        "rgb": ("", ".jpg"),
        "depth": ("depth_", ".exr"),
        "object_index": ("object_", ".exr"),
    }
    frame_outputs = {}
    for camera, suffix in camera_views:
        camera_root = output_root / camera.name
        camera_root.mkdir(parents=True, exist_ok=True)
        outputs = {}
        for pass_name in output_passes:
            prefix, extension = specifications[pass_name]
            source = output_root / f"{prefix}{frame:04d}{suffix}{extension}"
            destination = camera_root / f"{prefix}{frame:04d}{extension}"
            if not source.is_file():
                raise RuntimeError(f"Multi-View render did not produce {source}")
            source.replace(destination)
            outputs[pass_name] = destination
        frame_outputs[camera.name] = outputs
    return frame_outputs


def render_rgbd_multiview_sequence(
    cameras: Sequence[bpy.types.Object],
    output_root,
    frame_start: int,
    frame_end: int,
    resolution: tuple[int, int],
    samples: int,
    min_samples: int,
    device: str = "OPTIX",
    denoise: Literal["NONE", "OPTIX", "OPENIMAGEDENOISE"] = "OPENIMAGEDENOISE",
    displacement: Literal["DISPLACEMENT", "BUMP", "BOTH", "NONE"] = "BUMP",
    output_passes=("rgb", "depth", "object_index"),
    persistent_data=True,
    excludes=(),
    on_frame_complete: Callable[[int, dict], None] | None = None,
):
    """Render all cameras through one native Blender Multi-View call per frame.

    Cameras must share a base name and end in ``_ViewN``. Outputs are normalized
    into one directory per camera. Camera poses use the same OpenCV
    camera-to-world convention as :func:`save_camera_parameters`.
    """
    if frame_end < frame_start:
        raise ValueError("frame_end must be greater than or equal to frame_start")
    if min_samples < 1 or samples < min_samples:
        raise ValueError("samples must be positive and at least min_samples")
    supported_passes = {"rgb", "depth", "object_index"}
    if not output_passes or not set(output_passes) <= supported_passes:
        raise ValueError(
            f"output_passes must be a non-empty subset of {supported_passes}"
        )

    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    camera_views = _configure_multiview_cameras(tuple(cameras))
    ordered_cameras = tuple(camera for camera, _ in camera_views)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.frame_start = frame_start
    scene.frame_end = frame_end
    scene.render.resolution_x, scene.render.resolution_y = resolution
    scene.render.resolution_percentage = 100
    for camera in ordered_cameras:
        camera.data.sensor_height = camera.data.sensor_width * (
            scene.render.resolution_y / scene.render.resolution_x
        )
    scene.render.use_persistent_data = persistent_data
    scene.render.use_motion_blur = False
    scene.cycles.samples = samples
    scene.cycles.adaptive_min_samples = min_samples
    scene.cycles.debug_use_spatial_splits = False
    scene.cycles.debug_use_compact_bvh = False

    for exclude in excludes:
        bpy.data.objects[exclude].hide_render = True

    init.configure_cycles_devices(
        use_gpu=device != "CPU",
        device_type=device,
    )
    _configure_sequence_denoising(denoise)
    set_displacement_mode(displacement)

    if "object_index" in output_passes:
        object_names = set_deterministic_pass_indices()
        (output_root / "object-index-table.json").write_text(
            json.dumps(object_names, indent=2) + "\n"
        )
    configure_rgbd_compositor(output_root, output_passes)

    calibration = {
        camera.name: {"K": [], "T": [], "HW": []} for camera in ordered_cameras
    }
    for frame in range(frame_start, frame_end + 1):
        scene.frame_set(frame)
        bpy.context.view_layer.update()
        for camera_name, values in _capture_camera_parameters(
            ordered_cameras
        ).items():
            for key, value in zip(("K", "T", "HW"), values, strict=True):
                calibration[camera_name][key].append(value)
        with Timer(f"Actual RGB-D Multi-View rendering frame {frame}"):
            bpy.ops.render.render(write_still=False)
        frame_outputs = _multiview_frame_outputs(
            output_root, camera_views, frame, output_passes
        )
        if on_frame_complete is not None:
            on_frame_complete(frame, frame_outputs)

    outputs = {"cameras": {}}
    frames = range(frame_start, frame_end + 1)
    for camera in ordered_cameras:
        camera_root = output_root / camera.name
        camera_path = camera_root / "camera.npz"
        np.savez(
            camera_path,
            K=np.stack(calibration[camera.name]["K"]),
            T=np.asarray(calibration[camera.name]["T"], dtype=np.float32),
            HW=np.asarray(calibration[camera.name]["HW"], dtype=np.int32),
        )
        camera_outputs = {"camera": camera_path}
        for pass_name, prefix, extension in (
            ("rgb", "", ".jpg"),
            ("depth", "depth_", ".exr"),
            ("object_index", "object_", ".exr"),
        ):
            if pass_name in output_passes:
                camera_outputs[pass_name] = [
                    camera_root / f"{prefix}{frame:04d}{extension}"
                    for frame in frames
                ]
        outputs["cameras"][camera.name] = camera_outputs
    if "object_index" in output_passes:
        outputs["object_index_table"] = output_root / "object-index-table.json"
    return outputs


def _unlink_material_displacement_output(material: bpy.types.Material):
    if material.node_tree is None:
        return
    nw = NodeWrangler(material.node_tree)
    material_outputs = nw.find(Nodes.MaterialOutput)
    for output_node in material_outputs:
        if "Displacement" not in output_node.inputs:
            continue
        displacement_input = output_node.inputs["Displacement"]
        for link in displacement_input.links:
            logger.debug(
                f"{_unlink_material_displacement_output.__name__} removing {link} to {output_node.name} in {material.name}"
            )
            nw.links.remove(link)


@gin.configurable
def set_displacement_mode(
    displacement_mode: Literal["DISPLACEMENT", "BUMP", "BOTH", "NONE"] = "DISPLACEMENT",
):
    match displacement_mode:
        case "NONE":
            for material in bpy.data.materials:
                _unlink_material_displacement_output(material)
        case "DISPLACEMENT" | "BUMP" | "BOTH":
            for material in bpy.data.materials:
                set_geometry_option(material, displacement_mode)
        case _:
            raise ValueError(f"Invalid displacement mode: {displacement_mode}")


@gin.configurable
def render_image(
    camera: bpy.types.Object,
    frames_folder,
    passes_to_save,
    render_resolution_override=None,
    excludes=[],
    use_dof=False,
    dof_aperture_fstop=2.8,
    flat_shading=False,
    override_num_samples=None,
):
    tic = time.time()

    for exclude in excludes:
        bpy.data.objects[exclude].hide_render = True

    init.configure_cycles_devices()
    set_displacement_mode()

    tmp_dir = frames_folder.parent.resolve() / "tmp"
    tmp_dir.mkdir(exist_ok=True)
    bpy.context.scene.render.filepath = f"{tmp_dir}{os.sep}"

    camrig_id, subcam_id = cam_util.get_id(camera)

    if override_num_samples is not None:  # usually used for GT
        bpy.context.scene.cycles.samples = override_num_samples

    if flat_shading:
        with Timer("Set object indices"):
            object_data = set_pass_indices()
            json_object = json.dumps(object_data, indent=4)
            first_frame = bpy.context.scene.frame_start
            suffix = get_suffix(
                dict(
                    cam_rig=camrig_id,
                    resample=0,
                    frame=first_frame,
                    subcam=subcam_id,
                )
            )
            (frames_folder / f"Objects{suffix}.json").write_text(json_object)

        with Timer("Flat Shading"):
            global_flat_shading()
    else:
        segment_materials = "material_index" in (x[0] for x in passes_to_save)
        if segment_materials:
            with Timer("Set material indices"):
                material_data = set_material_pass_indices()
                json_object = json.dumps(material_data, indent=4)
                first_frame = bpy.context.scene.frame_start
                suffix = get_suffix(
                    dict(
                        cam_rig=camrig_id,
                        resample=0,
                        frame=first_frame,
                        subcam=subcam_id,
                    )
                )
                (frames_folder / f"Materials{suffix}.json").write_text(json_object)

    if not bpy.context.scene.use_nodes:
        bpy.context.scene.use_nodes = True
    file_slot_nodes = configure_compositor(frames_folder, passes_to_save, flat_shading)

    indices = dict(cam_rig=camrig_id, resample=0, subcam=subcam_id)

    ## Update output names
    fileslot_suffix = get_suffix({"frame": "####", **indices})
    for file_slot in file_slot_nodes:
        file_slot.path = f"{file_slot.path}{fileslot_suffix}"

    if use_dof == "IF_TARGET_SET":
        use_dof = camera.data.dof.focus_object is not None
    elif use_dof is not None:
        camera.data.dof.use_dof = use_dof
        camera.data.dof.aperture_fstop = dof_aperture_fstop

    if render_resolution_override is not None:
        bpy.context.scene.render.resolution_x = render_resolution_override[0]
        bpy.context.scene.render.resolution_y = render_resolution_override[1]

    # Render the scene
    bpy.context.scene.camera = camera
    with Timer("Actual rendering"):
        bpy.ops.render.render(animation=True)

    with Timer("Post Processing"):
        for frame in range(
            bpy.context.scene.frame_start, bpy.context.scene.frame_end + 1
        ):
            if flat_shading:
                bpy.context.scene.frame_set(frame)
                suffix = get_suffix(dict(frame=frame, **indices))
                postprocess_blendergt_outputs(frames_folder, suffix, camera)
            else:
                cam_util.save_camera_parameters(
                    camera,
                    output_folder=frames_folder,
                    frame=frame,
                )
                bpy.context.scene.frame_set(frame)
                suffix = get_suffix(dict(frame=frame, **indices))
                postprocess_materialgt_output(frames_folder, suffix)

    for file in tmp_dir.glob("*.png"):
        file.unlink()

    reorganize_old_framesfolder(frames_folder)

    logger.info(f"rendering time: {time.time() - tic}")
