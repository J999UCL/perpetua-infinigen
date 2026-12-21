# Copyright (C) 2023, Princeton University.
# This source code is licensed under the BSD 3-Clause license found in the LICENSE file in the root directory
# of this source tree.

import argparse
import logging
from pathlib import Path

# ruff: noqa: E402
# NOTE: logging config has to be before imports that use logging
logging.basicConfig(
    format="[%(asctime)s.%(msecs)03d] [%(module)s] [%(levelname)s] | %(message)s",
    datefmt="%H:%M:%S",
    level=logging.INFO,
)

import bpy
import gin
import numpy as np

from infinigen import module_parent_path
from infinigen.assets import lighting
from infinigen.assets.materials.dev import InvisibleToCamera
from infinigen.assets.objects.wall_decorations.skirting_board import (
    make_skirting_board,
)
from infinigen.assets.placement.floating_objects import FloatingObjectPlacement
from infinigen.assets.utils.decorate import read_co
from infinigen.core import execute_tasks, init, placement, tagging
from infinigen.core import tags as t
from infinigen.core.constraints import checks
from infinigen.core.constraints import constraint_language as cl
from infinigen.core.constraints import reasoning as r
from infinigen.core.constraints.example_solver import (
    greedy,
    populate,
    state_def,
)
from infinigen.core.constraints.example_solver.room import decorate as room_dec
from infinigen.core.constraints.example_solver.solve import Solver
from infinigen.core.placement import camera_trajectories as cam_traj
from infinigen.core.util import blender as butil
from infinigen.core.util import camera as cam_util
from infinigen.core.util import ocmesher_utils, pipeline
from infinigen.core.util.imu import save_imu_tum_files
from infinigen.core.util.math import int_hash
from infinigen.core.util.test_utils import (
    import_item,
    load_txt_list,
)
from infinigen.terrain import Terrain
from infinigen.tools.convert_displacement import convert_shader_displacement
from infinigen_examples.constraints import home as home_constraints
from infinigen_examples.constraints import util as cu
from infinigen_examples.generation_hooks import (
    IndoorGenerationContext,
    IndoorGenerationHooks,
    IndoorRoomLayoutContext,
)
from infinigen_examples.util.generate_indoors_util import (
    apply_greedy_restriction,
    create_outdoor_backdrop,
    hide_other_rooms,
    place_cam_overhead,
    restrict_solving,
)

from . import (
    generate_nature,  # noqa: F401 # needed for nature gin configs to be loaded
)

logger = logging.getLogger(__name__)

__all__ = ["compose_indoors"]


def default_greedy_stages():
    """Returns descriptions of what will be covered by each greedy stage of the solver.

    Any domain containing one or more VariableTags is greedy: it produces many separate domains,
        one for each possible assignment of the unresolved variables.
    """

    on_floor = cl.StableAgainst({}, cu.floortags)
    on_wall = cl.StableAgainst({}, cu.walltags)
    on_ceiling = cl.StableAgainst({}, cu.ceilingtags)
    side = cl.StableAgainst({}, cu.side)

    all_room = r.Domain({t.Semantics.Room, -t.Semantics.Object})
    all_obj = r.Domain({t.Semantics.Object, -t.Semantics.Room})

    all_obj_in_room = all_obj.with_relation(
        cl.AnyRelation(), all_room.with_tags(cu.variable_room)
    )
    primary = all_obj_in_room.with_relation(-cl.AnyRelation(), all_obj)

    greedy_stages = {}

    greedy_stages["rooms"] = all_room

    greedy_stages["on_floor_and_wall"] = primary.with_relation(
        on_floor, all_room
    ).with_relation(on_wall, all_room)
    greedy_stages["on_floor_freestanding"] = primary.with_relation(
        on_floor, all_room
    ).with_relation(-on_wall, all_room)
    greedy_stages["on_wall"] = (
        primary.with_relation(-on_floor, all_room)
        .with_relation(-on_ceiling, all_room)
        .with_relation(on_wall, all_room)
    )
    greedy_stages["on_ceiling"] = (
        primary.with_relation(-on_floor, all_room)
        .with_relation(on_ceiling, all_room)
        .with_relation(-on_wall, all_room)
    )

    secondary = all_obj.with_relation(
        cl.AnyRelation(), all_obj_in_room.with_tags(cu.variable_obj)
    )

    greedy_stages["side_obj"] = (
        secondary.with_relation(side, all_obj)
        .with_relation(-cu.on, all_obj)
        .with_relation(-cu.ontop, all_obj)
    )

    greedy_stages["obj_ontop_obj"] = (
        secondary.with_relation(-side, all_obj)
        .with_relation(cu.ontop, all_obj)
        .with_relation(-cu.on, all_obj)
    )
    greedy_stages["obj_on_support"] = (
        secondary.with_relation(-side, all_obj)
        .with_relation(cu.on, all_obj)
        .with_relation(-cu.ontop, all_obj)
    )

    return greedy_stages


all_vars = [cu.variable_room, cu.variable_obj]


@gin.configurable
def compose_indoors(
    output_folder: Path,
    scene_seed: int,
    generation_hooks: IndoorGenerationHooks | None = None,
    layout_only: bool = False,
    layout_validation_mode: str = "none",
    layout_validation_max_attempts: int = 1,
    layout_minimum_area_m2: float = 0.0,
    layout_minimum_expressive_fraction: float = 0.0,
    layout_expressive_clearance_m: float = 1.25,
    layout_minimum_expressive_square_side_m: float = 0.0,
    progress_callback=None,
    **overrides,
):
    p = pipeline.RandomStageExecutor(
        scene_seed,
        output_folder,
        overrides,
        progress_callback=progress_callback,
    )

    logger.debug(overrides)

    def add_coarse_terrain():
        terrain = Terrain(
            scene_seed,
            task="coarse",
            on_the_fly_asset_folder=output_folder / "assets",
        )
        terrain_mesh = terrain.coarse_terrain()
        # placement.density.set_tag_dict(terrain.tag_dict)
        return terrain, terrain_mesh

    if layout_only:
        terrain, terrain_mesh = None, None
    else:
        terrain, terrain_mesh = p.run_stage(
            "terrain", add_coarse_terrain, use_chance=False, default=(None, None)
        )
        p.run_stage(
            "sky_lighting", lighting.sky_lighting.add_lighting, use_chance=False
        )

    consgraph = home_constraints.home_furniture_constraints()
    consgraph_rooms = home_constraints.home_room_constraints()
    constants = consgraph_rooms.constants

    stages = default_greedy_stages()
    checks.check_all(consgraph, stages, all_vars)

    stages, consgraph, limits = restrict_solving(stages, consgraph)

    if overrides.get("restrict_single_supported_roomtype", False):
        restrict_parent_rooms = {
            np.random.choice(
                [
                    # Only these roomtypes have constraints written in home_furniture_constraints.
                    # Others will be empty-ish besides maybe storage and plants
                    # TODO: add constraints to home_furniture_constraints for garages, offices, balconies, etc
                    t.Semantics.Bedroom,
                    t.Semantics.LivingRoom,
                    t.Semantics.Kitchen,
                    t.Semantics.Bathroom,
                    t.Semantics.DiningRoom,
                ]
            )
        }
        logger.info(f"Restricting to {restrict_parent_rooms}")
        apply_greedy_restriction(stages, restrict_parent_rooms, cu.variable_room)

    if layout_validation_mode not in {"none", "single", "multi"}:
        raise ValueError("layout_validation_mode must be none, single, or multi")
    if layout_validation_max_attempts < 1:
        raise ValueError("layout_validation_max_attempts must be positive")
    validate_layout = layout_validation_mode != "none" and generation_hooks is not None

    def solve_rooms():
        nonlocal accepted_layout, solver
        initial_objects = set(bpy.data.objects)
        for attempt in range(layout_validation_max_attempts):
            if attempt:
                butil.delete(
                    [obj for obj in bpy.data.objects if obj not in initial_objects]
                )
            candidate_solver = Solver(output_folder=output_folder)

            def report_room_annealing(completed, total):
                p._report_progress(
                    "annealing",
                    "solve_rooms",
                    completed=completed,
                    total=total,
                    attempt=attempt + 1,
                    attempts=layout_validation_max_attempts,
                )

            attempt_seed = int_hash((scene_seed, "layout-attempt", attempt))
            candidate_state = candidate_solver.solve_rooms(
                attempt_seed,
                consgraph_rooms,
                stages["rooms"],
                progress_callback=report_room_annealing,
            )
            candidate_assignments = list(
                greedy.iterate_assignments(
                    stages["on_floor_freestanding"],
                    candidate_state,
                    [cu.variable_room],
                    limits,
                )
            )
            candidate_room_ids = [
                assignment[cu.variable_room] for assignment in candidate_assignments
            ]
            candidate_rooms = [
                candidate_state.objs[room_id].obj for room_id in candidate_room_ids
            ]
            candidate_layout = IndoorRoomLayoutContext(
                output_folder=output_folder,
                scene_seed=attempt_seed,
                attempt=attempt,
                state=candidate_state,
                solver=candidate_solver,
                solved_rooms=candidate_rooms,
                solved_room_ids=candidate_room_ids,
                validation_mode=layout_validation_mode,
                minimum_area_m2=layout_minimum_area_m2,
                minimum_expressive_fraction=layout_minimum_expressive_fraction,
                expressive_clearance_m=layout_expressive_clearance_m,
                minimum_expressive_square_side_m=(
                    layout_minimum_expressive_square_side_m
                ),
            )
            accepted = not validate_layout or generation_hooks.accept_room_layout(
                candidate_layout
            )
            if accepted:
                accepted_layout = candidate_layout
                solver = candidate_solver
                return candidate_state
        raise ValueError(
            f"no acceptable room layout after {layout_validation_max_attempts} attempts"
        )

    accepted_layout: IndoorRoomLayoutContext | None = None
    solver: Solver | None = None
    state: state_def.State = p.run_stage("solve_rooms", solve_rooms, use_chance=False)
    if solver is None or accepted_layout is None:
        raise RuntimeError("room solver did not produce a layout")

    if generation_hooks is not None:
        p.run_stage(
            "after_room_layout",
            generation_hooks.after_room_layout,
            accepted_layout,
            use_chance=False,
            gc=False,
        )

    if layout_only:
        p.save_results(output_folder / "pipeline_coarse.csv")
        return accepted_layout

    def solve_stage_name(stage_name: str, group: str, **kwargs):
        assignment_total = sum(
            1
            for _ in greedy.iterate_assignments(
                stages[stage_name], state, all_vars, limits
            )
        )
        assignments = greedy.iterate_assignments(
            stages[stage_name], state, all_vars, limits
        )
        p._report_progress(
            "assignment",
            f"solve_{group}",
            assignment_stage=stage_name,
            completed=0,
            total=assignment_total,
        )
        for i, vars in enumerate(assignments):
            assignment_name = f"{stage_name}_{i}"

            def report_annealing(completed, total):
                p._report_progress(
                    "annealing",
                    f"solve_{group}",
                    assignment_stage=stage_name,
                    assignment=assignment_name,
                    assignment_completed=i,
                    assignment_total=assignment_total,
                    completed=completed,
                    total=total,
                )

            solver.solve_objects(
                consgraph,
                stages[stage_name],
                vars,
                n_steps=overrides[f"solve_steps_{group}"],
                desc=assignment_name,
                abort_unsatisfied=overrides.get(f"abort_unsatisfied_{group}", False),
                progress_callback=report_annealing,
                **kwargs,
            )
            p._report_progress(
                "assignment",
                f"solve_{group}",
                assignment_stage=stage_name,
                assignment=assignment_name,
                completed=i + 1,
                total=assignment_total,
            )

    def solve_large():
        solve_stage_name("on_floor_and_wall", "large")
        solve_stage_name("on_floor_freestanding", "large")

    p.run_stage("solve_large", solve_large, use_chance=False, default=state)

    solved_assignments = list(
        greedy.iterate_assignments(
            stages["on_floor_freestanding"], state, [cu.variable_room], limits
        )
    )
    solved_room_ids = [
        assignment[cu.variable_room] for assignment in solved_assignments
    ]
    solved_rooms = [
        state.objs[room_id].obj for room_id in solved_room_ids
    ]
    solved_bound_points = np.concatenate([butil.bounds(r) for r in solved_rooms])
    solved_bbox = (
        np.min(solved_bound_points, axis=0),
        np.max(solved_bound_points, axis=0),
    )

    house_bbox = np.concatenate(
        [
            butil.bounds(obj)
            for obj in solver.get_bpy_objects(r.Domain({t.Semantics.Room}))
        ]
    )
    house_bbox = (np.min(house_bbox, axis=0), np.max(house_bbox, axis=0))

    camera_rigs = placement.camera.spawn_camera_rigs()

    nonroom_objs = [
        o.obj for o in state.objs.values() if t.Semantics.Room not in o.tags
    ]
    room_objs = [o.obj for o in state.objs.values() if t.Semantics.Room in o.tags]
    scene_objs = solved_rooms + nonroom_objs

    def pose_cameras():
        scene_preprocessed = placement.camera.camera_selection_preprocessing(
            terrain=None, scene_objs=scene_objs
        )

        solved_floor_surface = butil.join_objects(
            [
                tagging.extract_tagged_faces(o, {t.Subpart.SupportSurface})
                for o in solved_rooms
            ]
        )

        poses = cam_traj.compute_poses(
            cam_rigs=camera_rigs,
            scene_preprocessed=scene_preprocessed,
            init_surfaces=solved_floor_surface,
            nonroom_objs=nonroom_objs,
        )

        butil.delete(solved_floor_surface)

        return poses, scene_preprocessed

    poses, scene_preprocessed = p.run_stage(
        "pose_cameras", pose_cameras, use_chance=False, default=(None, None)
    )

    def animate_cameras():
        cam_traj.animate_trajectories(
            cam_rigs=camera_rigs,
            base_views=poses,
            scene_preprocessed=scene_preprocessed,
            obj_groups=[room_objs, nonroom_objs],
        )

        frames_folder = output_folder.parent / "frames"
        animated_cams = [cam for cam in camera_rigs if cam.animation_data is not None]
        save_imu_tum_files(frames_folder / "imu_tum", animated_cams)

    p.run_stage(
        "animate_cameras", animate_cameras, use_chance=False, prereq="pose_cameras"
    )

    p.run_stage(
        "populate_intermediate_pholders",
        populate.populate_state_placeholders,
        solver.state,
        filter=t.Semantics.AssetPlaceholderForChildren,
        final=False,
        use_chance=False,
    )

    def solve_medium():
        solve_stage_name("on_wall", "medium")
        solve_stage_name("on_ceiling", "medium")
        solve_stage_name("side_obj", "medium")

    p.run_stage("solve_medium", solve_medium, use_chance=False, default=state)

    def solve_small():
        solve_stage_name("obj_ontop_obj", "small", addition_weight_scalar=3)
        solve_stage_name("obj_on_support", "small", restrict_moves=["addition"])

    p.run_stage("solve_small", solve_small, use_chance=False, default=state)

    solver.optim.save_stats(output_folder / "optim_records.csv")

    p.run_stage(
        "populate_assets", populate.populate_state_placeholders, state, use_chance=False
    )

    def place_floating():
        pholder_rooms = butil.get_collection("placeholders:room_meshes")
        pholder_cutters = butil.get_collection("placeholders:portal_cutters")
        pholder_objs = butil.get_collection("placeholders")

        obj_fac_names = load_txt_list(
            module_parent_path().parent
            / "tests"
            / "infinigen"
            / "assets"
            / "list_indoor_meshes.txt"
        )
        facs = [import_item(path) for path in obj_fac_names]

        placer = FloatingObjectPlacement(
            generators=facs,
            camera=camera_rigs[0].children[0],
            background_objs=list(pholder_cutters.objects) + list(pholder_rooms.objects),
            collision_objs=list(pholder_objs.objects),
        )

        placer.place_objs(
            num_objs=overrides.get("num_floating", 20),
            normalize=overrides.get("norm_floating_size", True),
            collision_placed=overrides.get("enable_collision_floating", False),
            collision_existing=overrides.get("enable_collision_solved", False),
        )

    p.run_stage("floating_objs", place_floating, use_chance=False, default=state)

    door_filter = r.Domain({t.Semantics.Door}, [(cl.AnyRelation(), stages["rooms"])])
    window_filter = r.Domain(
        {t.Semantics.Window}, [(cl.AnyRelation(), stages["rooms"])]
    )
    p.run_stage(
        "room_doors",
        lambda: room_dec.populate_doors(solver.get_bpy_objects(door_filter), constants),
        use_chance=False,
    )
    p.run_stage(
        "room_windows",
        lambda: room_dec.populate_windows(
            solver.get_bpy_objects(window_filter), constants, state
        ),
        use_chance=False,
    )

    room_meshes = solver.get_bpy_objects(r.Domain({t.Semantics.Room}))
    p.run_stage(
        "room_stairs",
        lambda: room_dec.room_stairs(constants, state, room_meshes),
        use_chance=False,
    )
    p.run_stage(
        "skirting_floor",
        lambda: make_skirting_board(constants, room_meshes, t.Subpart.SupportSurface),
    )
    p.run_stage(
        "skirting_ceiling",
        lambda: make_skirting_board(constants, room_meshes, t.Subpart.Ceiling),
    )

    rooms_meshed = butil.get_collection("placeholders:room_meshes")

    if overrides.get("enable_ocmesh_room", False):
        rooms_ocmeshed = []
        cameras = [cam for camera_rig in camera_rigs for cam in camera_rig.children]
        for room_meshed in rooms_meshed.objects:
            room_ocmeshed = ocmesher_utils.run_ocmesher(room_meshed, cameras)
            rooms_ocmeshed.append(room_ocmeshed)

        butil.group_in_collection(rooms_ocmeshed, "placeholders:room_ocmeshes")
        rooms_meshed = butil.get_collection("placeholders:room_ocmeshes")
        for mesh in rooms_meshed.objects:
            convert_shader_displacement(mesh)

    rooms_split = room_dec.split_rooms(list(rooms_meshed.objects))

    p.run_stage(
        "room_pillars",
        room_dec.room_pillars,
        rooms_split["wall"].objects,
        constants,
    )

    p.run_stage(
        "room_walls",
        room_dec.room_walls,
        rooms_split["wall"].objects,
        constants,
        use_chance=False,
    )
    p.run_stage(
        "room_floors",
        room_dec.room_floors,
        rooms_split["floor"].objects,
        use_chance=False,
    )
    p.run_stage(
        "room_ceilings",
        room_dec.room_ceilings,
        rooms_split["ceiling"].objects,
        use_chance=False,
    )

    if generation_hooks is not None:
        context = IndoorGenerationContext(
            output_folder=output_folder,
            scene_seed=scene_seed,
            state=state,
            solver=solver,
            terrain=terrain,
            terrain_mesh=terrain_mesh,
            camera_rigs=camera_rigs,
            solved_rooms=solved_rooms,
            solved_room_ids=solved_room_ids,
            room_objects=room_objs,
            nonroom_objects=nonroom_objs,
            rooms_split=rooms_split,
        )
        p.run_stage(
            "after_population",
            generation_hooks.after_population,
            context,
            use_chance=False,
            gc=False,
        )

    # state.print()
    state.to_json(output_folder / "solve_state.json")

    def turn_off_lights():
        for o in bpy.data.objects:
            if o.type == "LIGHT" and not o.data.cycles.is_portal:
                print(f"Deleting {o.name}")
                butil.delete(o)

    p.run_stage("lights_off", turn_off_lights)

    def invisible_room_ceilings():
        invisible_to_camera = InvisibleToCamera()
        rooms_split["exterior"].hide_viewport = True
        rooms_split["exterior"].hide_render = True
        invisible_to_camera.apply(list(rooms_split["ceiling"].objects))
        invisible_to_camera.apply(
            [o for o in bpy.data.objects if "CeilingLight" in o.name]
        )

    p.run_stage("invisible_room_ceilings", invisible_room_ceilings, use_chance=False)

    p.run_stage(
        "overhead_cam",
        place_cam_overhead,
        cam=camera_rigs[0],
        bbox=solved_bbox,
        use_chance=False,
    )

    p.run_stage(
        "hide_other_rooms",
        hide_other_rooms,
        state,
        rooms_split,
        keep_rooms=[r.name for r in solved_rooms],
        use_chance=False,
    )

    height = p.run_stage(
        "nature_backdrop",
        create_outdoor_backdrop,
        terrain,
        house_bbox=house_bbox,
        cameras=[rig.children[0] for rig in camera_rigs],
        p=p,
        params=overrides,
        use_chance=False,
        prereq="terrain",
        default=0,
    )

    if overrides.get("topview", False):
        rooms_split["exterior"].hide_viewport = True
        rooms_split["ceiling"].hide_viewport = True
        rooms_split["exterior"].hide_render = True
        rooms_split["ceiling"].hide_render = True
        for group in ["wall", "floor"]:
            for wall in rooms_split[group].objects:
                for mat in wall.data.materials:
                    for n in mat.node_tree.nodes:
                        if n.type == "BSDF_PRINCIPLED":
                            n.inputs["Alpha"].default_value = overrides.get(
                                "alpha_walls", 1.0
                            )
        bbox = np.concatenate(
            [
                read_co(r) + np.array(r.location)[np.newaxis, :]
                for r in rooms_meshed.objects
            ]
        )
        camera = camera_rigs[0].children[0]
        camera_rigs[0].location = 0, 0, 0
        camera_rigs[0].rotation_euler = 0, 0, 0
        bpy.context.scene.camera = camera
        rot_x = np.deg2rad(overrides.get("topview_rot_x", 0))
        rot_z = np.deg2rad(overrides.get("topview_rot_z", 0))
        camera.rotation_euler = rot_x, 0, rot_z
        cam_x = (np.amax(bbox[:, 0]) + np.amin(bbox[:, 0])) / 2
        cam_y = (np.amax(bbox[:, 1]) + np.amin(bbox[:, 1])) / 2
        for cam_dist in np.exp(np.linspace(1.0, 5.0, 500)):
            camera.location = (
                cam_x + cam_dist * np.sin(rot_x) * np.sin(rot_z),
                cam_y - cam_dist * np.sin(rot_x) * np.cos(rot_z),
                cam_dist * np.cos(rot_x),
            )
            bpy.context.view_layer.update()
            inview = cam_util.points_inview(bbox, camera)
            if inview.all():
                for area in bpy.context.screen.areas:
                    if area.type == "VIEW_3D":
                        area.spaces.active.region_3d.view_perspective = "CAMERA"
                        break
                break

    p.save_results(output_folder / "pipeline_coarse.csv")

    return {
        "height_offset": height,
        "whole_bbox": house_bbox,
    }


def main(args):
    scene_seed = init.apply_scene_seed(args.seed)
    init.apply_gin_configs(
        configs=["base_indoors.gin"] + args.configs,
        overrides=args.overrides,
        config_folders=[
            "infinigen_examples/configs_indoor",
            "infinigen_examples/configs_nature",
        ],
    )

    execute_tasks.main(
        compose_scene_func=compose_indoors,
        populate_scene_func=None,
        input_folder=args.input_folder,
        output_folder=args.output_folder,
        task=args.task,
        task_uniqname=args.task_uniqname,
        scene_seed=scene_seed,
    )


def get_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_folder", type=Path)
    parser.add_argument("--input_folder", type=Path, default=None)
    parser.add_argument(
        "-s", "--seed", default=None, help="The seed used to generate the scene"
    )
    parser.add_argument(
        "-t",
        "--task",
        nargs="+",
        default=["coarse"],
        choices=[
            "coarse",
            "populate",
            "fine_terrain",
            "ground_truth",
            "render",
            "mesh_save",
            "export",
        ],
    )
    parser.add_argument(
        "-g",
        "--configs",
        nargs="+",
        default=["base"],
        help="Set of config files for gin (separated by spaces) "
        "e.g. --gin_config file1 file2 (exclude .gin from path)",
    )
    parser.add_argument(
        "-p",
        "--overrides",
        nargs="+",
        default=[],
        help="Parameter settings that override config defaults "
        "e.g. --gin_param module_1.a=2 module_2.b=3",
    )
    parser.add_argument("--task_uniqname", type=str, default=None)
    parser.add_argument("-d", "--debug", type=str, nargs="*", default=None)
    return parser


if __name__ == "__main__":
    parser = get_parser()

    args = init.parse_args_blender(parser)

    logging.getLogger("infinigen").setLevel(logging.INFO)
    logging.getLogger("infinigen.core.nodes.node_wrangler").setLevel(logging.CRITICAL)

    if args.debug is not None:
        for name in logging.root.manager.loggerDict:
            if not name.startswith("infinigen"):
                continue
            if len(args.debug) == 0 or any(name.endswith(x) for x in args.debug):
                logging.getLogger(name).setLevel(logging.DEBUG)

    main(args)
