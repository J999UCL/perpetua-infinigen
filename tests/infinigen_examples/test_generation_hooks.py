import ast
import inspect
from pathlib import Path

import infinigen_examples.generation_hooks as generation_hooks
from infinigen_examples.generation_hooks import (
    IndoorGenerationContext,
    IndoorGenerationHooks,
    IndoorRoomLayoutContext,
)

_REPO_ROOT = Path(__file__).parents[2]
_GENERATE_NATURE = _REPO_ROOT / "src/infinigen_examples/generate_nature.py"
_NATURE_TREE = ast.parse(_GENERATE_NATURE.read_text(encoding="utf-8"))
_COMPOSE_NATURE = next(
    node
    for node in _NATURE_TREE.body
    if isinstance(node, ast.FunctionDef) and node.name == "compose_nature"
)


def _nested_function(name):
    matches = [
        node
        for node in _COMPOSE_NATURE.body
        if isinstance(node, ast.FunctionDef) and node.name == name
    ]
    assert len(matches) == 1, f"compose_nature must define {name} exactly once"
    return matches[0]


def _qualified_name(node):
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        prefix = _qualified_name(node.value)
        return f"{prefix}.{node.attr}" if prefix else node.attr
    return None


def _calls(root, qualified_name):
    return [
        node
        for node in ast.walk(root)
        if isinstance(node, ast.Call) and _qualified_name(node.func) == qualified_name
    ]


def _is_not_none(test, name):
    return (
        isinstance(test, ast.Compare)
        and isinstance(test.left, ast.Name)
        and test.left.id == name
        and len(test.ops) == 1
        and isinstance(test.ops[0], ast.IsNot)
        and len(test.comparators) == 1
        and isinstance(test.comparators[0], ast.Constant)
        and test.comparators[0].value is None
    )


def _parents(root):
    return {
        child: parent
        for parent in ast.walk(root)
        for child in ast.iter_child_nodes(parent)
    }


def _is_guarded_by_not_none(node, name, parents):
    child = node
    while child in parents:
        parent = parents[child]
        if (
            isinstance(parent, ast.If)
            and _is_not_none(parent.test, name)
            and child in parent.body
        ):
            return True
        child = parent
    return False


def _run_stage_call(stage):
    matches = [
        call
        for call in _calls(_COMPOSE_NATURE, "p.run_stage")
        if call.args
        and isinstance(call.args[0], ast.Constant)
        and call.args[0].value == stage
    ]
    assert len(matches) == 1, f"compose_nature must run the {stage} stage exactly once"
    return matches[0]


def _external_camera_guard(function_name):
    function = _nested_function(function_name)
    assert isinstance(function.body[0], ast.If)
    guard = function.body[0]
    assert _is_not_none(guard.test, "external_camera_rigs")
    assert len(guard.body) == 1
    assert isinstance(guard.body[0], ast.Return)
    return guard.body[0]


def _stage_label(call):
    keyword = next((kw for kw in call.keywords if kw.arg == "stage"), None)
    candidate = keyword.value if keyword is not None else (call.args or [None])[0]
    return candidate.value if isinstance(candidate, ast.Constant) else None


def _call_argument(call, name, position):
    keyword = next((kw for kw in call.keywords if kw.arg == name), None)
    if keyword is not None:
        return keyword.value
    return call.args[position] if len(call.args) > position else None


def test_indoor_generation_hook_is_noop():
    context = IndoorGenerationContext(
        output_folder=Path("output"),
        scene_seed=1,
        state=object(),
        solver=object(),
        terrain=object(),
        terrain_mesh=object(),
        camera_rigs=(),
        solved_rooms=(object(),),
        solved_room_ids=("living-room_0/0",),
        room_objects=(),
        nonroom_objects=(),
        rooms_split={},
    )

    assert context.solved_room_ids == ("living-room_0/0",)
    assert len(context.solved_rooms) == 1
    assert IndoorGenerationHooks().after_population(context) is None


def test_indoor_room_layout_hook_accepts_by_default():
    context = IndoorRoomLayoutContext(
        output_folder=Path("output"),
        scene_seed=1,
        attempt=0,
        state=object(),
        solver=object(),
        solved_rooms=(object(),),
        solved_room_ids=("kitchen_0/0",),
        validation_mode="multi",
        minimum_area_m2=40.0,
        minimum_expressive_fraction=0.2,
        expressive_clearance_m=1.25,
        minimum_expressive_square_side_m=0.0,
    )

    assert context.solved_room_ids == ("kitchen_0/0",)
    assert len(context.solved_rooms) == 1
    assert IndoorGenerationHooks().accept_room_layout(context)
    assert IndoorGenerationHooks().after_room_layout(context) is None


def test_nature_generation_hooks_are_exported_and_noop_by_default():
    assert {
        "IndoorGenerationContext",
        "IndoorGenerationHooks",
        "IndoorRoomLayoutContext",
        "NatureGenerationHooks",
        "NatureTerrainResult",
    } <= set(generation_hooks.__all__)

    terrain = object()
    terrain_mesh = object()
    selection = object()
    hooks = generation_hooks.NatureGenerationHooks()

    placement_signature = inspect.signature(hooks.filter_placement)
    assert list(placement_signature.parameters) == ["stage", "selection"]
    assert placement_signature.parameters["stage"].annotation is str

    result = hooks.after_terrain(terrain, terrain_mesh)

    assert result == generation_hooks.NatureTerrainResult(terrain_mesh=terrain_mesh)
    assert result.terrain_mesh is terrain_mesh
    assert result.camera_rigs is None
    assert hooks.filter_placement("trees", selection) is selection
    assert hooks.after_coarse_population(terrain, terrain_mesh, ()) is None


def test_compose_nature_exposes_opt_in_generation_hooks_parameter():
    positional = _COMPOSE_NATURE.args.posonlyargs + _COMPOSE_NATURE.args.args
    defaults = {
        argument.arg: default
        for argument, default in zip(
            positional[-len(_COMPOSE_NATURE.args.defaults) :],
            _COMPOSE_NATURE.args.defaults,
        )
    }

    assert "generation_hooks" in [argument.arg for argument in positional]
    assert isinstance(defaults["generation_hooks"], ast.Constant)
    assert defaults["generation_hooks"].value is None


def test_nature_hook_callbacks_are_strictly_opt_in():
    parents = _parents(_COMPOSE_NATURE)
    callbacks = [
        node
        for node in ast.walk(_COMPOSE_NATURE)
        if isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Name)
        and node.value.id == "generation_hooks"
        and node.attr
        in {"after_terrain", "filter_placement", "after_coarse_population"}
    ]

    assert {callback.attr for callback in callbacks} == {
        "after_terrain",
        "filter_placement",
        "after_coarse_population",
    }
    assert all(
        _is_guarded_by_not_none(callback, "generation_hooks", parents)
        for callback in callbacks
    )


def test_after_terrain_result_is_validated_and_applied():
    assignment = next(
        node
        for node in ast.walk(_COMPOSE_NATURE)
        if isinstance(node, ast.Assign)
        and isinstance(node.value, ast.Call)
        and _qualified_name(node.value.func) == "generation_hooks.after_terrain"
    )
    assert len(assignment.targets) == 1
    assert isinstance(assignment.targets[0], ast.Name)
    result_name = assignment.targets[0].id

    validation = next(
        node
        for node in ast.walk(_COMPOSE_NATURE)
        if isinstance(node, ast.If)
        and result_name in ast.unparse(node.test)
        and "NatureTerrainResult" in ast.unparse(node.test)
    )
    assert any(
        isinstance(node, ast.Raise)
        and isinstance(node.exc, ast.Call)
        and _qualified_name(node.exc.func) == "TypeError"
        for node in ast.walk(validation)
    )

    replacement = next(
        node
        for node in ast.walk(_COMPOSE_NATURE)
        if isinstance(node, ast.Assign)
        and len(node.targets) == 1
        and isinstance(node.targets[0], ast.Name)
        and node.targets[0].id == "terrain_mesh"
        and isinstance(node.value, ast.Attribute)
        and isinstance(node.value.value, ast.Name)
        and node.value.value.id == result_name
        and node.value.attr == "terrain_mesh"
    )
    bvh_setup = _calls(
        _COMPOSE_NATURE, "mathutils.bvhtree.BVHTree.FromObject"
    )[0]
    assert validation.lineno < replacement.lineno < bvh_setup.lineno


def test_after_terrain_rejects_empty_external_camera_rigs():
    result_camera_guard = next(
        node
        for node in ast.walk(_COMPOSE_NATURE)
        if isinstance(node, ast.If)
        and "camera_rigs" in ast.unparse(node.test)
        and any(
            isinstance(child, ast.Assign)
            and any(
                isinstance(target, ast.Name)
                and target.id == "external_camera_rigs"
                for target in child.targets
            )
            for child in node.body
        )
    )
    empty_check = next(
        node
        for node in ast.walk(result_camera_guard)
        if isinstance(node, ast.If)
        and isinstance(node.test, ast.UnaryOp)
        and isinstance(node.test.op, ast.Not)
        and isinstance(node.test.operand, ast.Name)
        and node.test.operand.id == "external_camera_rigs"
    )

    assert any(
        isinstance(node, ast.Raise)
        and isinstance(node.exc, ast.Call)
        and _qualified_name(node.exc.func) == "ValueError"
        for node in ast.walk(empty_check)
    )


def test_external_camera_rigs_bypass_stock_camera_setup():
    preprocess_return = _external_camera_guard("camera_preprocess")
    assert isinstance(preprocess_return.value, ast.Tuple)
    assert len(preprocess_return.value.elts) == 2
    assert isinstance(preprocess_return.value.elts[1], ast.Constant)
    assert preprocess_return.value.elts[1].value is None
    returned_names = {
        node.id
        for node in ast.walk(preprocess_return)
        if isinstance(node, ast.Name)
    }
    assert "external_camera_rigs" in returned_names
    assert _calls(_nested_function("camera_preprocess"), "cam_util.spawn_camera_rigs")
    assert _calls(
        _nested_function("camera_preprocess"),
        "cam_util.camera_selection_preprocessing",
    )

    pose_return = _external_camera_guard("pose_cameras")
    assert isinstance(pose_return.value, ast.Constant)
    assert pose_return.value.value is None
    assert _calls(_nested_function("pose_cameras"), "cam_traj.compute_poses")

    animation_return = _external_camera_guard("animate_cameras")
    assert isinstance(animation_return.value, ast.Constant)
    assert animation_return.value.value is None
    assert _calls(
        _nested_function("animate_cameras"),
        "cam_traj.animate_trajectories",
    )

    camera_stage = _run_stage_call("camera_preprocess")
    assignment = next(
        node
        for node in _COMPOSE_NATURE.body
        if isinstance(node, ast.Assign) and node.value is camera_stage
    )
    assert isinstance(assignment.targets[0], (ast.List, ast.Tuple))
    assert [
        element.id
        for element in assignment.targets[0].elts
        if isinstance(element, ast.Name)
    ] == ["camera_rigs", "scene_preprocessed"]


def test_every_hooked_placement_mask_has_a_literal_stage():
    helper = _nested_function("terrain_placement_mask")
    helper_nodes = set(ast.walk(helper))

    assert len(_calls(helper, "density.placement_mask")) == 1
    assert not [
        call
        for call in _calls(_COMPOSE_NATURE, "density.placement_mask")
        if call not in helper_nodes
    ]

    filter_calls = _calls(helper, "generation_hooks.filter_placement")
    assert len(filter_calls) == 1
    stage_argument = _call_argument(filter_calls[0], "stage", 0)
    selection_argument = _call_argument(filter_calls[0], "selection", 1)
    assert isinstance(stage_argument, ast.Name)
    assert stage_argument.id == "stage"
    assert isinstance(selection_argument, ast.Name)
    assert selection_argument.id == "selection"
    assert isinstance(helper.body[-1], ast.Return)
    assert isinstance(helper.body[-1].value, ast.Name)
    assert helper.body[-1].value.id == "selection"

    placement_calls = _calls(_COMPOSE_NATURE, "terrain_placement_mask")
    labels = [_stage_label(call) for call in placement_calls]
    assert all(isinstance(label, str) and label for label in labels)
    assert {
        "trees",
        "bushes",
        "boulders",
        "glowing_rocks",
        "kelp",
        "cactus",
        "ground_creatures",
        "fish_school",
        "bug_swarm",
        "rocks",
        "ground_leaves",
        "ground_twigs",
        "chopped_trees",
        "grass",
        "monocots",
        "ferns",
        "flowers",
        "corals",
        "mushroom",
        "seaweed",
        "urchin",
        "jellyfish",
        "seashells",
        "pinecone",
        "pine_needle",
        "decorative_plants",
    } <= set(labels)


def test_after_coarse_population_observes_final_coarse_state_and_camera_rigs():
    callback_stage = _run_stage_call("after_coarse_population")

    assert _qualified_name(
        callback_stage.args[1]
    ) == "generation_hooks.after_coarse_population"
    assert [
        argument.id
        for argument in callback_stage.args[2:5]
        if isinstance(argument, ast.Name)
    ] == ["terrain", "terrain_mesh", "camera_rigs"]
    assert callback_stage.lineno > _run_stage_call("simulated_river").lineno
    assert callback_stage.lineno > _run_stage_call("tilted_river").lineno

    save_results = _calls(_COMPOSE_NATURE, "p.save_results")
    assert len(save_results) == 1
    assert callback_stage.lineno < save_results[0].lineno
