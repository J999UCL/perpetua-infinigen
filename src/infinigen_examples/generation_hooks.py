# Copyright (C) 2026, Infinigen contributors.
# This source code is licensed under the BSD 3-Clause license found in the LICENSE file in the root directory
# of this source tree.

"""Optional post-generation hooks for indoor scene consumers."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence


@dataclass(frozen=True)
class IndoorRoomLayoutContext:
    """Room shells and cutters available before furniture solving."""

    output_folder: Path
    scene_seed: int
    attempt: int
    state: Any
    solver: Any
    solved_rooms: Sequence[Any]
    solved_room_ids: Sequence[str]
    validation_mode: str
    minimum_area_m2: float
    minimum_expressive_fraction: float
    expressive_clearance_m: float
    minimum_expressive_square_side_m: float


@dataclass(frozen=True)
class IndoorGenerationContext:
    """Completed indoor solve state exposed before final serialization."""

    output_folder: Path
    scene_seed: int
    state: Any
    solver: Any
    terrain: Any
    terrain_mesh: Any
    camera_rigs: Sequence[Any]
    solved_rooms: Sequence[Any]
    solved_room_ids: Sequence[str]
    room_objects: Sequence[Any]
    nonroom_objects: Sequence[Any]
    rooms_split: Mapping[str, Any]


class IndoorGenerationHooks:
    """No-op lifecycle hooks for ``compose_indoors``."""

    def accept_room_layout(self, context: IndoorRoomLayoutContext) -> bool:
        return True

    def after_room_layout(self, context: IndoorRoomLayoutContext) -> None:
        return None

    def after_population(self, context: IndoorGenerationContext) -> None:
        return None


@dataclass(frozen=True)
class NatureTerrainResult:
    """Optional terrain and camera-rig updates after coarse terrain generation."""

    terrain_mesh: Any
    camera_rigs: Sequence[Any] | None = None


class NatureGenerationHooks:
    """No-op lifecycle hooks for ``compose_nature``."""

    def after_terrain(self, terrain: Any, terrain_mesh: Any) -> NatureTerrainResult:
        return NatureTerrainResult(terrain_mesh=terrain_mesh)

    def filter_placement(self, stage: str, selection: Any) -> Any:
        return selection

    def after_coarse_population(
        self,
        terrain: Any,
        terrain_mesh: Any,
        camera_rigs: Sequence[Any],
    ) -> None:
        return None


__all__ = [
    "IndoorGenerationContext",
    "IndoorGenerationHooks",
    "IndoorRoomLayoutContext",
    "NatureGenerationHooks",
    "NatureTerrainResult",
]
