import numpy as np

from infinigen.core.constraints.constraint_language.constants import RoomConstants


def test_default_doors_have_actor_traversable_widths():
    constants = RoomConstants.__new__(RoomConstants)
    constants.segment_margin = 2.0

    np.random.seed(0)
    samples = [constants.door_params() for _ in range(32)]

    assert all(1.4 <= values["door_width"] <= 1.6 for values in samples)
    assert all(values["door_margin"] > 0.0 for values in samples)
