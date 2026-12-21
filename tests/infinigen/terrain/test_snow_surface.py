from infinigen.terrain import core


def test_default_snow_surface_is_empty_without_optional_gpl_material(monkeypatch):
    monkeypatch.setattr(core, "snow_materials", None)

    assert core._default_snow_surface() == []
