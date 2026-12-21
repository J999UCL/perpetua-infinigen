from infinigen.terrain.elements import landtiles


def test_generate_landtile_assets_uses_configured_workers(monkeypatch):
    recorded = {}
    tasks = (("first",), ("second",), ("third",))

    class Pool:
        def __init__(self, processes):
            recorded["processes"] = processes

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def map(self, function, items):
            recorded["function"] = function
            recorded["items"] = tuple(items)

    class Context:
        def Pool(self, processes):
            return Pool(processes)

    class Multiprocessing:
        @staticmethod
        def get_context(method):
            recorded["method"] = method
            return Context()

    monkeypatch.setattr(landtiles, "multiprocessing", Multiprocessing, raising=False)

    landtiles._generate_landtile_assets(tasks, asset_workers=2)

    assert recorded == {
        "method": "fork",
        "processes": 2,
        "function": landtiles._create_landtile_asset,
        "items": tasks,
    }
