"""The published packet-level tables follow from the stored results of the single Simu5G runs (data/simulations)."""
import json
import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
RUNS, REP = ROOT / "data" / "simulations", ROOT / "reports" / "unified"
read = lambda p: json.loads(p.read_text(encoding="utf-8"))


def same(a, b):
    """Equal, but for the last binary digit, in which exp and log differ between operating systems."""
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return isinstance(b, list) and len(a) == len(b) and all(map(same, a, b))
    if isinstance(a, float) and isinstance(b, float):
        return math.isclose(a, b, rel_tol=1e-12, abs_tol=0)
    return a == b


def test_comparison_is_strict():
    assert same({"a": [1.0, None, 2]}, {"a": [1.0 + 2e-16, None, 2]})
    assert not same([1.0], [1.0 + 1e-9]) and not same([1.0, 2.0], [1.0]) and not same({"a": 1}, {"b": 1}) and not same(None, 0.0)


@pytest.mark.parametrize("net, runs", [("base", 750), ("burst", 750), ("maxci", 750), ("slot", 822)])
def test_surface_is_rebuilt_from_the_runs(net, runs, tmp_path, monkeypatch):
    from unified import other_networks as on
    from unified import packet_surface as ps
    path = RUNS / f"surface_{net}.jsonl"
    assert len(path.read_text(encoding="utf-8").splitlines()) == runs
    if net == "base":
        published = read(REP / "packet_surface.json")
        monkeypatch.setattr(ps, "SURFACE", tmp_path / "s.json")
        ps.build(path)
        assert same(read(tmp_path / "s.json"), published)
    else:
        published = (REP / f"packet_surface_{net}.json").read_bytes()
        keep = {k: getattr(ps, k) for k in ("SURFACE", "RATE_RB", "RHOS", "RBS", "CLASSES", "N_RB") if hasattr(ps, k)}
        try:
            on.build(net, path)
            assert same(json.loads(published), read(REP / f"packet_surface_{net}.json"))
        finally:
            (REP / f"packet_surface_{net}.json").write_bytes(published)
            for k, v in keep.items():
                setattr(ps, k, v)


@pytest.mark.parametrize("part, name", [("random", "surface_check.json"), ("edge", "surface_check_edge.json")])
def test_check_of_the_table_is_rebuilt_from_the_runs(part, name):
    from unified import surface_check as sc
    published = (REP / name).read_bytes()
    try:
        (sc.build if part == "random" else sc.build_edge)(RUNS / f"check_{part}.jsonl")
        assert same(json.loads(published), read(REP / name))
    finally:
        (REP / name).write_bytes(published)
