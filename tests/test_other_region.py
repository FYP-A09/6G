"""The second-region code: the grid is read back from its polygons, files are fetched, checked and put into the right place."""
import gzip
import hashlib
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "src" / "data")]
from unified import other_region as reg  # noqa: E402


def grid_file(path, rows, cols, missing=(), angle=0.02):
    """A slightly rotated grid in degrees whose rows run south to north, as in the published files; ids count every position."""
    rot = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    feats = []
    for r in range(rows):
        for c in range(cols):
            if (r, c) in missing:
                continue
            sq = (np.array([(c, r), (c + 1, r), (c + 1, r + 1), (c, r + 1), (c, r)], float) * [0.0128, 0.0090]) @ rot.T + [10.5, 45.7]
            feats.append({"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [sq.round(12).tolist()]}, "properties": {"cellId": r * cols + c + 1}})
    path.write_text(json.dumps({"type": "FeatureCollection", "features": feats}), encoding="utf-8")


def test_lattice_with_holes_and_an_island(tmp_path):
    missing = {(0, 0), (4, 7), (5, 7), (11, 3)} | {(r, 15) for r in range(20)}              # column 15 cuts the last two columns off
    grid_file(tmp_path / "g.geojson", 20, 18, missing)
    ids, rc = reg.lattice(tmp_path / "g.geojson")
    want = [(r, c) for r in range(20) for c in range(15) if (r, c) not in missing]
    assert ids.tolist() == [r * 18 + c + 1 for r, c in want]
    assert rc.tolist() == [list(p) for p in want]
    nb = reg.neighbours(rc)
    assert {tuple(rc[j]) for j in nb[want.index((4, 6))]} == {(4, 5), (3, 6), (5, 6)}       # (4, 7) does not exist


def test_lattice_of_milan_is_the_known_one(tmp_path):
    from unified.data import grid_neighbours
    grid_file(tmp_path / "g.geojson", 100, 100, angle=0.005)
    ids, rc = reg.lattice(tmp_path / "g.geojson")
    assert ids.tolist() == list(range(1, 10001))
    assert [sorted(n) for n in reg.neighbours(rc)] == [sorted(n) for n in grid_neighbours(ids.tolist())]


def test_busiest_blocks_are_complete_and_disjoint():
    rng = np.random.default_rng(0)
    rc = np.array([(r, c) for r in range(60) for c in range(50) if (r, c) != (7, 7)])
    load, blocked = rng.random(len(rc)), (rc < 5).all(axis=1)
    T = reg.busiest(rc, load, blocked)
    assert T.shape == (32, 25) and len(set(T.ravel().tolist())) == 800
    assert not blocked[T].any()
    assert (np.diff(load[T].mean(axis=1)) <= 0).all()
    for b in T:
        assert (rc[b] // 5 == rc[b[0]] // 5).all() and rc[b[0]].tolist() != [5, 5]


@pytest.fixture
def server(tmp_path, monkeypatch):
    """A stand-in for the data server with a small province and three days of traffic."""
    grid_file(tmp_path / "grid.json", 6, 7, {(2, 2)})
    rng, blobs, truth = np.random.default_rng(1), {}, np.zeros((3 * reg.DAY, 41, 3), np.float32)
    ids = [r * 7 + c + 1 for r in range(6) for c in range(7) if (r, c) != (2, 2)]
    blobs[1] = ("trentino-grid.geojson", (tmp_path / "grid.json").read_bytes())
    start = 1383260400000                                                                    # 1 November 2013, 00:00 in Milan
    for d in range(3):
        rows = []
        for t in range(reg.DAY):
            for i, q in enumerate(ids):
                if rng.random() < 0.2:
                    continue                                                                 # a silent interval has no row
                v = rng.integers(1, 100, 5) / 8
                truth[d * reg.DAY + t, i] = (v[4], v[2] + v[3], v[0] + v[1])
                for country, part in ((39, 0.75), (0, 0.25)):
                    rows.append("\t".join([str(q), str(start + (d * reg.DAY + t) * 600_000), str(country)] + [repr(float(x * part)) for x in v]))
        blobs[2 + d] = (f"sms-call-internet-tn-2013-11-0{d + 1}.txt", "\n".join(rows).encode())
    hits = []

    class H(BaseHTTPRequestHandler):
        def do_GET(self):
            hits.append(self.path)
            if "/api/datasets/" in self.path:
                part = [k for k in blobs if (k == 1) == ("FZRVSX" in self.path)]
                body = json.dumps({"data": {"latestVersion": {"files": [{"dataFile": {"id": k, "filename": blobs[k][0], "filesize": len(blobs[k][1]),
                                                                                      "md5": hashlib.md5(blobs[k][1]).hexdigest()}} for k in part]}}}).encode()
            else:
                body = blobs[int(self.path.rsplit("/", 1)[1])][1]
            self.send_response(200); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)

        def log_message(self, *a):
            pass
    s = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    monkeypatch.setattr(reg, "SERVER", f"http://127.0.0.1:{s.server_port}")
    monkeypatch.setattr(reg, "RAW", tmp_path / "raw")
    monkeypatch.setattr(reg, "GRID_FILE", tmp_path / "raw" / "trentino-grid.geojson")
    monkeypatch.setattr(reg, "ACTIVITY", tmp_path / "out" / "grid.npy")
    monkeypatch.setattr(reg, "DAYS", 3)
    yield blobs, truth, hits
    s.shutdown()


def test_fetch_builds_the_activity_and_resumes(server):
    blobs, truth, hits = server
    reg.fetch()
    np.testing.assert_allclose(np.load(reg.ACTIVITY), truth, rtol=1e-6)
    assert gzip.decompress((reg.RAW / (blobs[3][0] + ".gz")).read_bytes()) == blobs[3][1]     # the original file is kept
    n = len([h for h in hits if "datafile" in h])
    reg.fetch()
    assert len([h for h in hits if "datafile" in h]) == n                                      # nothing is downloaded twice


def test_a_damaged_file_is_refused(server):
    blobs, _, _ = server
    entry = {**reg.listing(reg.DATASETS["traffic"])[0], "md5": "0" * 32}
    reg.RAW.mkdir()
    with pytest.raises(OSError):
        reg.download(entry, reg.RAW / "x.gz")
    assert not list(reg.RAW.iterdir())
