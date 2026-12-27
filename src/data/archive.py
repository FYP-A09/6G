"""Archive of everything that git ignores but the results depend on: checkpoints, forecasts, caches, the Milan grid.

    python src/data/archive.py make   [folder]   # zips data/processed and the local exports; writes data/MANIFEST.json
    python src/data/archive.py add    [folder]   # packs only files that are not in the manifest yet into one more zip; earlier zips stay as they are
    python src/data/archive.py verify [folder]   # checks the files in place, or those inside the archives of a folder

The manifest (path, bytes, SHA-256 of every file) is kept in the repository, so a copy on any disk can be checked later.
"""
import hashlib
import json
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "data" / "MANIFEST.json"
DEFAULT = ROOT / "exports" / "archive_2026-12-27"
PARTS = {"grid": ["data/processed/unified_twin_local"],
         "packet_runs": ["data/processed/unified/change_alarm", "data/processed/unified/self_correcting", "data/processed/unified/full_verdict"],
         "models_and_caches": ["data/processed/unified", "data/processed/simu5g_validation", "data/processed/neversnet5g_graphs", "data/raw/neversnet5g"]}


def files():
    """{part: files}; a file belongs to the first part that covers it."""
    out, seen = {}, set()
    for part, folders in PARTS.items():
        fs = sorted(f for d in folders for f in (ROOT / d).rglob("*") if f.is_file() and "__pycache__" not in f.parts and f not in seen)
        seen.update(fs)
        out[part] = fs
    return out


def digest(stream):
    h = hashlib.sha256()
    for block in iter(lambda: stream.read(1 << 22), b""):
        h.update(block)
    return h.hexdigest()


def sha(path):
    with open(path, "rb") as f:
        return digest(f)


def make(folder):
    folder.mkdir(parents=True, exist_ok=True)
    entries = {}
    with ThreadPoolExecutor(4) as pool:
        for part, fs in files().items():
            entries[part] = {f.relative_to(ROOT).as_posix(): {"bytes": f.stat().st_size, "sha256": h} for f, h in zip(fs, pool.map(sha, fs))}

    def pack(part):
        with zipfile.ZipFile(folder / f"{part}.zip", "w", zipfile.ZIP_DEFLATED, compresslevel=1, allowZip64=True) as z:
            for name in entries[part]:
                z.write(ROOT / name, name, zipfile.ZIP_STORED if name.endswith((".npz", ".gz", ".pt")) else None)
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(pack, entries))
    zips = {p.name: {"bytes": p.stat().st_size, "sha256": sha(p)} for p in sorted(folder.glob("*.zip"))}
    MANIFEST.write_text(json.dumps({"made": time.strftime("%Y-%m-%d"), "archives": zips, "parts": entries}, indent=1) + "\n", encoding="utf-8", newline="\n")
    print({k: (len(v), round(sum(x["bytes"] for x in v.values()) / 1e6)) for k, v in entries.items()}, "files, MB ->", {k: round(v["bytes"] / 1e6) for k, v in zips.items()}, "MB")


def add(folder):
    man = json.loads(MANIFEST.read_text(encoding="utf-8"))
    known = {n for entries in man["parts"].values() for n in entries}
    new = [f for fs in files().values() for f in fs if f.relative_to(ROOT).as_posix() not in known]
    if not new:
        return print("nothing to add")
    part = f"added_{time.strftime('%Y-%m-%d_%H%M')}"
    target = folder / f"{part}.zip"
    with zipfile.ZipFile(target, "x", zipfile.ZIP_DEFLATED, compresslevel=1, allowZip64=True) as z:
        for f in new:
            z.write(f, f.relative_to(ROOT).as_posix(), zipfile.ZIP_STORED if f.suffix in (".npz", ".gz", ".pt") else None)
    man["parts"][part] = {f.relative_to(ROOT).as_posix(): {"bytes": f.stat().st_size, "sha256": sha(f)} for f in new}
    man["archives"][target.name] = {"bytes": target.stat().st_size, "sha256": sha(target)}
    MANIFEST.write_text(json.dumps(man, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"{len(new)} files added in {target.name}, {target.stat().st_size / 1e6:.0f} MB")


def verify(folder=None):
    man, bad = json.loads(MANIFEST.read_text(encoding="utf-8")), []
    for part, entries in man["parts"].items():
        if folder is None:
            with ThreadPoolExecutor(4) as pool:
                ok = pool.map(lambda kv: (ROOT / kv[0]).is_file() and sha(ROOT / kv[0]) == kv[1]["sha256"], entries.items())
        else:
            z = zipfile.ZipFile(Path(folder) / f"{part}.zip")
            ok = (digest(z.open(n)) == e["sha256"] for n, e in entries.items())
        bad += [n for n, good in zip(entries, ok) if not good]
    print("all files match" if not bad else f"{len(bad)} files are missing or differ: {bad[:5]}")
    return not bad


if __name__ == "__main__":
    where = Path(sys.argv[2]) if len(sys.argv) > 2 else None
    if sys.argv[1] == "make":
        make(where or DEFAULT)
    elif sys.argv[1] == "add":
        add(where or DEFAULT)
    else:
        sys.exit(not verify(where))
