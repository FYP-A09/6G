# Processed data (git-ignored)

Everything the result files in `reports/` were computed from and that is too large for the repository:

| Folder | What |
|---|---|
| `unified/` | Trained actors and forecasters (`*.pt`), forecasts, per-block scores of every controller, traces of the self-correcting twin |
| `unified_twin_local/` | `milan_full_grid_62d.npy`: 62 days x 144 intervals x 10,000 cells x (internet, calls, SMS), built from the daily files by `twin_dataset.full_grid` |
| `simu5g_validation/`, `neversnet5g_graphs/` | First Simu5G output and graph snapshots of the early modules |

`data/MANIFEST.json` lists every file with its size and SHA-256 sum.

```bash
python src/data/archive.py verify            # are the files here complete and unchanged?
python src/data/archive.py make <folder>     # three zip files (1.4 GB) and a new manifest
python src/data/archive.py add <folder>      # one more zip with files that are new since then; the earlier zips stay as they are
python src/data/archive.py verify <folder>   # check a copy of those zip files on any disk
```

A teammate can unpack all archives in the repository's root and run every `report`/`score` step without training anything.
The result of each single packet-level simulation is small and is in the repository: `data/simulations/`.
