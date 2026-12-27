"""Table II of the submission version and the paper's main p-values, recomputed from the raw per-day scores without the reporting code."""
import json
import re
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
CK, WEEK = ROOT / "data" / "processed" / "unified", range(45, 52)
pytestmark = pytest.mark.skipif(not (CK / "other_networks_base.npz").exists(), reason="needs the per-day scores (git-ignored; see data/MANIFEST.json)")
MAC = dict(re.findall(r"\\newcommand{\\(\w+)}{(.*)}", (ROOT / "papers" / "technical" / "generated" / "numbers.tex").read_text(encoding="utf-8")))
PER_BLOCK = json.loads((ROOT / "reports" / "unified" / "packet_centre.json").read_text(encoding="utf-8"))["per_tile"]
NETS = {"base": "Ba", "burst": "Bu", "slot": "Sl", "maxci": "Mx"}


def fixed(net, names):
    z = np.load(CK / f"other_networks_{net}.npz")
    return np.mean([z[f"{n}|{d}"][:32] for n in names for d in WEEK], axis=0)


def operated(kind, net, name, seeds, folder="self_correcting"):
    out = []
    for s in seeds:
        z = np.load(CK / folder / f"{kind}_{net}_{name}_{s}.npz")
        out += [z["R"][list(z["days"]).index(d)].mean(axis=0) for d in WEEK]
    return np.mean(out, axis=0)


def holm(p):
    order, out, top = np.argsort(p), np.empty(len(p)), 0.0
    for i, k in enumerate(order):
        top = max(top, min(1.0, (len(p) - i) * p[k])); out[k] = top
    return out


@pytest.mark.parametrize("net", NETS)
def test_shares_of_the_informed_gain(net):
    low, high = fixed(net, ["smpc"]), fixed(net, ["smpc_informed"])
    share = lambda x, top=high: f"{100 * (x - low).mean() / (top - low).mean():.0f}"
    k = NETS[net]
    draws = lambda f: [f"{f}:24:{d}" for d in range(3)]
    if net == "base":
        # these two were first published against an informed MPC that breaks ties differently (0.00003 lower)
        first = np.array(PER_BLOCK["packet"]["week"]["smpc_informed"])
        assert 0 < (high - first).mean() < 5e-5
        assert share(fixed(net, draws("act")), first) == MAC["rmActTwentyFourShareWeek"]
        assert share(fixed(net, draws("cal")), first) == MAC["rmRndTwentyFourShareWeek"]
        assert f"{100 * (fixed(net, draws('act')) - low).mean() / (high - low).mean():.1f}" == MAC["rmActAgain"]
    else:
        for f, m in (("act", "Act"), ("cal", "Rnd"), ("xfer", "Old")):
            assert share(fixed(net, draws(f))) == MAC[f"on{k}{m}ShareWeek"].strip("$"), f
        assert share(fixed(net, ["cal:0:0"])) == MAC[f"on{k}ZeroShareWeek"]
    assert share(operated("stay", net, "careful", range(3))) == MAC[f"sc{k}CarefulShareWeek"]


def test_p_values_of_the_two_main_questions():
    fmt = lambda p: "<0.001" if p < 0.001 else f"={p:.3f}"
    p = [wilcoxon(operated("stay", n, "careful", range(3)) - fixed(n, ["smpc"])).pvalue for n in NETS]
    assert [fmt(x) for x in holm(p)] == [MAC[f"sc{k}Holm"] for k in NETS.values()]


def test_learners_refined_on_the_twin_lose_ground_to_mappo_in_every_block():
    """"Lose ground": the difference to MAPPO is worse at packet level than on the twin. Below MAPPO they are on average, not in every block."""
    mappo = fixed("base", [f"mappo:{s}" for s in range(10)])
    for f, m in (("res", "Res"), ("mixft", "Mix"), ("one", "One")):
        packets = fixed("base", [f"{f}:{s}" for s in range(10)]) - mappo
        for w in ("week", "holiday"):
            twin = np.array(PER_BLOCK["surrogate"][w][f]) - np.array(PER_BLOCK["surrogate"][w]["mappo"])
            real = packets if w == "week" else np.array(PER_BLOCK["packet"][w][f]) - np.array(PER_BLOCK["packet"][w]["mappo"])
            assert (real < twin).all(), (f, w)
        assert packets.mean() < 0
        assert f"{(packets > 0).sum()}/32" == MAC[f"pc{m}VsMappoWeekTiles"]
