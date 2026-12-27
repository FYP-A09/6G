"""Write the LaTeX tables and macros of the technical paper from the result files, so no number is typed by hand.

Reads   reports/unified/paper_stats.json, forecast_ablation.json, forecast_city_v2.json, marl_v2_best_{9,100}.json,
        marl_v2_scaling_{9,25,100}.json, marl_v2_scaling_refs.json, marl_v2_tuned_expert_rich.json, marl_v2_gate.json,
        marl_v2_simu5g.json, marl_v2_ppo_simu5g.json, marl_v2_shift_*.json, simu5g_sweep.json
Writes  papers/technical/generated/{numbers.tex, tab_controllers.tex, tab_ablation.tex, tab_value.tex, tab_sizes.tex}
        papers/technical/figures/controllers_seeds.pdf, forecast_ablation.pdf

Run: python src/unified/paper_numbers.py
"""
from __future__ import annotations

import json
from pathlib import Path

import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
REP = ROOT / "reports" / "unified"
OUT = ROOT / "papers" / "technical" / "generated"
FIG = ROOT / "papers" / "technical" / "figures"
J = lambda name: json.loads((REP / name).read_text(encoding="utf-8"))
F3 = lambda x: f"{x:.3f}"
F4 = lambda x: f"{x:.4f}"


def ci(x):
    x = np.asarray(x, float)
    return float(x.mean()), float(stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else float("nan")


def macro(name, value):
    return f"\\newcommand{{\\{name}}}{{{value}}}\n"


def pm(m, h, d=3):
    return f"{m:.{d}f} $\\pm$ {h:.{d}f}"


PACKET_ROWS = [("equal", "Equal split"), ("rule_default", "Expert rule, TGNN forecast"), ("rule_tuned", "Tuned rule"), ("rule_block", "\\quad with one reserved block"),
               ("mpc", "MPC"), ("smpc", "Stochastic MPC"), None, ("mappo", "MAPPO (10)"), ("mappo_gate", "\\quad behind the twin gate"),
               ("res", "Residual on tuned rule (10)"), ("mixft", "Distilled, random mixes (10)"), ("one", "Combined actor (10)"), None,
               ("rule_retuned", "Rule re-tuned on the packet-level network"), ("mpc_informed", "MPC with the packet-level model"), ("mappo_ft", "MAPPO fine-tuned at packet level (10)"),
               ("smpc_informed", "Stochastic MPC with the packet-level model"), ("bound", "Perfect information, packet-level model")]


def packet_section():
    """Table, macros and figure of the packet-level evaluation (packet_surface.py)."""
    pc, ce, ga, sf = J("packet_control.json"), J("packet_centre.json"), J("packet_gate.json"), J("packet_surface.json")
    S, runs = pc["summary"], pc["runs"]
    rp, cb = J("residual_plus.json")["summary"], J("combined.json")["summary"]
    twin = {"rule_tuned": rp["rule_tuned"], "mpc": rp["mpc"], "mappo": rp["mappo"], "res": rp["res"], "one": cb["one"], "mixft": J("smpc_mix.json")["summary"]["mixft"]}
    twin = {k: v["week"]["reward"]["mean"] for k, v in twin.items()} | {"smpc": J("smpc.json")["results"]["smpc_h1"]["week"]["reward"]}
    ps = J("paper_stats.json")["rules"]["week"]
    twin |= {"equal": np.mean(ps["equal_split"]["per_day"]), "rule_default": np.mean(ps["expert_forecast"]["per_day"])}
    twin["bound"] = J("smpc.json")["results"]["oracle_h1"]["week"]["reward"]
    cp, cs = ce["summary"]["packet"], ce["summary"]["surrogate"]
    F4 = lambda x: f"{x:.4f}"
    deploy = [r[0] for r in PACKET_ROWS if r and r[0] not in ("rule_retuned", "mpc_informed", "smpc_informed", "mappo_ft", "bound")]
    cols = {"twin": lambda k: twin.get(k), "week": lambda k: S[k]["week"]["reward"], "holiday": lambda k: S[k]["holiday"]["reward"], "events": lambda k: S[k]["events"]["reward"],
            "urllc": lambda k: 100 * S[k]["week"]["sla"][1], "ctwin": lambda k: cs["week"].get(k, {}).get("reward_clean_tiles"),
            "cweek": lambda k: cp["week"].get(k, {}).get("reward_clean_tiles"), "chol": lambda k: cp["holiday"].get(k, {}).get("reward_clean_tiles")}
    fmt = {c: ((lambda x: f"{x:.1f}") if c == "urllc" else F4) for c in cols}
    best = {c: max(float(fmt[c](cols[c](k))) for k in deploy if cols[c](k) is not None) for c in cols}
    rows = []
    for r in PACKET_ROWS:
        if r is None:
            rows.append("\\midrule"); continue
        k, lab = r
        cells = []
        for c, f in cols.items():
            v = f(k)
            t = "--" if v is None else fmt[c](v)
            cells.append(f"\\textbf{{{t}}}" if v is not None and k in deploy and float(t) == best[c] else t)
        rows.append(f"{lab} & " + " & ".join(cells) + " \\\\")
    (OUT / "tab_packet.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")
    nm = {"equal": "Equal", "rule_tuned": "Tuned", "rule_block": "Block", "rule_retuned": "Retuned", "mpc": "Mpc", "smpc": "Smpc", "mpc_informed": "MpcInf", "smpc_informed": "SmpcInf",
          "bound": "Bound", "mappo": "Mappo", "mappo_gate": "MappoGate", "mappo_gate_informed": "MappoGateInf", "res": "Res", "mixft": "Mix", "one": "One", "one_gate": "OneGate", "mappo_ft": "Ft"}
    W = {"week": "Week", "holiday": "Hol", "events": "Ev"}
    mac = ""
    for k, K in nm.items():
        for w, wk in W.items():
            mac += macro(f"pk{K}{wk}", F4(S[k][w]["reward"]))
        mac += macro(f"pk{K}CiWeek", F4(S[k]["week"]["ci95"])) + macro(f"pk{K}Ur", f"{100 * S[k]['week']['sla'][1]:.1f}")
        for w in ("week", "holiday"):
            if k in cp[w]:
                mac += macro(f"pc{K}{W[w]}", F4(cp[w][k]["reward_clean_tiles"]))
    per = lambda k, w: np.mean([r[w]["per"] for n, r in runs.items() if n.partition(":")[0] == k], axis=0)
    seeds = lambda k, w: np.array([r[w]["reward"] for n, r in runs.items() if n.partition(":")[0] == k])
    for a in ("mappo", "res", "mixft", "one", "mappo_ft"):
        for b in ("mpc", "smpc", "rule_retuned", "mappo", "mpc_informed", "smpc_informed"):
            if a == b:
                continue
            for w in ("week", "holiday"):
                g = per(a, w) - per(b, w)
                mac += macro(f"pk{nm[a]}Vs{nm[b]}{W[w]}", f"{g.mean():+.4f}") + macro(f"pk{nm[a]}Vs{nm[b]}{W[w]}Days", f"{int((g > 0).sum())}/{len(g)}")
                ref = seeds(b, w) if b == "mappo" else S[b][w]["reward"]          # MAPPO's variants are compared with it seed by seed
                mac += macro(f"pk{nm[a]}Vs{nm[b]}{W[w]}Seeds", f"{int((seeds(a, w) > ref).sum())}/10") + macro(f"pk{nm[a]}Vs{nm[b]}{W[w]}Lost", f"{int((g < 0).sum())}/{len(g)}")
    mac += macro("pkModelValue", f"{S['smpc_informed']['week']['reward'] - S['smpc']['week']['reward']:.4f}")
    for key, v in ce["comparisons"].items():
        net, w, pair = key.split("|")
        a, b = pair.split("-")
        if net == "packet" and a in nm and b in nm:
            mac += macro(f"pc{nm[a]}Vs{nm[b]}{W[w]}", f"{v['mean']:+.4f}") + macro(f"pc{nm[a]}Vs{nm[b]}{W[w]}Tiles", f"{v['tiles_above']}/{v['tiles']}")
            mac += macro(f"pc{nm[a]}Vs{nm[b]}{W[w]}P", "<0.001" if v["p"] < 0.001 else f"{v['p']:.3f}")
    from scipy.stats import wilcoxon
    pt = ce["per_tile"]
    for w in ("week", "holiday"):                             # how far each comparison moves from the twin to the packet level, block by block
        for a, b in (("mappo", "smpc"), ("mappo", "one"), ("mappo", "mixft"), ("mappo", "res"), ("one", "smpc"), ("res", "smpc"), ("mixft", "smpc"), ("one", "mappo"), ("mixft", "mappo"), ("res", "mappo")):
            tw, pk = (np.array(pt[n][w][a]) - np.array(pt[n][w][b]) for n in ("surrogate", "packet"))
            g, key = pk - tw, f"{nm[a]}Vs{nm[b]}{W[w]}"
            pv = wilcoxon(g).pvalue
            mac += macro(f"ptw{key}", f"{tw.mean():+.4f}") + macro(f"ptw{key}Tiles", f"{int((tw > 0).sum())}/{len(tw)}")
            mac += macro(f"psh{key}", f"{g.mean():+.4f}") + macro(f"psh{key}Tiles", f"{int((g > 0).sum())}/{len(g)}") + macro(f"psh{key}P", "<0.001" if pv < 0.001 else f"{pv:.2f}")
    from scipy.stats import spearmanr
    load = np.array(ce["tile_load_mbps"]); busy = load >= np.median(load)                 # busier and quieter half of the blocks, week
    for a, b in (("smpc_informed", "smpc"), ("mappo_ft", "mappo"), ("smpc", "mappo")):
        g, key = np.array(pt["packet"]["week"][a]) - np.array(pt["packet"]["week"][b]), f"{nm[a]}Vs{nm[b]}"
        mac += macro(f"pld{key}Rho", f"{spearmanr(load, g).statistic:.2f}")
        for q, Q in ((busy, "Busy"), (~busy, "Quiet")):
            mac += macro(f"pld{key}{Q}", f"{g[q].mean():+.4f}") + macro(f"pld{key}{Q}Tiles", f"{int((g[q] > 0).sum())}/{int(q.sum())}")
    mac += macro("pcTiles", str(ce["tiles"])) + macro("pcRankWeek", f"{ce['rank_correlation_surrogate_vs_packet']['week']:.2f}") + macro("pcRankHol", f"{ce['rank_correlation_surrogate_vs_packet']['holiday']:.2f}")
    u, v, b = pc["retuned_targets"]
    mac += macro("pkRetTargets", f"{u:g}/{v:g}") + macro("pkRetBlocks", str(b)) + macro("pkRuns", str(sum(c["runs"] for c in sf["classes"].values())))
    for t, T in (("surrogate", "Sur"), ("packet", "Pkt")):
        for x, X in (("0.0", "Plain"), ("1.0", "Noisy")):
            g = ga[f"twin={t}"][f"sigma={x}"]["week"]
            mac += macro(f"pg{T}{X}App", f"{100 * g['approved']:.1f}") + macro(f"pg{T}{X}FA", f"{100 * g['false_approval']:.1f}") + macro(f"pg{T}{X}FR", f"{100 * g['false_rejection']:.1f}") + macro(f"pg{T}{X}R", F4(g["reward"]))
    for k, x in J("packet_why.json").items():
        if k in nm:
            K = nm[k]
            mac += macro(f"pw{K}U", f"{x['blocks'][1]:.1f}") + macro(f"pw{K}M", f"{x['blocks'][2]:.1f}") + macro(f"pw{K}TwinUr", f"{100 * x['sla_surrogate'][1]:.1f}") + macro(f"pw{K}PkUr", f"{100 * x['sla_packet'][1]:.1f}")
    # the load up to which a partition meets its slice's SLA
    rho, rbs, tgt = np.array(sf["rhos"]), np.array(sf["rbs"]), {"embb": 50.0, "urllc": 5.0, "mmtc": 100.0}
    fine, safe = np.linspace(0.05, 1.15, 1101), {}
    for c, d in sf["classes"].items():
        for i, n in enumerate(rbs):
            y, k = d["p95_ms"][i], d["carried"][i]
            ok = [j for j in range(len(rho)) if y[j] is not None]
            if len(ok) < 6 or y[ok[-1]] < tgt[c]:
                continue                                      # the limit lies beyond the loads simulated for this partition
            p95 = np.exp(np.interp(fine, rho[ok], np.log([y[j] for j in ok])))
            safe.setdefault(c, []).append((int(n), float(fine[np.nonzero((p95 <= tgt[c]) & (fine <= max(k[j] for j in ok) + 0.01))[0][-1]])))
    for c, K in (("embb", "E"), ("urllc", "U"), ("mmtc", "M")):
        lo, hi = safe[c][0], safe[c][-1]
        mac += macro(f"pkSafe{K}Lo", f"{100 * lo[1]:.0f}") + macro(f"pkSafe{K}Hi", f"{100 * hi[1]:.0f}") + macro(f"pkSafe{K}LoN", str(lo[0])) + macro(f"pkSafe{K}HiN", str(hi[0]))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "font.family": "serif"})
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.5))
    for n, col in zip((1, 2, 4, 9, 19), plt.cm.viridis(np.linspace(0.05, 0.85, 5))):
        ax[0].plot(100 * rho, sf["classes"]["urllc"]["p95_ms"][list(rbs).index(n)], "o-", color=col, ms=3, lw=1.1, label=f"{n} block{'s' if n > 1 else ''}")
    ax[0].axhline(5, color="k", lw=0.8, ls="--"); ax[0].text(6, 5.6, "5 ms target", fontsize=7)
    ax[0].set_yscale("log"); ax[0].set_xlabel("Load of the URLLC partition (%)"); ax[0].set_ylabel("95th-percentile delay (ms)")
    ax[0].legend(fontsize=6.5, frameon=False); ax[0].set_title("(a) URLLC delay by partition size", fontsize=8)
    for c, lab, col, mk in (("embb", "eMBB", "#4C72B0", "o"), ("urllc", "URLLC", "#DD8452", "s"), ("mmtc", "mMTC", "#55A868", "^")):
        ax[1].plot([x[0] for x in safe[c]], [100 * x[1] for x in safe[c]], mk + "-", color=col, ms=3.5, lw=1.1, label=f"{lab}, packet level")
    from unified.robust_twin import load_limits
    lim = 100 * load_limits()                                 # the surrogate's own limits, not the rule's safety targets
    mac += macro("twinLimitE", f"{lim[0]:.0f}") + macro("twinLimitU", f"{lim[1]:.0f}") + macro("twinLimitM", f"{lim[2]:.0f}")
    for y, col, lab in ((lim[0], "#4C72B0", "eMBB, mMTC in the twin"), (lim[1], "#DD8452", "URLLC in the twin")):
        ax[1].axhline(y, color=col, lw=0.9, ls="--", label=lab)
    ax[1].set_xscale("log"); ax[1].set_xticks([1, 2, 4, 9, 19, 51]); ax[1].set_xticklabels(["1", "2", "4", "9", "19", "51"]); ax[1].minorticks_off()
    ax[1].set_xlabel("Partition size (resource blocks)"); ax[1].set_ylabel("Highest load that meets the SLA (%)"); ax[1].set_ylim(0, 100)
    ax[1].legend(fontsize=6.5, frameon=False, loc="lower right"); ax[1].set_title("(b) SLA-safe load", fontsize=8)
    for x in ax:
        x.grid(lw=0.3, alpha=0.5)
    fig.tight_layout(); fig.savefig(FIG / "packet_surface.pdf"); plt.close(fig)
    return mac


def robust_section():
    """Macros and figure for robust_twin.py: training on an ensemble of twins, and correcting the twin with a few measurements."""
    bl, ce, me = J("robust_block.json")["summary"], J("robust_centre.json"), J("robust_measure.json")
    pc = J("packet_centre.json")
    W, A = {"week": "Week", "holiday": "Hol"}, {"cont": "Cont", "ens": "Ens", "ens_s": "EnsS", "cal": "Cal", "smpc_ens": "SmpcEns"}
    sg = lambda x, d=4: f"{x:+.{d}f}"
    pv = lambda p: "<0.001" if p < 0.001 else f"{p:.2f}"
    mac = ""
    for a, x in bl.items():
        for w, wk in W.items():
            mac += macro(f"rb{A[a]}{wk}", f"{x[w]['reward']:.4f}") + macro(f"rb{A[a]}Ci{wk}", f"{x[w]['ci95']:.4f}")
            mac += macro(f"rb{A[a]}VsMappo{wk}", sg(x[w]["vs_mappo"])) + macro(f"rb{A[a]}Seeds{wk}", f"{x[w]['seeds_above_mappo']}/10")
    for w, wk in W.items():
        for a in ("cont", "ens", "ens_s"):
            v = ce["comparisons"]["packet"][w][f"{a}-mappo"]
            mac += macro(f"rc{A[a]}VsMappo{wk}", sg(v["mean"])) + macro(f"rc{A[a]}VsMappo{wk}Tiles", f"{v['blocks_above']}/{v['blocks']}") + macro(f"rc{A[a]}VsMappo{wk}P", pv(v["p"]))
        v = ce["comparisons"]["packet"][w]["smpc_ens-smpc"]
        mac += macro(f"rcSmpcEnsVsSmpc{wk}", sg(v["mean"])) + macro(f"rcSmpcEnsVsSmpc{wk}Tiles", f"{v['blocks_above']}/{v['blocks']}")
        for b, B in (("mappo", "Mappo"), ("mappo_ft", "Ft"), ("smpc", "Smpc")):
            v = me["comparisons"][w][f"cal-{b}"]
            mac += macro(f"rmCalVs{B}{wk}", sg(v["mean"])) + macro(f"rmCalVs{B}{wk}Tiles", f"{v['blocks_above']}/{v['blocks']}") + macro(f"rmCalVs{B}{wk}P", pv(v["p"]))
        mac += macro(f"rmCalVsAct{wk}Abs", f"{abs(me['comparisons'][w]['cal-smpc_act:24']['mean']):.4f}") + macro(f"rmActVsMappo{wk}Abs", f"{abs(me['comparisons'][w]['smpc_act:24-mappo']['mean']):.4f}")
        num = {"0": "Zero", "6": "Six", "12": "Twelve", "24": "TwentyFour", "48": "FortyEight", "all": "All"}
        for g, x in me["summary"][w].items():
            fam, _, k = g.partition(":")
            key = "Cal" if fam == "cal" else ("Act" if fam == "smpc_act" else "Rnd") + num[k]
            mac += macro(f"rm{key}{wk}", f"{x['reward']:.4f}") + macro(f"rm{key}Share{wk}", f"{100 * x['share_of_informed_gain']:.0f}")
            if g == "smpc_act:24":
                for b, B in (("smpc_informed", "SmpcInf"), ("mappo", "Mappo")):
                    v = me["comparisons"][w][f"{g}-{b}"]
                    mac += macro(f"rmActVs{B}{wk}", sg(v["mean"])) + macro(f"rmActVs{B}{wk}Tiles", f"{v['blocks_above']}/{v['blocks']}") + macro(f"rmActVs{B}{wk}P", pv(v["p"]))
            if fam != "cal":
                v = me["comparisons"][w][f"{g}-smpc"]
                mac += macro(f"rm{key}VsSmpc{wk}", sg(v["mean"])) + macro(f"rm{key}VsSmpc{wk}Tiles", f"{v['blocks_above']}/{v['blocks']}")
        load = np.array(pc["tile_load_mbps"])
        for g, b, key in (("smpc_act:24", "smpc", "Act"), ("cal", "mappo", "Cal")):
            d = np.array(me["per_tile"][w][g]) - np.array(pc["per_tile"]["packet"][w][b])
            for q, Q in ((load >= np.median(load), "Busy"), (load < np.median(load), "Quiet")):
                mac += macro(f"rm{key}{Q}{wk}", sg(d[q].mean())) + macro(f"rm{key}{Q}{wk}Tiles", f"{int((d[q] > 0).sum())}/{int(q.sum())}")
    n = sum(me["points_available"])
    mac += macro("rmPoints", str(n)) + macro("rmDraws", str(3))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "font.family": "serif"})
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.6), gridspec_kw={"width_ratios": [1, 1.15]})
    S, tab = me["summary"]["week"], pc["per_tile"]["packet"]["week"]
    for fam, lab, col, mk in (("smpc_act", "chosen one by one", "#C44E52", "o"), ("smpc_cal", "drawn at random", "#8C8C8C", "s")):
        ks = [k for k in (6, 12, 24, 48) if f"{fam}:{k}" in S]
        y = [S[f"{fam}:{k}"] for k in ks]
        ax[0].errorbar(ks, [v["reward"] for v in y], yerr=[[v["reward"] - v["min"] for v in y], [v["max"] - v["reward"] for v in y]], fmt=mk + "-", color=col, ms=4, lw=1.2, capsize=2, label=f"corrected twin, points {lab}")
    for v, lab, st in ((np.mean(tab["smpc"]), "twin as it is", ":"), (np.mean(tab["smpc_informed"]), f"full packet-level model", "--")):
        ax[0].axhline(v, color="k", lw=0.9, ls=st, label=lab)
    ax[0].set_xscale("log"); ax[0].set_xticks([6, 12, 24, 48]); ax[0].set_xticklabels(["6", "12", "24", "48"]); ax[0].minorticks_off()
    ax[0].set_xlabel("Measured operating points"); ax[0].set_ylabel("Reward on unseen blocks"); ax[0].set_ylim(0.9735, 0.9793); ax[0].legend(fontsize=6.3, frameon=False, loc="upper left", ncol=1, labelspacing=0.25)
    ax[0].set_title("(a) Stochastic MPC on a corrected twin", fontsize=8)
    base, per = np.array(tab["mappo"]), {**ce["per_tile"]["packet"]["week"], "cal": me["per_tile"]["week"]["cal"], "mappo_ft": tab["mappo_ft"]}
    rows = (("cont", "more\ntraining", "#8C8C8C"), ("ens", "ensemble\n(load)", "#4C72B0"), ("ens_s", "ensemble\n(load, size)", "#4C72B0"), ("cal", "24 points\nmeasured", "#C44E52"), ("mappo_ft", "full packet-\nlevel model", "#55A868"))
    rng = np.random.default_rng(0)
    for i, (k, lab, col) in enumerate(rows):
        g = 1e3 * (np.array(per[k]) - base)
        ax[1].plot(i + rng.uniform(-0.16, 0.16, len(g)), g, "o", color=col, ms=2.4, alpha=0.6, mew=0)
        ax[1].plot([i - 0.28, i + 0.28], [g.mean()] * 2, color="k", lw=1.6)
    ax[1].axhline(0, color="k", lw=0.7, ls=":"); ax[1].set_xticks(range(5)); ax[1].set_xticklabels([r[1] for r in rows], fontsize=6.8)
    ax[1].set_ylabel("Reward minus MAPPO's ($10^{-3}$)"); ax[1].set_title("(b) MAPPO after 4,000 more episodes (dot: block)", fontsize=8)
    for x in ax:
        x.grid(lw=0.3, alpha=0.5)
    fig.tight_layout(); fig.savefig(FIG / "robust_twin.pdf"); plt.close(fig)
    return mac


OTHER_NETS = (("burst", "Bu", "Bursty arrivals"), ("slot", "Sl", "1 ms slots"), ("maxci", "Mx", "Max-C/I scheduler"))
OTHER_ROWS = [("smpc", "Twin as it is"), ("cal:0", "Twin, whole blocks"), ("xfer:24", "24 points of the original network"), None,
              ("act:6", "6 points, chosen"), ("act:12", "12 points, chosen"), ("act:24", "24 points, chosen"), ("cal:24", "24 points, random"), ("one:24", "24 points, one run each"),
              ("smpc_informed", "Packet-level model"), None,
              ("mappo", "MAPPO (10)"), ("res", "Residual on tuned rule (10)"), ("mixft", "Distilled, random mixes (10)"), ("one", "Combined actor (10)"), ("calnet", "MAPPO, 24 points, chosen (10)")]


def other_section():
    """Macros, table and figure for other_networks.py: the same correction on three networks it was not designed on."""
    W = {"week": "Week", "holiday": "Hol"}
    sg, pv = lambda x, d=4: f"{x:+.{d}f}", lambda p: "<0.001" if p < 0.001 else (f"={p:.3f}" if p < 0.1 else f"={p:.2f}")
    D = {n: J(f"other_networks_{n}.json") for n, _, _ in OTHER_NETS}
    mac, nm = "", {"smpc": "Smpc", "cal:0": "Zero", "xfer:24": "Old", "act:6": "ActSix", "act:12": "ActTwelve", "act:24": "Act", "cal:24": "Rnd", "one:24": "Single",
                   "smpc_informed": "Inf", "mappo": "Mappo", "res": "Res", "mixft": "Mix", "one": "One", "calnet": "Cal", "mpc": "Mpc"}
    raw = {n: D[n]["comparisons"]["week"]["act:24-smpc"]["p"] for n in D}
    holm, top = {}, 0.0
    for i, n in enumerate(sorted(raw, key=raw.get)):
        top = max(top, min(1.0, (len(raw) - i) * raw[n])); holm[n] = top
    for n, k, _ in OTHER_NETS:
        mac += macro(f"on{k}Holm", pv(holm[n])) + macro(f"on{k}MetU", str(D[n]["targets_met"][1])) + macro(f"on{k}PointsU", str(D[n]["points_available"][1]))
        for w, wk in W.items():
            S, C = D[n]["summary"][w], D[n]["comparisons"][w]
            for g, G in nm.items():
                mac += macro(f"on{k}{G}{wk}", f"{S[g]['reward']:.4f}") + macro(f"on{k}{G}Sla{wk}", f"{100 * S[g]['sla'][1]:.1f}")
                if "share_of_informed_gain" in S[g]:
                    mac += macro(f"on{k}{G}Share{wk}", f"{100 * S[g]['share_of_informed_gain']:.0f}")
            for c, v in C.items():
                a, b = c.rsplit("-", 1)
                if a in nm and b in nm:
                    mac += macro(f"on{k}{nm[a]}Vs{nm[b]}{wk}", sg(v["mean"])) + macro(f"on{k}{nm[a]}Vs{nm[b]}{wk}Tiles", f"{v['blocks_above']}/{D[n]['blocks']}") + macro(f"on{k}{nm[a]}Vs{nm[b]}{wk}P", pv(v["p"]))
    mac += macro("onRuns", f"{sum(c['runs'] for n in D for c in J(f'packet_surface_{n}.json')['classes'].values()):,}".replace(",", "{,}"))
    gain = lambda n, w, g: D[n]["summary"][w][g].get("share_of_informed_gain")
    lines = []
    for r in OTHER_ROWS:
        if r is None:
            lines.append("\\midrule"); continue
        cells = []
        for n in D:
            x = gain(n, "week", r[0])
            cells += [F4(D[n]["summary"]["week"][r[0]]["reward"]), {"smpc": "0", "smpc_informed": "100"}.get(r[0], "--" if x is None else f"${100 * x:.0f}$"), F4(D[n]["summary"]["holiday"][r[0]]["reward"])]
        lines.append(" & ".join([r[1]] + cells) + " \\\\")
    (OUT / "tab_other.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "font.family": "serif"})
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.75), gridspec_kw={"width_ratios": [1, 1.2]})
    base, me, pc = J("other_networks_base.json"), J("robust_measure.json"), J("packet_centre.json")
    cols = [("base", "original", base)] + [(n, lab, D[n]) for (n, _, _), lab in zip(OTHER_NETS, ("bursty\narrivals", "1 ms\nslots", "max-C/I\nscheduler"))]
    low = -60
    for g, lab, col, mk, dx in (("act:24", "24 points, chosen", "#C44E52", "o", -0.24), ("one:24", "same, one run each", "#DD8452", "D", -0.12), ("cal:24", "24 points, random", "#8C8C8C", "s", 0.0),
                                ("cal:0", "no measurement", "k", "x", 0.12), ("xfer:24", "24 old points", "#4C72B0", "v", 0.24)):
        first = True
        for i, (_, _, d) in enumerate(cols):
            v = (me["summary"]["week"]["smpc_cal:0"] if (i, g) == (0, "cal:0") else d["summary"]["week"].get(g, {})).get("share_of_informed_gain")
            if v is None:
                continue
            y = 100 * v
            ax[0].plot(i + dx, max(y, low + 5), mk, color=col, ms=4.5, label=lab if first else None); first = False
            if y < low:
                ax[0].annotate(f"${y:.0f}$", (i + dx, low + 5), xytext=(5, -1), textcoords="offset points", fontsize=7, color=col)
    ax[0].axhline(0, color="k", lw=0.7, ls=":"); ax[0].axhline(100, color="k", lw=0.7, ls="--"); ax[0].set_ylim(low, 178); ax[0].set_yticks([-50, 0, 50, 100])
    ax[0].set_ylabel("Share of informed gain (%)"); ax[0].legend(fontsize=6.3, frameon=False, loc="upper left", ncol=2, labelspacing=0.3, columnspacing=0.8, handletextpad=0.3)
    ax[0].set_title("(a) Stochastic MPC on the corrected twin", fontsize=8)
    ref = lambda t: 1e3 * (np.mean(t[0]) - np.mean(t[1]))
    for g, lab, col, mk, dx in (("act:24", "MPC, 24 points", "#C44E52", "o", -0.25), ("calnet", "MAPPO, 24 points", "#C44E52", "^", -0.15), ("mappo", "MAPPO", "k", "s", -0.05),
                                ("mixft", "distilled", "#4C72B0", "P", 0.05), ("one", "combined", "#55A868", "X", 0.15), ("res", "residual", "#8172B2", "d", 0.25)):
        ys = []
        for n, _, d in cols:
            t = d["per_block"]["week"]
            ys.append(ref((me["per_tile"]["week"]["cal"] if (n, g) == ("base", "calnet") else t[g], t["smpc"])))
        ax[1].plot(np.arange(4) + dx, ys, mk, color=col, ms=4.5, label=lab)
    ax[1].set_yscale("symlog", linthresh=1, linscale=0.5); ax[1].set_ylim(-300, 900); ax[1].set_yticks([-100, -10, -1, 0, 1, 10, 100]); ax[1].set_yticklabels(["$-100$", "$-10$", "$-1$", "0", "1", "10", "100"])
    ax[1].axhline(0, color="k", lw=0.7, ls=":"); ax[1].set_ylabel("Reward minus plain MPC's ($10^{-3}$)")
    ax[1].legend(fontsize=6.3, frameon=False, loc="upper left", ncol=3, labelspacing=0.3, columnspacing=0.8, handletextpad=0.3); ax[1].set_title("(b) Controllers on each network", fontsize=8)
    for x in ax:
        x.set_xticks(range(4)); x.set_xticklabels([c[1] for c in cols], fontsize=7); x.grid(lw=0.3, alpha=0.5, axis="y")
        for v in (0.5, 1.5, 2.5):
            x.axvline(v, color="0.85", lw=0.6)
    fig.tight_layout(); fig.savefig(FIG / "other_networks.pdf"); plt.close(fig)
    return mac


def self_section():
    """Macros, table and figure for self_correcting.py: the twin corrected by what the controller sees in operation, and a change of the network."""
    D = J("self_correcting.json")
    sg, pv = lambda x, d=4: f"{x:+.{d}f}", lambda p: "<0.001" if p < 0.001 else (f"={p:.3f}" if p < 0.1 else f"={p:.2f}")
    nets = [("base", "Ba", "Original"), ("burst", "Bu", "Bursty arrivals"), ("slot", "Sl", "1 ms slots"), ("maxci", "Mx", "Max-C/I scheduler")]
    nm = {"smpc": "Smpc", "act:24": "Act", "careful": "Careful", "bold": "Bold", "canary": "Canary", "smpc_informed": "Inf", "mappo": "Mappo"}
    ch = {"smpc": "Smpc", "stale": "Stale", "fresh": "Fresh", "self": "Self", "smpc_informed": "Inf"}
    mac, stay, change = "", [], []
    for n, k, lab in nets:
        for w, wk in (("first_day", "First"), ("week", "Week"), ("holiday", "Hol")):
            x = D["stay"][n][w]
            for g, G in nm.items():
                mac += macro(f"sc{k}{G}{wk}", f"{x['reward'][g]:.4f}")
                if g in x["share"]:
                    mac += macro(f"sc{k}{G}Share{wk}", f"{100 * x['share'][g]:.0f}") + macro(f"sc{k}{G}Worst{wk}", sg(x["worst_block"][g]))
                if g in x["busy_quiet"]:
                    mac += macro(f"sc{k}{G}Busy{wk}", sg(x["busy_quiet"][g][0])) + macro(f"sc{k}{G}Quiet{wk}", sg(x["busy_quiet"][g][1]))
            for c, v in x["comparisons"].items():
                a, b = c.rsplit("-", 1)
                mac += macro(f"sc{k}{nm[a]}Vs{nm[b]}{wk}", sg(v["mean"])) + macro(f"sc{k}{nm[a]}Vs{nm[b]}{wk}Tiles", f"{v['blocks_above']}/32") + macro(f"sc{k}{nm[a]}Vs{nm[b]}{wk}P", pv(v["p"]))
        mac += macro(f"sc{k}Holm", pv(D["holm"]["stay_week_vs_plain"][n]))
        r = lambda w, g: F4(D["stay"][n][w]["reward"][g])
        s = lambda g: f"${100 * D['stay'][n]['week']['share'][g]:.0f}$"
        stay.append(" & ".join([lab, r("week", "smpc"), r("week", "careful"), s("careful"), r("week", "bold"), s("bold"), r("week", "canary"), s("canary"), r("week", "act:24"), s("act:24"),
                                r("week", "smpc_informed"), r("first_day", "smpc"), r("first_day", "careful"), r("holiday", "smpc"), r("holiday", "careful")]) + " \\\\")
        if n in D["change"]:
            x = D["change"][n]
            for g, G in ch.items():
                mac += macro(f"sm{k}{G}", F4(x["reward"][g]))
            for c, v in x["comparisons"].items():
                a, b = c.rsplit("-", 1)
                mac += macro(f"sm{k}{ch[a]}Vs{ch[b]}", sg(v["mean"])) + macro(f"sm{k}{ch[a]}Vs{ch[b]}Tiles", f"{v['blocks_above']}/32") + macro(f"sm{k}{ch[a]}Vs{ch[b]}P", pv(v["p"]))
            gd, hr = x["gain_by_day"], 1e3 * (np.array(x["hourly_day48"]["self"]) - np.array(x["hourly_day48"]["smpc"]))[12:]
            for g in ("self", "fresh", "stale"):
                for i, dn in enumerate(("Noon", "One", "Two", "Three")):
                    mac += macro(f"sm{k}{ch[g]}Share{dn}", f"{100 * gd[g][i] / gd['smpc_informed'][i]:.0f}")
            mac += macro(f"sm{k}FirstHour", sg(hr[0] / 1e3, 3)) + macro(f"sm{k}HoursBelow", int(np.argmax(hr >= 0)))
            mac += macro(f"sm{k}Holm", pv(D["holm"]["change_vs_stale"][n]))
            change.append(" & ".join([lab] + [F4(x["reward"][g]) for g in ("smpc", "stale", "self", "fresh", "smpc_informed")]) + " \\\\")
    (OUT / "tab_self.tex").write_text("\n".join(stay) + "\n", encoding="utf-8")
    (OUT / "tab_self_change.tex").write_text("\n".join(change) + "\n", encoding="utf-8")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "font.family": "serif"})
    fig, ax = plt.subplots(1, 4, figsize=(7.2, 2.3), gridspec_kw={"width_ratios": [1.35, 1, 1, 1]})
    for g, lab, col, mk, dx in (("careful", "self-correcting", "#C44E52", "o", -0.24), ("bold", "bold", "#DD8452", "D", -0.08), ("canary", "canary", "#8172B2", "^", 0.08), ("act:24", "24 points", "#4C72B0", "s", 0.24)):
        ax[0].plot(np.arange(4) + dx, [100 * D["stay"][n]["week"]["share"][g] for n, _, _ in nets], mk, color=col, ms=3.6, label=lab)
    ax[0].axhline(100, color="k", lw=0.7, ls="--"); ax[0].set_ylim(50, 104); ax[0].set_xlim(-0.5, 3.5)
    ax[0].set_xticks(range(4)); ax[0].set_xticklabels(["orig.", "bursty", "1 ms", "C/I"]); ax[0].set_ylabel("Share of informed gain (%)", fontsize=7)
    ax[0].set_title("(a) No change", fontsize=8)
    for i, (n, _, lab) in enumerate(nets[1:]):
        h, a = D["change"][n]["hourly_day48"], ax[i + 1]
        for g, l, col, ls in (("smpc_informed", "informed", "0.55", "-"), ("fresh", "24 new points", "#4C72B0", "--"), ("self", "self-correcting", "#C44E52", "-"), ("stale", "24 old points", "#55A868", "-.")):
            a.plot(np.arange(24) + 0.5, 1e3 * (np.array(h[g]) - np.array(h["smpc"])), color=col, ls=ls, lw=1.1, label=l)
        a.axvline(12, color="k", lw=0.6); a.axhline(0, color="k", lw=0.6, ls=":"); a.set_xticks([0, 6, 12, 18, 24]); a.set_xlabel("Hour of day 48", fontsize=7)
        a.set_title(f"({'bcd'[i]}) To {('bursty', '1 ms slots', 'max-C/I')[i]}", fontsize=8)
    ax[1].set_ylabel("Gain over plain twin ($10^{-3}$)", fontsize=7)
    for x in ax:
        x.grid(lw=0.3, alpha=0.5, axis="y"); x.tick_params(labelsize=6.5)
    fig.subplots_adjust(left=0.065, right=0.995, top=0.9, bottom=0.3, wspace=0.44)
    kw = dict(fontsize=6.5, frameon=False, handletextpad=0.4, columnspacing=1.0, loc="lower center")
    fig.legend(*ax[0].get_legend_handles_labels(), ncol=2, bbox_to_anchor=(0.16, -0.01), **kw)
    fig.legend(*ax[2].get_legend_handles_labels(), ncol=4, bbox_to_anchor=(0.67, 0.03), **kw)
    fig.savefig(FIG / "self_correcting.pdf"); plt.close(fig)
    return mac


def alarm_section():
    """Macros, table and figure for change_alarm.py (a learner that notices a change) and macros for surface_check.py (is the table right?)."""
    D, C = J("change_alarm.json"), J("surface_check.json")
    sg, pv = lambda x, d=4: f"{x:+.{d}f}", lambda p: "<0.001" if p < 0.001 else (f"={p:.3f}" if p < 0.1 else f"={p:.2f}")
    nk = {"base": "Ba", "burst": "Bu", "slot": "Sl", "maxci": "Mx"}
    nm = {"memory": "Mem", "alarm": "Al", "short": "Sh", "plain": "Pl", "informed": "Inf", "smpc": "Pl", "smpc_informed": "Inf"}
    mac = macro("caTau", D["tau"]) + macro("caShort", D["short"])
    for n, x in D["stay"].items():
        for g, v in x["reward"].items():
            mac += macro(f"ca{nk[n]}{nm[g]}", f"{v:.4f}")
        for g, v in x["share"].items():
            mac += macro(f"ca{nk[n]}{nm[g]}Share", f"{100 * v:.0f}")
        for c, v in x["comparisons"].items():
            a, b = c.split("-")
            mac += macro(f"ca{nk[n]}{nm[a]}Vs{nm[b]}", sg(v["mean"])) + macro(f"ca{nk[n]}{nm[a]}Vs{nm[b]}Tiles", f"{v['blocks_above']}/32") + macro(f"ca{nk[n]}{nm[a]}Vs{nm[b]}P", pv(v["p"]))
        mac += macro(f"ca{nk[n]}Rate", f"{x['alarms_per_block_day']:.2f}")
    rows, lab = [], {"base": "Original", "burst": "Bursty", "slot": "1~ms slots", "maxci": "Max-C/I"}
    for c, x in D["change"].items():
        kind, a, b = c.split("_")
        k = ("S" if kind == "sudden" else "D") + nk[a] + nk[b]
        for w, W in (("first_4h", "Four"), ("all", "All")):
            for g, v in x[w]["reward"].items():
                mac += macro(f"ca{k}{nm[g]}{W}", F4(v))
            for q, v in x[w]["comparisons"].items():
                i, j = q.split("-")
                mac += macro(f"ca{k}{nm[i]}Vs{nm[j]}{W}", sg(v["mean"])) + macro(f"ca{k}{nm[i]}Vs{nm[j]}{W}Tiles", f"{v['blocks_above']}/32")
            for q in ("alarm-memory", "alarm-short"):
                h = D["holm"].get(f"{kind}_{w}_{q}", {})
                if c in h:
                    mac += macro(f"ca{k}{nm[q.split('-')[0]]}Vs{nm[q.split('-')[1]]}{W}Holm", pv(h[c]))
        f = [i for i in x["intervals_to_first_alarm"] if i is not None]
        mac += macro(f"ca{k}Heard", len(f)) + macro(f"ca{k}Delay", f"{10 * np.median(f):.0f}" if f else "--")
        head = f"{lab[a]} to {lab[b][0].lower() + lab[b][1:] if b != 'maxci' else lab[b]}"
        rows.append(" & ".join(["Drift: " + head[0].lower() + head[1:] if kind == "drift" else head] + ([F4(x["first_4h"]["reward"][g]) for g in ("plain", "memory", "short", "alarm", "informed")] if kind == "sudden" else ["--"] * 5)
                               + [F4(x["all"]["reward"][g]) for g in ("plain", "memory", "short", "alarm", "informed")]) + " \\\\" + ("\n\\midrule" if c == "sudden_maxci_base" else ""))
    (OUT / "tab_alarm.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")
    pc = lambda v: f"{100 * v:.1f}"
    for k, x in (("All", C["all"]), ("E", C["class"]["embb"]), ("U", C["class"]["urllc"]), ("M", C["class"]["mmtc"]), ("Plain", C["controller"]["smpc"]), ("Corr", C["controller"]["corrected"]), ("Mappo", C["controller"]["mappo"])):
        mac += macro(f"ck{k}", pc(x["agree"])) + macro(f"ck{k}N", x["decisions"]) + macro(f"ck{k}Kind", x["too_kind"]) + macro(f"ck{k}Strict", x["too_strict"]) + macro(f"ck{k}Err", pc(x["median_abs_error"])) \
            + macro(f"ck{k}Bias", f"{100 * x['bias']:+.1f}") + macro(f"ck{k}Single", pc(x["single_run_agrees_with_the_others"]))

    # the harder cases of surface_check.py, and full_verdict.py: the learner told whether the traffic was carried, too
    X, V = J("surface_check_edge.json"), J("full_verdict.json")
    b = X["band"]
    mac += macro("ceN", X["all"]["decisions"]) + macro("ceAgree", f"{100 * X['all']['agree']:.0f}") + macro("ceSingle", f"{100 * X['all']['single_run_agrees_with_the_others']:.0f}") \
        + macro("ceKind", X["all"]["too_kind"]) + macro("ceStrict", X["all"]["too_strict"]) + macro("ceErr", f"{100 * X['all']['median_abs_error']:.0f}")
    for c, C1 in (("embb", "E"), ("urllc", "U"), ("mmtc", "M")):
        mac += macro(f"ce{C1}Agree", f"{100 * X['class'][c]['agree']:.0f}") + macro(f"ce{C1}Band", f"{100 * sum(s['share_of_all_decisions'] for s in b[c].values()):.1f}") \
            + macro(f"ce{C1}Changed", f"{100 * sum(s['verdicts_changed'] for s in b[c].values()):.2f}")
    from unified.env import ModelConfig
    cfg = ModelConfig()                                             # what the changed verdicts are worth: SLA weight times slice weight times share of verdicts
    worth = cfg.w_sla * sum(w * sum(s["verdicts_changed"] for s in b[c].values()) for w, c in zip(cfg.slice_weight, ("embb", "urllc", "mmtc")))
    mac += macro("ceWorth", f"{worth:.4f}") + macro("ceUAbove", f"{b['urllc']['above']['disagree']} of {b['urllc']['above']['decisions']}")
    top = np.array([max(r["new_ms"] / {"embb": 50, "urllc": 5, "mmtc": 100}[r["cls"]] for r in C["rows"])])
    mac += macro("ckTop", f"{100 * top[0]:.0f}")
    for n in ("base", "burst", "slot", "maxci"):
        x = V[n]["week"]; d = x["comparisons"]["full-delay"]
        mac += macro(f"fv{nk[n]}Old", f"{100 * x['share']['delay']:.0f}") + macro(f"fv{nk[n]}New", f"{100 * x['share']['full']:.0f}") + macro(f"fv{nk[n]}Diff", sg(d["mean"], 5)) \
            + macro(f"fv{nk[n]}Tiles", d["blocks_above"]) + macro(f"fv{nk[n]}Holm", pv(V["holm_week"][n]))

    for a, A in (("delay", "Old"), ("full", "New")):
        z = V["belief"][a]
        mac += macro(f"fvBusy{A}", f"{100 * z['busiest_block']:.0f}") + macro(f"fvOver{A}", f"{100 * z['share_over_by_5_points']:.0f}" if z["share_over_by_5_points"] >= 0.01 else "$<$1")
    mac += macro("fvTruth", f"{100 * V['belief']['truth']:.0f}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "font.family": "serif"})
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.35), gridspec_kw={"width_ratios": [1.5, 1, 1]})
    sud = [c for c in D["change"] if c.startswith("sudden")]
    st = {"memory": ("one day of memory", "#C44E52", "o", "-"), "short": ("3 h of memory", "#DD8452", "D", "-."), "alarm": ("alarm", "#4C72B0", "s", "-"), "informed": ("informed", "0.5", "_", "--")}
    for i, (g, (l, col, mk, _)) in enumerate(st.items()):
        ax[0].plot(np.arange(6) + 0.18 * (i - 1.5), [1e3 * (D["change"][c]["first_4h"]["reward"][g] - D["change"][c]["first_4h"]["reward"]["plain"]) for c in sud], mk, color=col, ms=4 if mk != "_" else 7, mew=1.6 if mk == "_" else 0.5)
    ax[0].axhline(0, color="k", lw=0.7, ls=":"); ax[0].set_yscale("symlog", linthresh=5, linscale=0.8); ax[0].set_yticks([-20, -5, 0, 5, 20, 100]); ax[0].set_yticklabels(["-20", "-5", "0", "5", "20", "100"]); ax[0].set_ylim(-20, 160); ax[0].minorticks_off()
    sh = {"base": "orig.", "burst": "bursty", "slot": "1 ms", "maxci": "C/I"}
    ax[0].set_xticks(range(6)); ax[0].set_xticklabels([f"{sh[c.split('_')[1]]}\nto {sh[c.split('_')[2]]}" for c in sud]); ax[0].set_ylabel("Gain over plain twin ($10^{-3}$)", fontsize=7)
    ax[0].set_title("(a) First four hours after a change", fontsize=8)
    for a, c, ti in ((ax[1], "sudden_base_burst", "(b) To bursty, noon of day 48"), (ax[2], "sudden_base_slot", "(c) To 1 ms slots")):
        h = D["change"][c]["hourly"]
        for g, (l, col, _, ls) in st.items():
            a.plot(np.arange(36) + 0.5, 1e3 * (np.array(h[g]) - np.array(h["plain"]))[:36], color=col, ls=ls, lw=1.1, label=l)
        a.axvline(12, color="k", lw=0.6); a.axhline(0, color="k", lw=0.6, ls=":"); a.set_xticks([0, 12, 24, 36]); a.set_xlabel("Hours since the start of day 48", fontsize=7); a.set_title(ti, fontsize=8)
    for x in ax:
        x.grid(lw=0.3, alpha=0.5, axis="y"); x.tick_params(labelsize=6.5)
    fig.subplots_adjust(left=0.07, right=0.995, top=0.9, bottom=0.31, wspace=0.24)
    fig.legend(*ax[1].get_legend_handles_labels(), ncol=4, fontsize=6.5, frameon=False, loc="lower center", bbox_to_anchor=(0.5, -0.02))
    fig.savefig(FIG / "change_alarm.pdf"); plt.close(fig)
    return mac


def again_section():
    """The 24 chosen points on the original network, scored a second time by other_networks.py (another way of breaking ties in the informed MPC)."""
    s = J("other_networks_base.json")["per_block"]["week"]
    m = {k: np.mean(s[k]) for k in ("smpc", "act:24", "smpc_informed")}
    return macro("rmActAgain", f"{100 * (m['act:24'] - m['smpc']) / (m['smpc_informed'] - m['smpc']):.1f}")


def region_section():
    """Macros and table for other_region.py: the results in other places (docs/Protocol_Other_Regions.md)."""
    pv = lambda p: "<0.001" if p < 0.001 else (f"={p:.3f}" if p < 0.1 else f"={p:.2f}")
    nm = {"act:24": "Act", "self": "Self", "smpc_informed": "Inf", "cal:0": "Blk", "mappo": "Mappo", "res": "Res", "mixft": "Mix", "one": "One", "cal": "Cal", "smpc": "Pl", "mpc": "Mpc", "rule_tuned": "Rule"}
    lab = (("rule_tuned", "Tuned rule"), ("mpc", "MPC"), ("smpc", "Stochastic MPC, twin as it is"), ("cal:0", "\\quad whole blocks only"), ("act:24", "\\quad 24 chosen points"), ("self", "\\quad corrected in operation"),
           ("smpc_informed", "\\quad packet-level model"), ("mappo", "MAPPO (10)"), ("cal", "\\quad trained on the corrected twin (10)"), ("res", "Residual on tuned rule (10)"), ("mixft", "Distilled, random mixes (10)"), ("one", "Combined actor (10)"))
    mac = ""
    for reg, K in (("outer", "orO"), ("trentino", "orT")):
        if not (REP / f"other_region_{reg}.json").exists():
            continue
        D = J(f"other_region_{reg}.json")
        S, load = D["settings"], D["load_mbps_per_cell"]
        mac += macro(K + "Squares", D["squares"]) + macro(K + "LoadMax", f"{max(load):.0f}") + macro(K + "LoadMin", f"{min(load):.0f}") + macro(K + "LoadMed", f"{np.median(load):.0f}") \
            + macro(K + "Fc", "/".join(f"{100 * v:.0f}" for v in D["forecast_better_than_persistence"])) + macro(K + "Factor", f"{np.median(D['median_factor']):.1f}")
        for m, M in (("same", "Same"), ("sized", "Sized")):
            for w, W in (("week", "Week"), ("holiday", "Hol")):
                x = S[m][w]
                for g, v in x["summary"].items():
                    if g in nm:
                        mac += macro(K + M + nm[g] + W, F4(v["reward"]))
                    if "share_of_informed_gain" in v:
                        mac += macro(K + M + nm[g] + W + "Share", f"{100 * v['share_of_informed_gain']:.0f}")
                for c, v in x["comparisons"].items():
                    a, b = c.split("-")
                    k = K + M + nm[a] + "Vs" + nm[b] + W
                    mac += macro(k, f"{v['mean']:+.4f}") + macro(k + "Tiles", f"{v['blocks_above']}/{D['blocks']}") + macro(k + "P", pv(v["p"])) + macro(k + "Sq", pv(v["p_squares"]))
                    if "p_holm" in v:
                        mac += macro(k + "Holm", pv(v["p_holm"]))
        top, t = np.argsort(load)[::-1][:8], {g: np.array(v) for g, v in S["same"]["week"]["per_block"].items()}
        mac += macro(K + "BusyLoad", f"{np.array(load)[top].min():.0f}")
        for g in ("act:24", "self"):                                 # a split made after the scores were known, and reported as such
            d = t[g] - t["smpc"]
            mac += macro(K + "Busy" + nm[g], f"{d[top].mean():+.4f}") + macro(K + "Busy" + nm[g] + "Tiles", f"{(d[top] > 0).sum()} of 8") + macro(K + "Quiet" + nm[g], f"{np.delete(d, top).mean():+.4f}")
        rows = []
        for g, name in lab:
            cells = [name]
            for m in ("same", "sized"):
                v = [S[m][w]["summary"][g] for w in ("week", "holiday")]
                share = v[0].get("share_of_informed_gain", {"smpc": 0, "smpc_informed": 1}.get(g))
                cells += [F4(v[0]["reward"]), "--" if share is None else f"{100 * share:.0f}", F4(v[1]["reward"])]
            rows.append(" & ".join(cells) + " \\\\" + ("\n\\midrule" if g in ("mpc", "smpc_informed") else ""))
        (OUT / f"tab_region_{reg}.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")
    return mac


def audit_section():
    """Macros and table for audit_checks.py: how much each known imperfection of the evaluation moves the results."""
    A = J("audit_checks.json")
    C, S, pc = A["clusters"], A["surface"], lambda x: "/".join(f"{100 * v:.0f}" for v in x)
    mac = macro("auUnits", C["units"]) + macro("auSig", C["significant_by_block"]) + macro("auStill", C["still_significant"]) + macro("auLost", len(C["lost"])) \
        + macro("auSmallestP", f"{C['smallest_possible_p']:.3f}") + macro("auCorr", f"{max(v['neighbour_correlation'] for v in C['tests'].values()):.2f}")
    mac += macro("auClock", f"{max(A['clock'][w]['largest_change'] for w in ('week', 'holiday')):.4f}") + macro("auOutage", f"{A['outage']['largest_change']:.4f}") + macro("auGate", f"{A['gate']['largest_change']:.4f}")
    mac += "".join(macro(f"auIn{k}", pc(A["insample"][q])) for k, q in (("Train", "training_days"), ("Val", "validation"), ("Week", "week"), ("Hol", "holiday")))
    mac += macro("auFilled", f"{100 * S['largest_filled']:.1f}") + macro("auBelow", f"{100 * min(v['below_lowest_load'] for q in ('smpc', 'mappo') for v in S[q].values()):.0f} to {100 * max(v['below_lowest_load'] for q in ('smpc', 'mappo') for v in S[q].values()):.0f}")
    net, win = {"base": "Original", "burst": "Bursty", "slot": "1~ms slots", "maxci": "Max-C/I"}, {"week": "week", "holiday": "holiday"}
    lab = {"mappo": "MAPPO", "smpc": "stochastic MPC", "mpc": "MPC", "smpc_informed": "informed MPC", "rule_retuned": "re-tuned rule", "mappo_ft": "fine-tuned MAPPO", "act:24": "24 chosen points", "careful": "self-correcting twin"}
    pv, rows = lambda p: "$<$0.001" if p < 0.001 else f"{p:.3f}", []
    for k in ("base|week|mappo-mpc", "base|week|mappo-smpc", "base|week|mappo-rule_retuned", "base|holiday|mappo-smpc") + tuple(f"{n}|{w}|{g}-smpc" for g in ("act:24", "careful") for w in ("week", "holiday") for n in net):
        v = C["tests"][k]
        n, w, q = k.split("|")
        a, b = q.rsplit("-", 1)
        rows.append(f"{lab[a][0].upper() + lab[a][1:]} $-$ {'plain twin' if a in ('act:24', 'careful') else lab[b]} & {net[n]}, {win[w]} & ${v['mean']:+.4f}$ & {pv(v['blocks_p'])} & {pv(v['squares_p'])} & {v['squares_same_sign']}/{C['units']} & ${v['neighbour_correlation']:.2f}$ \\\\")
    (OUT / "tab_audit.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")
    return mac


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    ps = J("paper_stats.json")
    mac = ""
    names = {"maddpg_shared": "Shared MADDPG (off-policy)", "ippo": "IPPO (shared actor)", "mappo": "MAPPO (neighbourhood critic)"}
    keys = {"maddpg_shared": "MADDPG", "ippo": "IPPO", "mappo": "MAPPO"}
    wkey = {"week": "Week", "holiday": "Hol"}

    # ---------------- controllers table (25 cells, two windows) ----------------
    rules = [("equal_split", "Equal split"), ("expert_current", "Expert rule, current demand"),
             ("expert_forecast", "Expert rule, TGNN forecast"), ("simple_tuned_current", "Tuned expert (2 targets), current"),
             ("simple_tuned_forecast", "Tuned expert (2 targets), TGNN"), ("rich_tuned_current", "Rich tuned expert (36 targets), current"),
             ("rich_tuned_forecast", "Rich tuned expert (36 targets), TGNN"), ("expert_oracle", "Expert rule, true next demand (oracle)")]
    rows = []
    for k, label in rules:
        w = np.mean(ps["rules"]["week"][k]["per_day"]); h = np.mean(ps["rules"]["holiday"][k]["per_day"])
        rows.append(f"{label} & {F3(w)} & {F3(h)} & --- & --- \\\\")
        mac += macro(f"rule{k.replace('_', '').replace('tuned', 'Tuned')}Week", F3(w)) + macro(f"rule{k.replace('_', '').replace('tuned', 'Tuned')}Hol", F3(h))
    mpc = J("mpc_baseline.json")
    mpc_rows = [("mpc_current", "MPC on the twin model, current demand"), ("mpc_forecast", "MPC on the twin model, TGNN forecast"),
                ("mpc_oracle", "MPC, true next demand (optimisation bound)")]
    rows.append("\\midrule")
    for k, label in mpc_rows:
        w = np.mean(mpc["windows"]["week"][k]["per_day"]); h = np.mean(mpc["windows"]["holiday"][k]["per_day"])
        rows.append(f"{label} & {F3(w)} & {F3(h)} & --- & --- \\\\")
        mac += macro(k.replace("_", "").replace("current", "Cur").replace("forecast", "Fc").replace("oracle", "Orc") + "Week", F3(w))
        mac += macro(k.replace("_", "").replace("current", "Cur").replace("forecast", "Fc").replace("oracle", "Orc") + "Hol", F3(h))
    mac += macro("mpcMs", f"{mpc['windows']['week']['decision_ms_per_step']:.0f}")
    tf = mpc["tuning"]["forecast"]["params"]
    mac += macro("mpcMarginE", f"{tf['m_e']:.2f}") + macro("mpcMarginU", f"{tf['m_u']:.2f}") + macro("mpcMarginM", f"{tf['m_m']:.2f}") + macro("mpcLam", f"{tf['lam']:.2f}")
    # paired per-day gain of every learner seed over the forecast MPC
    for wn in ("week", "holiday"):
        ref = np.array(mpc["windows"][wn]["mpc_forecast"]["per_day"])
        for fam in ("maddpg_shared", "ippo", "mappo"):
            runs = ps["controllers"][wn]["runs"].get(fam, [])
            if not runs:
                continue
            g = [float((np.array(x["per_day"]) - ref).mean()) for x in runs]
            mm, hh = ci(g)
            mac += macro(f"gm{keys[fam]}{wkey[wn]}", f"{mm:+.4f}") + macro(f"gmci{keys[fam]}{wkey[wn]}", f"{hh:.4f}")
            mac += macro(f"winsm{keys[fam]}{wkey[wn]}", int(np.sum(np.array(g) > 0)))
    rows.append("\\midrule")
    for fam in ("maddpg_shared", "ippo", "mappo"):
        if fam not in ps["controllers"]["week"]["summary"]:
            continue
        sw, sh = ps["controllers"]["week"]["summary"][fam], ps["controllers"]["holiday"]["summary"][fam]
        n = sw["reward"]["n"]
        rows.append(f"{names[fam]}, $n={n}$ & {pm(sw['reward']['mean'], sw['reward']['ci95'], 4)} & {pm(sh['reward']['mean'], sh['reward']['ci95'], 4)} & "
                    f"{sw['gain_over_rich']['mean']:+.4f} [{sw['seeds_beating_rich']}/{n}] & {sh['gain_over_rich']['mean']:+.4f} [{sh['seeds_beating_rich']}/{n}] \\\\")
        for wn, s in (("week", sw), ("holiday", sh)):
            K = keys[fam] + wkey[wn]
            if wn == "week":
                mac += macro(f"n{keys[fam]}", n)
            mac += macro(f"r{K}", f"{s['reward']['mean']:.4f}") + macro(f"ci{K}", f"{s['reward']['ci95']:.4f}") + macro(f"sd{K}", f"{s['reward']['sd']:.4f}")
            mac += macro(f"g{K}", f"{s['gain_over_rich']['mean']:+.4f}") + macro(f"gci{K}", f"{s['gain_over_rich']['ci95']:.4f}")
            mac += macro(f"gs{K}", f"{s['gain_over_simple']['mean']:+.4f}") + macro(f"wins{K}", s["seeds_beating_rich"])
            mac += macro(f"p{K}", f"{s['wilcoxon_p_gain_over_rich']:.3g}" if s["wilcoxon_p_gain_over_rich"] is not None else "n/a")
            mac += macro(f"days{K}", f"{s['days_seed_average_beats_rich']}/{s['days']}")
    (OUT / "tab_controllers.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")

    # ---------------- forecast value on both windows ----------------
    vrows = []
    for wn in ("week", "holiday"):
        r = ps["rules"][wn]
        fv = r["forecast_value"]
        cur, fc, orc = (np.mean(r[k]["per_day"]) for k in ("expert_current", "expert_forecast", "expert_oracle"))
        g = fv["paired_gain_forecast_over_current"]
        sla = lambda k: " / ".join(f"{r[k]['slice_sla_ok'][s]:.2f}" for s in ("eMBB", "URLLC", "mMTC"))
        vrows.append(f"{'Held-out week' if wn == 'week' else 'Holiday window'} & {F3(cur)} & {F3(fc)} & {F3(orc)} & {g['mean']:+.3f} $\\pm$ {g['ci95']:.3f} & "
                     f"{g['days_positive']}/{g['days']} & {100 * fv['gap_recovered']:.0f}\\% \\\\")
        K = wkey[wn]
        mac += macro(f"fvGain{K}", f"{g['mean']:+.3f}") + macro(f"fvGap{K}", f"{100 * fv['gap_recovered']:.0f}")
        mac += macro(f"fvDays{K}", f"{g['days_positive']}/{g['days']}")
        mac += macro(f"slaCur{K}", sla("expert_current")) + macro(f"slaFc{K}", sla("expert_forecast")) + macro(f"slaOrc{K}", sla("expert_oracle"))
    (OUT / "tab_value.tex").write_text("\n".join(vrows) + "\n", encoding="utf-8")

    # ---------------- forecast ablation ----------------
    fa = J("forecast_ablation.json")
    label = {"persistence": "Persistence", "same_time_yesterday": "Same time yesterday", "time_of_day_average": "Time-of-day average",
             "tgnn_v2": "City TGNN (full)", "no_graph": "\\quad without graph (GRU only)", "global_scale": "\\quad without per-cell scale",
             "core_only": "\\quad trained on the core only"}
    arows = []
    for k in ("persistence", "same_time_yesterday", "time_of_day_average", "tgnn_v2", "no_graph", "global_scale", "core_only"):
        if k not in fa["results"]["week"]["city_10000"]:
            continue
        cells = []
        for wn in ("week", "holiday"):
            res = fa["results"][wn]
            city = res["city_10000"][k]["better_than_persistence"]
            outer = res["outer_9600"][k]["better_than_persistence"]
            share = res["cells_beating_persistence"][k]
            cells.append(" & ".join(f"{100 * v:+.0f}" for v in city) + f" & {100 * outer[0]:+.0f} & {100 * share:.0f}")
            if k in ("tgnn_v2", "no_graph", "global_scale", "core_only"):
                kk = {"tgnn_v2": "Full", "no_graph": "NoGraph", "global_scale": "Global", "core_only": "Core"}[k]
                mac += macro(f"fa{kk}{wkey[wn]}", "/".join(f"{100 * v:+.0f}" for v in city))
                mac += macro(f"fa{kk}Cells{wkey[wn]}", f"{100 * share:.0f}")
                mac += macro(f"fa{kk}Outer{wkey[wn]}", f"{100 * outer[0]:+.0f}")
        arows.append(f"{label[k]} & " + " & ".join(cells) + " \\\\")
        if k == "time_of_day_average":
            arows.append("\\midrule")
    (OUT / "tab_ablation.tex").write_text("\n".join(arows) + "\n", encoding="utf-8")

    # ---------------- network size (9 / 25 / 100 cells) ----------------
    refs = J("marl_v2_scaling_refs.json")
    rich = J("marl_v2_tuned_expert_rich.json")
    srows = []
    for n, f in ((9, "marl_v2_best_9.json"), (25, None), (100, "marl_v2_best_100.json")):
        r = refs[str(n)]
        eq, cur, fc, orc = (np.mean(r[k]) for k in ("equal_split", "expert_current_default", "expert_forecast_default", "expert_oracle"))
        tuned = np.mean(r["expert_forecast_tuned"])
        rich_fc = rich[str(n)]["forecast"]["test_mean"]
        if f is None:
            runs = ps["controllers"]["week"]["runs"]["maddpg_shared"]
            means = [x["mean"] for x in runs]
        else:
            means = [s["test_mean"] for s in J(f)["seeds"].values()]
        m, h = ci(means) if len(means) > 1 else (means[0], float("nan"))
        single = [x["mean"] for x in J(f"marl_v2_scaling_{n}.json")["runs"] if x["config"].startswith("single")]
        marl_short = [x["mean"] for x in J(f"marl_v2_scaling_{n}.json")["runs"] if x["config"] == "marl"]
        marl_cell = f"{m:.3f} $\\pm$ {h:.3f}" if len(means) > 1 else f"{m:.3f}"
        srows.append(f"{n} & {F3(eq)} & {F3(cur)} & {F3(fc)} & {F3(tuned)} & {F3(rich_fc)} & {F3(orc)} & {F3(max(single))} & {marl_cell} ($n={len(means)}$) \\\\")
        mac += macro(f"gapRec{'ABC'[[9, 25, 100].index(n)]}", f"{100 * (fc - cur) / (orc - cur):.0f}")
        mac += macro(f"single{'ABC'[[9, 25, 100].index(n)]}", F3(max(single)))
        mac += macro(f"marlShort{'ABC'[[9, 25, 100].index(n)]}", F3(np.mean(marl_short)))
    (OUT / "tab_sizes.tex").write_text("\n".join(srows) + "\n", encoding="utf-8")

    # ---------------- gate decision quality (gate_eval.json) ----------------
    ge = J("gate_eval.json")
    glabel = {"maddpg_sigma_0.0": "MADDPG, $\\sigma=0$", "maddpg_sigma_0.5": "MADDPG, $\\sigma=0.5$", "maddpg_sigma_1.0": "MADDPG, $\\sigma=1$",
              "maddpg_sigma_2.0": "MADDPG, $\\sigma=2$", "equal_split": "Equal split"}
    grows = []
    pc = lambda x: f"{100 * x:.1f}"
    for k, lab in glabel.items():
        cells = []
        for wn in ("week", "holiday"):
            r = ge["windows"][wn][k]
            g = r["plain"]
            cells.append(f"{F3(r['without_gate'])} & {F3(g['reward'])} & {pc(g['approval_rate'])} & {pc(g['false_approval_rate'])} & {pc(g['false_rejection_rate'])}")
        grows.append(f"{lab} & " + " & ".join(cells) + " \\\\")
    (OUT / "tab_gate.tex").write_text("\n".join(grows) + "\n", encoding="utf-8")
    for wn in ("week", "holiday"):
        W = wkey[wn]
        mac += macro(f"gateFb{W}", F3(ge["windows"][wn]["fallback_alone"]))
        good = ge["windows"][wn]["maddpg_sigma_0.0"]
        for v, V in (("plain", "Plain"), ("conformal_0.05", "ConfA"), ("conformal_0.2", "ConfB")):
            mac += macro(f"gate{V}R{W}", F3(good[v]["reward"])) + macro(f"gate{V}Appr{W}", pc(good[v]["approval_rate"]))
            mac += macro(f"gate{V}FA{W}", pc(good[v]["false_approval_rate"])) + macro(f"gate{V}FR{W}", pc(good[v]["false_rejection_rate"]))
        mac += macro(f"gateNoGate{W}", F3(good["without_gate"]))
    mac += macro("confShiftA", f"{ge['conformal_shift']['0.05']:.3f}") + macro("confShiftB", f"{ge['conformal_shift']['0.2']:.3f}")

    # ---------------- robust statistics (stats_extra.json) ----------------
    se = J("stats_extra.json")
    for wn in ("week", "holiday"):
        for fam in ("maddpg_shared", "ippo", "mappo"):
            r = se[wn][fam]
            K = keys[fam] + wkey[wn]
            mac += macro(f"dz{K}", f"{r['cohens_dz']:.1f}") + macro(f"holm{K}", f"{r['wilcoxon_p_holm']:.3f}")
            mac += macro(f"iqmg{K}", f"{r['gain_iqm']:+.4f}") + macro(f"bootlo{K}", f"{r['gain_mean_ci_boot'][0]:+.4f}") + macro(f"boothi{K}", f"{r['gain_mean_ci_boot'][1]:+.4f}")
    inf = se["inference_ms_cpu_single_thread"]
    mac += macro("infSmall", f"{inf['25']:.2f}") + macro("infCity", f"{inf['10000']:.0f}")

    # ---------------- forecast-quality sweep (forecast_quality.json) ----------------
    fqp = ROOT / "reports" / "unified" / "forecast_quality.json"
    if fqp.exists():
        fq = J("forecast_quality.json")
        import matplotlib.pyplot as plt
        for wn in ("week", "holiday"):
            W = wkey[wn]
            r0, r1, r2 = (fq["windows"][wn][a] for a in ("0.0", "1.0", "2.0"))
            for key, M in (("expert_forecast", "Rule"), ("mpc_forecast", "Mpc")):
                mac += macro(f"fq{M}Zero{W}", F3(r0[key])) + macro(f"fq{M}One{W}", F3(r1[key])) + macro(f"fq{M}Two{W}", F3(r2[key]))
            for key, M in (("ippo", "Ippo"), ("mappo", "Mappo")):
                mac += macro(f"fq{M}Zero{W}", f"{r0[key]['mean']:.4f}") + macro(f"fq{M}One{W}", f"{r1[key]['mean']:.4f}") + macro(f"fq{M}Two{W}", f"{r2[key]['mean']:.4f}")
        plt.rcParams.update({"font.size": 8, "font.family": "serif"})
        fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.4), sharey=False)
        for ax, wn, title in zip(axes, ("week", "holiday"), ("Held-out week", "Holiday window")):
            al = [float(a) for a in fq["alphas"]]
            rr = fq["windows"][wn]
            ax.plot(al, [rr[str(a)]["expert_forecast"] for a in fq["alphas"]], "o-", ms=3, label="Expert rule")
            ax.plot(al, [rr[str(a)]["mpc_forecast"] for a in fq["alphas"]], "s-", ms=3, label="MPC")
            ax.plot(al, [rr[str(a)]["ippo"]["mean"] for a in fq["alphas"]], "^-", ms=3, label="IPPO (10 seeds)")
            ax.plot(al, [rr[str(a)]["mappo"]["mean"] for a in fq["alphas"]], "v-", ms=3, label="MAPPO (10 seeds)")
            ax.axvline(1.0, color="grey", lw=0.6, ls=":")
            ax.set_title(title); ax.set_xlabel(r"forecast error scale $a$ (0 = perfect, 1 = TGNN)"); ax.grid(alpha=0.3)
        axes[0].set_ylabel("mean daily reward"); axes[1].legend(fontsize=7, loc="lower left")
        fig.tight_layout(); fig.savefig(FIG / "forecast_quality.pdf"); plt.close(fig)

    # ---------------- forecasting baselines (forecast_baselines.json) ----------------
    if (REP / "forecast_baselines.json").exists():
        fb = J("forecast_baselines.json")["results"]
        flabel = {"seasonal_naive_day": "Seasonal naive (day)", "seasonal_naive_week": "Seasonal naive (week)",
                  "time_of_day_average": "Time-of-day average", "linear": "Ridge on lags", "lightgbm": "LightGBM",
                  "stid": "STID \\cite{shao2022stid}", "tgnn_v2": "TGNN (ours, recursive)"}
        fkey = {"seasonal_naive_day": "SnDay", "seasonal_naive_week": "SnWeek", "time_of_day_average": "Tod", "linear": "Ridge",
                "lightgbm": "Lgbm", "stid": "Stid", "tgnn_v2": "Tgnn"}
        hkey = {"h1": "One", "h3": "Three", "h6": "Six"}
        avg = lambda v: 100 * float(np.mean(v))
        # seeds 0-2 of every learned forecaster and Graph WaveNet (forecast_seeds.py), when available
        fs = J("forecast_seeds.json") if (REP / "forecast_seeds.json").exists() else None
        seedkey = {"linear": "linear", "lightgbm": "lightgbm", "stid": "stid", "gwn": "gwn", "tgnn_v2": "tgnn"}
        if fs and "gwn" in fs["seeds"]:
            flabel = {k: v for k, v in flabel.items() if k != "tgnn_v2"} | {"gwn": "Graph WaveNet \\cite{wu2019gwnet}", "tgnn_v2": flabel["tgnn_v2"]}
            fkey["gwn"] = "Gwn"
        # PatchTST and iTransformer (forecast_transformers.py), when evaluated over seeds
        for k, lab, K in (("patchtst", "PatchTST \\cite{nie2023patchtst}", "Patch"), ("itrans", "iTransformer \\cite{liu2024itransformer}", "Itr")):
            if fs and fs["seeds"].get(k, 0) > 1:
                flabel = {o: v for o, v in flabel.items() if o != "tgnn_v2"} | {k: lab, "tgnn_v2": flabel["tgnn_v2"]}
                fkey[k], seedkey[k] = K, k

        def fval(k, wn, h, reg):
            """(mean reduction %, sd over seeds % or None) averaged over the three slices."""
            if fs and k in seedkey and fs["seeds"].get(seedkey[k], 0) > 1:
                r = fs["results"][wn][h][seedkey[k]][reg]
                return 100 * r["slice_mean"], 100 * r["slice_mean_sd"]
            return avg(fb[wn][h][k][reg]["better_than_persistence"]), None

        cols = [(wn, reg) for wn in ("week", "holiday") for reg in ("city_10000", "center_900")]
        frows = []
        for k, lab in flabel.items():
            cells = []
            for wn, reg in cols:
                for h in ("h1", "h3", "h6"):
                    v, sd = fval(k, wn, h, reg)
                    best = max(fval(o, wn, h, reg)[0] for o in flabel)
                    txt = "$<{-}100$" if v < -100 else f"{v:.1f}"
                    txt = f"\\textbf{{{txt}}}" if round(v, 1) == round(best, 1) else txt
                    cells.append(txt + (f"{{\\tiny$\\pm${sd:.1f}}}" if sd is not None else ""))
            frows.append(f"{lab} & " + " & ".join(cells) + " \\\\")
        (OUT / "tab_fcbase.tex").write_text("\n".join(frows) + "\n", encoding="utf-8")
        if fs:
            mac += macro("fbSeeds", str(min(v for k, v in fs["seeds"].items())))
            for wn in ("week", "holiday"):
                W = wkey[wn]
                for h, H_ in hkey.items():
                    for k in seedkey:
                        if k in fkey and fs["seeds"].get(seedkey[k], 0) > 1:
                            r = fs["results"][wn][h][seedkey[k]]["city_10000"]
                            mac += macro(f"fbs{fkey[k]}{H_}{W}", "/".join(f"{100 * v:.0f}" for v in r["per_slice_mean"]))
                            mac += macro(f"fbsAvg{fkey[k]}{H_}{W}", f"{100 * r['slice_mean']:.1f}")
                            mac += macro(f"fbsSd{fkey[k]}{H_}{W}", f"{100 * r['slice_mean_sd']:.1f}")
        for wn in ("week", "holiday"):
            W = wkey[wn]
            for h, H_ in hkey.items():
                for k, K in fkey.items():
                    if k not in fb[wn][h]:
                        continue
                    r = fb[wn][h][k]["city_10000"]
                    mac += macro(f"fb{K}{H_}{W}", "/".join(f"{100 * v:.0f}" for v in r["better_than_persistence"]))
                    mac += macro(f"fbAvg{K}{H_}{W}", f"{avg(r['better_than_persistence']):.1f}")
                    mac += macro(f"fbCells{K}{H_}{W}", f"{100 * fb[wn][h]['cells_beating_persistence'][k]:.0f}")
                mac += macro(f"fbNrmsePers{H_}{W}", "/".join(f"{v:.2f}" for v in fb[wn][h]["persistence"]["city_10000"]["nrmse"]))
                mac += macro(f"fbNrmseTgnn{H_}{W}", "/".join(f"{v:.2f}" for v in fb[wn][h]["tgnn_v2"]["city_10000"]["nrmse"]))
                bk = max((k for k in fkey if k in fb[wn][h]), key=lambda k: avg(fb[wn][h][k]["city_10000"]["better_than_persistence"]))
                mac += macro(f"fbBest{H_}{W}", flabel[bk].split(" \\cite")[0])

    # ---------------- uncertainty-aware MPC (uq_mpc.json) ----------------
    pct3 = lambda v: "/".join(f"{100 * x:.0f}" for x in v)
    if (REP / "uq_mpc.json").exists():
        uq = J("uq_mpc.json")
        mac += macro("uqAlpha", "/".join(f"{a:.2f}" for a in uq["tuning"]["uq"]["params"]["a"]))
        mvp = uq["tuning"]["mpc_val"]["params"]
        mac += macro("mvMargins", f"{mvp['m_e']:.2f}/{mvp['m_u']:.2f}/{mvp['m_m']:.2f}")
        for wn in ("week", "holiday"):
            W, r = wkey[wn], uq["windows"][wn]
            mac += macro(f"uqMpc{W}", F3(np.mean(r["uq_mpc"]["per_day"]))) + macro(f"mpcVal{W}", F3(np.mean(r["mpc_val"]["per_day"])))
            mac += macro(f"uqDiff{W}", f"{r['uq_minus_mpc_val']['mean']:+.4f}") + macro(f"uqDays{W}", f"{r['uq_minus_mpc_val']['days_positive']}/{r['uq_minus_mpc_val']['days']}")
            mac += macro(f"uqCov{W}", pct3(r["coverage"]["uq_mpc"])) + macro(f"mvCov{W}", pct3(r["coverage"]["mpc_val"]))
            mac += macro(f"pfCov{W}", pct3(r["coverage"]["point_forecast"]))

    # ---------------- Graph WaveNet forecast in the loop (gwn_control.json) ----------------
    if (REP / "gwn_control.json").exists():
        gc = J("gwn_control.json")
        for wn in ("week", "holiday"):
            W, s = wkey[wn], gc["windows"][wn]["summary"]
            acc = gc["windows"][wn]["forecast_mse_reduction_vs_persistence_25cells"]
            mac += macro(f"gcAccTgnn{W}", pct3(acc["tgnn"])) + macro(f"gcAccGwn{W}", pct3(acc["gwn"]))
            for k, K in (("rule_fc", "Rule"), ("rule_tuned", "Tuned"), ("mpc", "Mpc"), ("ippo", "Ippo"), ("mappo", "Mappo")):
                mac += macro(f"gc{K}Gain{W}", f"{s[k]['gain']:+.4f}".replace("-0.0000", "+0.0000"))
                pos = (s[k]["days_positive"], s[k]["days"]) if "days" in s[k] else (s[k]["seeds_positive"], s[k]["seeds"])
                mac += macro(f"gc{K}Pos{W}", f"{pos[0]}/{pos[1]}")

    # ---------------- zero-shot city-scale control (city_control.json) ----------------
    if (REP / "city_control.json").exists():
        cc = J("city_control.json")
        regs_c = ("city_10000", "centre_900", "outer_9100", "block_25")
        clab = {"equal": "Equal split", "rule_now": "Expert rule, current demand", "rule_fc": "Expert rule, TGNN forecast",
                "rule_tuned": "Tuned rule, TGNN forecast", "mpc": "MPC, TGNN forecast", "ippo": "IPPO (10 seeds, zero-shot)",
                "mappo": "MAPPO (10 seeds, zero-shot)"}
        if (REP / "city_safe.json").exists():               # residual and constrained actors (city_safe.py), same days and cells
            csj = J("city_safe.json")["summary"]
            for fam, lab in (("resmappo", "Residual on tuned rule (10 seeds)"), ("lagmappo", "URLLC-constrained MAPPO (10 seeds)")):
                clab[fam] = lab
                for wn in ("week", "holiday"):
                    for r in regs_c:
                        cc["summary"][wn][r][fam] = {"mean": csj[wn][r][fam]["reward"], "sd": csj[wn][r][fam]["reward_sd"]}
        crows = []
        for k, lab in clab.items():
            cells = []
            for wn in ("week", "holiday"):
                S = cc["summary"][wn]
                for r in regs_c:
                    val = lambda kk: S[r][kk]["mean"] if isinstance(S[r][kk], dict) else S[r][kk]
                    v, best = val(k), max(val(kk) for kk in clab)
                    txt = f"{v:.3f}" + (f"{{\\tiny$\\pm${S[r][k]['sd']:.3f}}}" if isinstance(S[r][k], dict) else "")
                    cells.append(f"\\textbf{{{v:.3f}}}" + txt[5:] if abs(v - best) < 5e-5 else txt)
            crows.append(f"{lab} & " + " & ".join(cells) + " \\\\")
        (OUT / "tab_city.tex").write_text("\n".join(crows) + "\n", encoding="utf-8")
        for wn in ("week", "holiday"):
            W, S = wkey[wn], cc["summary"][wn]
            for r, R in (("city_10000", "City"), ("centre_900", "Centre"), ("outer_9100", "Outer"), ("block_25", "Block")):
                for k, K in (("equal", "Equal"), ("rule_tuned", "Tuned"), ("mpc", "Mpc")):
                    mac += macro(f"cc{K}{R}{W}", F3(S[r][k])) + macro(f"cc{K}{R}{W}Four", F4(S[r][k]))
                for fam, K in (("ippo", "Ippo"), ("mappo", "Mappo")):
                    mac += macro(f"cc{K}{R}{W}", F3(S[r][fam]["mean"])) + macro(f"cc{K}{R}{W}Four", F4(S[r][fam]["mean"]))
                    g = S[r][f"{fam}_gain_over_best_rule"]
                    mac += macro(f"cc{K}Gain{R}{W}", f"{g['mean']:+.4f}") + macro(f"cc{K}Pos{R}{W}", f"{g['seeds_positive']}/{g['seeds']}")
                    mac += macro(f"cc{K}Rule{R}{W}", clab[g["best_rule"]].lower())

    # ---------------- what-if stress tests (whatif.json) ----------------
    if (REP / "whatif.json").exists() and "seconds" in J("whatif.json"):
        wi = J("whatif.json")["results"]
        cols = [("flash", "reactive", "Fl", "Re"), ("flash", "informed", "Fl", "In"), ("outage", "reactive", "Ou", "Re"),
                ("outage", "informed", "Ou", "In"), ("degrade", "reactive", "De", "Re"), ("interfere", "reactive", "If", "Re")]
        wlab = {"equal": "Equal split", "rule_fc": "Expert rule, TGNN forecast", "rule_tuned": "Tuned rule, TGNN forecast",
                "mpc": "MPC, TGNN forecast", "ippo": "IPPO (10 seeds)", "mappo": "MAPPO (10 seeds)",
                "mappogate": "MAPPO + twin gate (10 seeds)", "capmappo": "Capacity-aware MAPPO (10 seeds)",
                "evmappo": "Event-trained MAPPO (10 seeds)", "resmappo": "Residual on the tuned rule (10 seeds)",
                "lagmappo": "URLLC-constrained MAPPO (10 seeds)", "resmpc": "Residual on the MPC (10 seeds)"}
        wlab = {k: v for k, v in wlab.items() if all(k in wi[sc][var]["summary"] for sc, var, _, _ in cols)}
        get = lambda S, k, f: S[k][f]["mean"] if isinstance(S[k][f], dict) else S[k][f]
        wrows = []
        for k, lab in wlab.items():
            cells = []
            for sc, var, _, _ in cols:
                S = wi[sc][var]["summary"]
                v, d = get(S, k, "reward"), get(S, k, "drop")
                best = max(get(S, kk, "reward") for kk in wlab)
                txt = f"{v:.3f}"
                cells.append((f"\\textbf{{{txt}}}" if abs(v - best) < 5e-5 else txt) + f"{{\\tiny\\,(${-d:+.3f}$)}}")
            wrows.append(f"{lab} & " + " & ".join(cells) + " \\\\")
        (OUT / "tab_whatif.tex").write_text("\n".join(wrows) + "\n", encoding="utf-8")
        for sc, var, S2, V2 in cols:
            S = wi[sc][var]["summary"]
            for k, K in (("equal", "Equal"), ("rule_fc", "Rule"), ("rule_tuned", "Tuned"), ("mpc", "Mpc"), ("ippo", "Ippo"), ("mappo", "Mappo"), ("mappogate", "Gate"), ("capmappo", "Cap"), ("evmappo", "Ev"), ("resmappo", "Res"), ("resevmappo", "ResEv"), ("lagmappo", "Lag"), ("reslagmappo", "ResLag"),
                         ("rule_tuned_floor", "TunedFl"), ("rule_e", "Re"), ("mappoe", "Me"), ("rese", "ResE"), ("resmpc", "ResMpc")):
                if k not in S:
                    continue
                mac += macro(f"wi{S2}{V2}{K}", F3(get(S, k, "reward"))) + macro(f"wi{S2}{V2}{K}Drop", F3(get(S, k, "drop")))
                mac += macro(f"wi{S2}{V2}{K}Urllc", f"{100 * get(S, k, 'urllc_sla'):.0f}")
            for fam, K in (("ippo", "Ippo"), ("mappo", "Mappo"), ("mappogate", "Gate"), ("capmappo", "Cap"), ("evmappo", "Ev"), ("resmappo", "Res"), ("resevmappo", "ResEv"), ("lagmappo", "Lag"), ("reslagmappo", "ResLag"),
                             ("mappoe", "Me"), ("rese", "ResE"), ("resmpc", "ResMpc")):
                if f"{fam}_vs_best" not in S:
                    continue
                g = S[f"{fam}_vs_best"]
                mac += macro(f"wi{S2}{V2}{K}Gain", f"{g['gain']:+.3f}") + macro(f"wi{S2}{V2}{K}GainAbs", f"{abs(g['gain']):.3f}") + macro(f"wi{S2}{V2}{K}Pos", f"{g['seeds_positive']}/{g['seeds']}")

    # ---------------- capacity-aware, event-trained actors (marl_v2_events.json) ----------------
    if (REP / "marl_v2_events.json").exists():
        ev = J("marl_v2_events.json")["summary"]
        for v, K in (("original", "Orig"), ("cap_events", "Cap"), ("events_only", "Ev")):
            mac += macro(f"ev{K}Week", F3(ev[v]["week"]["mean"])) + macro(f"ev{K}Events", F3(ev[v]["events"]["mean"]))
        runs = J("marl_v2_events.json")["runs"]
        worst_cap = min(r["events"] for r in runs["cap_events"].values())
        best_orig = max(r["events"] for r in runs["original"].values())
        mac += macro("evAllAbove", "every" if worst_cap > best_orig else "most")

    # ---------------- residual and URLLC-constrained actors (marl_v2_safe.json) ----------------
    if (REP / "marl_v2_safe.json").exists():
        sj = J("marl_v2_safe.json")
        sf, sr = sj["summary"], sj["runs"]
        slab = {"rule_tuned": "Tuned rule, TGNN forecast", "mappo": "MAPPO", "cap_events": "Capacity-aware, event-trained MAPPO",
                "res": "Residual on the tuned rule", "res_ev": "Residual, event-trained", "lag_ev": "URLLC-constrained, event-trained",
                "res_lag_ev": "Residual and constrained, event-trained"}
        skey = {"rule_tuned": "Tuned", "mappo": "Mappo", "cap_events": "Cap", "res": "Res", "res_ev": "ResEv", "lag_ev": "Lag", "res_lag_ev": "ResLag"}
        cols_s = ("week", "week_urllc", "events", "events_urllc")
        best_s = {c: max(sf[k][c]["mean"] for k in slab if k in sf) for c in cols_s}
        srows = []
        for k, lab in slab.items():
            if k not in sf:
                continue
            cells = []
            for c in cols_s:
                v, sd = sf[k][c]["mean"], sf[k][c]["sd"]
                txt = f"{100 * v:.1f}" if "urllc" in c else f"{v:.4f}"
                rounded_best = f"{100 * best_s[c]:.1f}" if "urllc" in c else f"{best_s[c]:.4f}"
                txt = f"\\textbf{{{txt}}}" if txt == rounded_best else txt
                if sf[k]["seeds"] > 1:
                    txt += f"{{\\tiny$\\pm${100 * sd:.1f}}}" if "urllc" in c else f"{{\\tiny$\\pm${sd:.4f}}}"
                cells.append(txt)
            # worst random-event episode (URLLC) and seeds above the best MAPPO seed under events
            worst = np.mean([min(r["events_urllc_per_ep"]) for r in sr[k].values()])
            cells.append(f"{100 * worst:.0f}")
            if "events_cvar90" in sf[k]:
                cv = {kk: sf[kk]["events_cvar90"]["mean"] for kk in slab if kk in sf}
                txt = f"{100 * sf[k]['events_cvar90']['mean']:.1f}"
                cells.append(f"\\textbf{{{txt}}}" if txt == f"{100 * min(cv.values()):.1f}" else txt)
            srows.append(f"{lab}{' (' + str(sf[k]['seeds']) + ' seeds)' if sf[k]['seeds'] > 1 else ''} & " + " & ".join(cells) + " \\\\")
            K = skey[k]
            mac += macro(f"sf{K}Week", f"{sf[k]['week']['mean']:.4f}") + macro(f"sf{K}Events", f"{sf[k]['events']['mean']:.4f}")
            mac += macro(f"sf{K}WeekUr", f"{100 * sf[k]['week_urllc']['mean']:.1f}") + macro(f"sf{K}EventsUr", f"{100 * sf[k]['events_urllc']['mean']:.1f}")
            mac += macro(f"sf{K}Worst", f"{100 * worst:.0f}")
            if "events_cvar90" in sf[k]:
                mac += macro(f"sf{K}Cvar", f"{100 * sf[k]['events_cvar90']['mean']:.1f}")
        (OUT / "tab_safe.tex").write_text("\n".join(srows) + "\n", encoding="utf-8")
        mac += macro("sfTarget", f"{100 * (1 - sj['d_urllc']):.1f}")
        for k, K in (("res_ev", "ResEv"), ("lag_ev", "Lag"), ("res_lag_ev", "ResLag"), ("res", "Res")):
            if k in sr and "mappo" in sr:
                above = sum(r["events"] > max(x["events"] for x in sr["mappo"].values()) for r in sr[k].values())
                mac += macro(f"sf{K}AboveMappo", f"{above}/{len(sr[k])}")

    # ---------------- residual actors under traffic-mix shift; event severity; city-scale safe actors ----------------
    if (REP / "marl_v2_safe_shift.json").exists():
        sh = J("marl_v2_safe_shift.json")
        for sc, S in (("growth_6g", "Gr"), ("massive_iot", "Iot")):
            for k, K in (("rule_tuned", "Tuned"), ("rule_retuned", "Retuned"), ("mappo", "Mappo"), ("cap_events", "Cap"), ("lag_ev", "Lag"),
                         ("res", "Res"), ("res_retuned_base", "ResRe"), ("res_lag_ev", "ResLag")):
                r = sh[sc]["summary"][k]
                mac += macro(f"sh{S}{K}", F3(r["reward"])) + macro(f"sh{S}{K}Ur", f"{100 * r['urllc']:.1f}")
    if (REP / "event_severity.json").exists():
        es = J("event_severity.json")
        mac += macro("sevRehearsal", f"{es['rehearsal_offered_load']:.1f}") + macro("sevTrainMean", f"{es['training_offered_load_mean']:.1f}")
        mac += macro("sevTrainMax", f"{es['training_offered_load_max']:.1f}") + macro("sevTrainN", str(es["training_outages"]))
    if (REP / "city_safe.json").exists():
        cs = J("city_safe.json")["summary"]
        for wn, W in (("week", "Week"), ("holiday", "Hol")):
            for reg, R in (("city_10000", "City"), ("centre_900", "Centre")):
                row = cs[wn][reg]
                mac += macro(f"cs{R}{W}Mpc", f"{row['mpc_ref']['reward']:.4f}") + macro(f"cs{R}{W}Tuned", f"{row['rule_tuned']['reward']:.4f}")
                for fam, K in (("mappo", "Mappo"), ("capmappo", "Cap"), ("resmappo", "Res"), ("lagmappo", "Lag"), ("reslagmappo", "ResLag")):
                    if fam in row:
                        mac += macro(f"cs{R}{W}{K}", f"{row[fam]['reward']:.4f}") + macro(f"cs{R}{W}{K}Ur", f"{100 * row[fam]['urllc']:.1f}")
                        if "gain_over_mpc" in row[fam]:
                            mac += macro(f"cs{R}{W}{K}VsMpc", f"{row[fam]['gain_over_mpc']:+.4f}")
                            mac += macro(f"cs{R}{W}{K}Above", f"{row[fam]['seeds_above_mappo']}/{row[fam]['seeds']}")

    # ---------------- residual on the MPC and on the energy rule (residual_plus.json, residual_plus_city.json) ----------------
    if (REP / "residual_plus.json").exists():
        rp = J("residual_plus.json")
        rs, rc = rp["summary"], rp["comparisons"]
        rlab = [("rule_tuned", "Tuned rule", "Tuned"), ("rule_tuned_floor", "\\quad with 1\\% floor", "TunedFl"),
                ("res", "\\quad + residual actor", "Res"), ("mpc", "MPC", "Mpc"), ("mpc_floor", "\\quad with 1\\% floor", "MpcFl"),
                ("res_mpc", "\\quad + residual actor", "ResMpc"), ("mappo", "MAPPO", "Mappo"),
                ("rule_e", "Energy rule ($u_e=0.5$)", "Re"), ("rule_e_floor", "\\quad with 1\\% floor", "ReFl"),
                ("res_e", "\\quad + residual actor", "ResE"), ("mappo_e", "Energy-aware MAPPO", "Me")]
        rcols = [("week", "reward", 4), ("holiday", "reward", 4), ("events", "reward", 4), ("events", "urllc", 1),
                 ("growth_6g", "reward", 3), ("massive_iot", "reward", 3), ("week", "saving", 1), ("holiday", "saving", 1)]
        fmt = lambda v, k, d: f"{100 * v:.{d}f}" if k in ("urllc", "saving") else f"{v:.{d}f}"
        best_r = {(t, k): max(rs[f][t][k]["mean"] for f, _, _ in rlab if f in rs) for t, k, _ in rcols if k != "saving"}
        rrows = []
        for f, lab, K in rlab:
            if f not in rs:
                continue
            cells = []
            for t, k, d in rcols:
                v = rs[f][t][k]["mean"]
                txt = fmt(v, k, d)
                if k != "saving" and txt == fmt(best_r[(t, k)], k, d):
                    txt = f"\\textbf{{{txt}}}"
                cells.append(txt)
            n = rs[f]["seeds"]
            rrows.append(f"{lab}{f' ({n})' if n > 1 else ''} & " + " & ".join(cells) + " \\\\")
            for t, T in (("week", "Week"), ("holiday", "Hol"), ("events", "Events"), ("growth_6g", "Gr"), ("massive_iot", "Iot")):
                mac += macro(f"rp{K}{T}", f"{rs[f][t]['reward']['mean']:.4f}") + macro(f"rp{K}{T}Ur", f"{100 * rs[f][t]['urllc']['mean']:.1f}")
                mac += macro(f"rp{K}{T}Save", f"{100 * rs[f][t]['saving']['mean']:.1f}")
            mac += macro(f"rp{K}Cvar", f"{100 * rs[f]['events']['cvar90']['mean']:.1f}")
            if f in ("mappo", "res_mpc"):
                rrows.append("\\midrule")
        (OUT / "tab_resplus.tex").write_text("\n".join(rrows) + "\n", encoding="utf-8")
        CK2 = {"res_mpc_vs_mpc": "ResMpcVsMpc", "res_mpc_vs_mpc_floor": "ResMpcVsMpcFl", "res_mpc_vs_mappo": "ResMpcVsMappo",
               "res_mpc_vs_res": "ResMpcVsRes", "res_vs_rule_tuned_floor": "ResVsTunedFl", "res_e_vs_rule_e_floor": "ResEVsReFl",
               "res_e_vs_mappo_e": "ResEVsMe", "res_e_vs_rule_e": "ResEVsRe", "res_e_vs_rule_tuned": "ResEVsTuned"}
        for k, K in CK2.items():
            if k not in rc:
                continue
            for t, T in (("week", "Week"), ("holiday", "Hol"), ("events", "Events"), ("growth_6g", "Gr"), ("massive_iot", "Iot")):
                g = rc[k][t]
                mac += macro(f"rp{K}{T}", f"{g['gain']['mean']:+.4f}") + macro(f"rp{K}{T}Ci", f"{g['gain']['ci95']:.4f}")
                mac += macro(f"rp{K}{T}Above", f"{g['seeds_above']}/{g['gain']['n']}")
        for w, W in (("week", "Week"), ("holiday", "Hol")):
            k = f"res_mpc_vs_mpc_days_{w}"
            if k in rc:
                mac += macro(f"rpResMpcDays{W}", f"{rc[k]['days_above']}/{rc[k]['days']}")
                if rc[k]["wilcoxon_p"] is not None:
                    mac += macro(f"rpResMpcP{W}", f"{rc[k]['wilcoxon_p']:.3f}" if rc[k]["wilcoxon_p"] >= 0.001 else "<0.001")
        # share of the residual-on-rule gain over the tuned rule that the 1% floor alone provides
        tg = rs["res"]["week"]["reward"]["mean"] - rs["rule_tuned"]["week"]["reward"]["mean"]
        fg = rs["rule_tuned_floor"]["week"]["reward"]["mean"] - rs["rule_tuned"]["week"]["reward"]["mean"]
        mac += macro("rpFloorShare", f"{100 * fg / tg:.0f}")
        mac += macro("rpBetaE", str(rp["beta_e"])) + macro("rpUE", str(rp["u_e"]))
    if (REP / "residual_plus_city.json").exists():
        pc = J("residual_plus_city.json")
        for reg, R in (("city_10000", "City"), ("centre_900", "Centre")):
            row = pc["summary"][reg]
            for f, K in (("rule_tuned", "Tuned"), ("rule_e", "Re"), ("rule_e_floor", "ReFl"), ("mappo", "Mappo"), ("mappo_e", "Me"), ("res_e", "ResE")):
                if f in row:
                    mac += macro(f"rpc{R}{K}Rew", f"{row[f]['reward']['mean']:.4f}") + macro(f"rpc{R}{K}Ur", f"{100 * row[f]['urllc']['mean']:.1f}")
                    mac += macro(f"rpc{R}{K}Save", f"{100 * row[f]['saving']['mean']:.1f}")
                    mac += macro(f"rpc{R}{K}MWh", f"{pc['always_on_MWh_week'] - row[f]['energy_MWh_week']['mean']:.0f}" if reg == "city_10000" else "")

    # ---------------- stochastic multi-step MPC (smpc.json, smpc_city.json) ----------------
    if (REP / "smpc.json").exists() and (REP / "residual_plus.json").exists():
        sm, rp = J("smpc.json"), J("residual_plus.json")
        R, rs = sm["results"], rp["summary"]
        ch = sm["chosen"]
        mac += macro("smKappa", f"{ch['smpc_h1']['kappa']:g}") + macro("smLam", f"{ch['smpc_h1']['lam']:g}")
        mac += macro("smHMulti", str(ch["smpc"]["H"])) + macro("smKappaMulti", f"{ch['smpc']['kappa']:g}") + macro("smS", str(sm["scenarios"]))
        for h, H in (("1", "One"), ("2", "Two"), ("3", "Three")):
            mac += macro(f"smVal{H}", f"{sm['val_by_h'][h]:.4f}")
        mac += macro("smValCe", f"{max(v['reward'] for v in sm['validation'] if v['params']['kappa'] == 0):.4f}")
        mac += macro("smValCeOne", f"{max(v['reward'] for v in sm['validation'] if v['params']['kappa'] == 0 and v['params']['H'] == 1):.4f}")
        if "decision_ms" in sm:
            mac += macro("smMs", f"{sm['decision_ms']['smpc_h1']:.0f}") + macro("smMsMulti", f"{sm['decision_ms']['smpc']:.0f}")
        smk = {"mpc": "Mpc", "mpc_val": "MpcVal", "ce_mpc": "Ce", "smpc_h1": "SOne", "smpc": "SMulti", "oracle_h1": "OrcOne", "oracle_h4": "OrcFour"}
        WT = (("week", "Week"), ("holiday", "Hol"), ("events", "Events"), ("growth_6g", "Gr"), ("massive_iot", "Iot"))
        for k, K in smk.items():
            for w, W in WT:
                if w in R[k]:
                    mac += macro(f"sm{K}{W}", f"{R[k][w]['reward']:.4f}") + macro(f"sm{K}{W}Ur", f"{100 * R[k][w]['urllc']:.1f}")
            if "events" in R[k]:
                mac += macro(f"sm{K}Cvar", f"{100 * R[k]['events']['cvar90']:.1f}")
        mac += macro("smOrcGainWeek", f"{R['oracle_h4']['week']['reward'] - R['oracle_h1']['week']['reward']:.4f}")
        # paired comparisons of the one-step stochastic MPC with the learners (seed mean per day / episode) and the MPC
        s1 = R["smpc_h1"]
        for fam, F_ in (("mappo", "Mappo"), ("res", "Res"), ("res_mpc", "ResMpc")):
            for w, W in WT[:3]:
                key = "per_ep" if w == "events" else "per_day"
                seeds = [np.array(v[w][key]) for v in rp["runs"][fam].values()]
                d = np.array(s1[w]["per"]) - np.mean(seeds, axis=0)
                pv = stats.wilcoxon(d).pvalue if np.any(d != 0) else 1.0
                mac += macro(f"smVs{F_}{W}", f"{d.mean():+.4f}") + macro(f"smVs{F_}{W}Pos", f"{int((d > 0).sum())}/{len(d)}")
                mac += macro(f"smVs{F_}{W}P", f"{pv:.3f}" if pv >= 0.001 else "<0.001")
                mac += macro(f"sm{F_}Above{W}", f"{sum(x.mean() > np.mean(s1[w]['per']) for x in seeds)}/{len(seeds)}")
        for w, W in WT[:3]:
            d = np.array(s1[w]["per"]) - np.array(R["mpc_val"][w]["per"])
            mac += macro(f"smVsMpcVal{W}", f"{d.mean():+.4f}") + macro(f"smVsMpcVal{W}Pos", f"{int((d > 0).sum())}/{len(d)}")
        rows = []
        lab = [("mpc", "MPC, margins tuned on training"), ("mpc_val", "MPC, margins tuned on validation"),
               ("ce_mpc", f"MPC, {ch['ce_mpc']['H']}-step, no margins"), ("smpc_h1", "Stochastic MPC, 1-step"),
               ("smpc", f"Stochastic MPC, {ch['smpc']['H']}-step"), None, ("rp:mappo", "MAPPO (10)"), ("rp:res", "Residual on tuned rule (10)"),
               None, ("oracle_h1", "Perfect information, 1-step"), ("oracle_h4", "Perfect information, 4-step")]
        cols = [("week", "reward"), ("holiday", "reward"), ("events", "reward"), ("events", "urllc"), ("events", "cvar90"),
                ("growth_6g", "reward"), ("massive_iot", "reward"), ("week", "urllc")]

        def val(k, w, m):
            if k.startswith("rp:"):
                f = k[3:]
                return rs[f][w][m]["mean"] if w in rs[f] and m in rs[f][w] else None
            return R[k][w].get(m) if w in R[k] else None
        cand = [x[0] for x in lab if x and not x[0].startswith("oracle")]
        best = {}
        for w, m in cols:
            vs = [v for v in (val(k, w, m) for k in cand) if v is not None]
            best[(w, m)] = min(vs) if m == "cvar90" else max(vs)
        for item in lab:
            if item is None:
                rows.append("\\midrule"); continue
            k, name = item
            cells = []
            for w, m in cols:
                v = val(k, w, m)
                if v is None:
                    cells.append("--"); continue
                txt = f"{100 * v:.1f}" if m in ("urllc", "cvar90") else f"{v:.4f}" if w in ("week", "holiday", "events") else f"{v:.3f}"
                bt = f"{100 * best[(w, m)]:.1f}" if m in ("urllc", "cvar90") else f"{best[(w, m)]:.4f}" if w in ("week", "holiday", "events") else f"{best[(w, m)]:.3f}"
                cells.append(f"\\textbf{{{txt}}}" if not k.startswith("oracle") and txt == bt else txt)
            rows.append(f"{name} & " + " & ".join(cells) + " \\\\")
        (OUT / "tab_smpc.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")
    if (REP / "smpc_city.json").exists():
        sc = J("smpc_city.json")["summary"]
        for wn, W in (("week", "Week"), ("holiday", "Hol")):
            for reg, G in (("city_10000", "City"), ("centre_900", "Centre"), ("block_25", "Block")):
                r = sc[wn][reg]
                mac += macro(f"smc{G}{W}", f"{r['smpc']:.4f}") + macro(f"smc{G}{W}Mpc", f"{r['mpc']:.4f}") + macro(f"smc{G}{W}Mappo", f"{r['mappo']:.4f}")
                mac += macro(f"smc{G}{W}Ur", f"{100 * r['smpc_urllc']:.2f}") + macro(f"smc{G}{W}MappoBelow", r["mappo_seeds_below_smpc"])
                mac += macro(f"smc{G}{W}DaysVsMpc", f"{r['smpc_minus_mpc_days_positive']}/{7 if wn == 'week' else 9}")

    # ---------------- stochastic MPC distilled into the shared actor (smpc_distill.json) ----------------
    WT5 = (("week", "Week"), ("holiday", "Hol"), ("events", "Events"), ("growth_6g", "Gr"), ("massive_iot", "Iot"))
    if (REP / "smpc_distill.json").exists() and (REP / "smpc.json").exists() and (REP / "residual_plus.json").exists():
        sd, sm1, rp = J("smpc_distill.json"), J("smpc.json")["results"]["smpc_h1"], J("residual_plus.json")["summary"]
        S_ = sd["summary"]
        mac += macro("sdSeeds", S_["ft"]["seeds"])
        for k, K in (("bc", "Bc"), ("ft", "Ft"), ("mu", "Mu")):
            if k not in S_:
                continue
            vals = [r["val"] for r in sd["runs"][k].values()]
            mac += macro(f"sd{K}Val", f"{np.mean(vals):.4f}")
            for w, W in WT5:
                x = S_[k][w]
                mac += macro(f"sd{K}{W}", f"{x['reward']['mean']:.4f}") + macro(f"sd{K}{W}Ci", f"{x['reward']['ci95']:.4f}")
                mac += macro(f"sd{K}{W}Ur", f"{100 * x['urllc']['mean']:.1f}")
                above = sum(r[w]["reward"] > sm1[w]["reward"] for r in sd["runs"][k].values())
                mac += macro(f"sd{K}Above{W}", f"{above}/{S_[k]['seeds']}")
                if f"{k}_vs_smpc_{w}" in sd["comparisons"]:
                    for o, O_ in (("smpc", "Mpc"), ("mappo", "Mappo")):
                        c = sd["comparisons"][f"{k}_vs_{o}_{w}"]
                        mac += macro(f"sd{K}Vs{O_}{W}", f"{c['mean']:+.4f}") + macro(f"sd{K}Vs{O_}{W}Pos", f"{c['pos']}/{c['n']}")
                if k == "ft" and f"ft_vs_mu_{w}" in sd["comparisons"]:
                    c = sd["comparisons"][f"ft_vs_mu_{w}"]
                    mac += macro(f"sdFtVsMu{W}", f"{c['mean']:+.4f}") + macro(f"sdFtVsMu{W}Pos", f"{c['pos']}/{c['n']}")
            mac += macro(f"sd{K}Cvar", f"{100 * S_[k]['events']['cvar90']['mean']:.1f}")
        # paired over days / episodes (seed means): the fine-tuned distilled actor against every other learner
        rr = J("residual_plus.json")["runs"]
        oth = {"Mappo": rr["mappo"], "Res": rr["res"], "Mu": sd["runs"].get("mu"), "Long": J("budget.json")["runs"]["long"] if (REP / "budget.json").exists() else None}
        for O_, runs_ in oth.items():
            for w, W in WT5:
                kk = "per" if O_ in ("Mu", "Long") else "per_ep" if w == "events" else "per_day"
                if runs_ is None or kk not in next(iter(runs_.values())).get(w, {}):
                    continue
                d = np.mean([v[w]["per"] for v in sd["runs"]["ft"].values()], axis=0) - np.mean([v[w][kk] for v in runs_.values()], axis=0)
                pv = stats.wilcoxon(d).pvalue
                mac += macro(f"sdGap{O_}{W}", f"{d.mean():+.4f}") + macro(f"sdGap{O_}{W}Pos", f"{int((d > 0).sum())}/{len(d)}")
                mac += macro(f"sdGap{O_}{W}P", f"{pv:.3f}")
        ftw = [v["week"]["reward"] for v in sd["runs"]["ft"].values()]
        mac += macro("sdFtWeekMin", f"{min(ftw):.4f}") + macro("sdFtWeekMax", f"{max(ftw):.4f}")
        mac += macro("sdMappoWeekMax", f"{max(v['week']['reward'] for v in rr['mappo'].values()):.4f}")
        mac += macro("sdResWeekMax", f"{max(v['week']['reward'] for v in rr['res'].values()):.4f}")
        if (REP / "smpc_distill_city.json").exists():
            dc = J("smpc_distill_city.json")["summary"]
            for wn, W in (("week", "Week"), ("holiday", "Hol")):
                for reg, G in (("city_10000", "City"), ("centre_900", "Centre"), ("block_25", "Block")):
                    for k, K in (("bc", "Bc"), ("ft", "Ft"), ("mu", "Mu")):
                        if k in dc[wn][reg]:
                            x = dc[wn][reg][k]
                            mac += macro(f"sdc{G}{W}{K}", f"{x['reward']:.4f}") + macro(f"sdc{G}{W}{K}AboveMappo", f"{x['seeds_above_mappo_mean']}/{x['seeds']}")
                            mac += macro(f"sdc{G}{W}{K}DaysVsMappo", f"{x['days_above_mappo']}/{x['days']}")
        cols = [("week", "reward"), ("holiday", "reward"), ("events", "reward"), ("events", "urllc"), ("events", "cvar90"),
                ("growth_6g", "reward"), ("massive_iot", "reward"), ("week", "urllc")]
        n_ = S_["ft"]["seeds"]
        bl = mx = None
        if (REP / "smpc_mix.json").exists():            # taught on random traffic mixes
            mj, names = J("smpc_mix.json"), {"mixft": "Ft", "mixbc": "Bc", "mixmu": "Mu", "ft": "Ft", "smpc": "Mpc"}
            mx = mj["summary"]
            for k in ("mixbc", "mixft", "mixmu"):
                for w, W in WT5:
                    x = mx[k][w]
                    mac += macro(f"mx{names[k]}{W}", f"{x['reward']['mean']:.4f}") + macro(f"mx{names[k]}{W}Ci", f"{x['reward']['ci95']:.4f}")
                    mac += macro(f"mx{names[k]}{W}Ur", f"{100 * x['urllc']['mean']:.1f}")
                mac += macro(f"mx{names[k]}Cvar", f"{100 * mx[k]['events']['cvar90']['mean']:.1f}")
            for key, c in mj["comparisons"].items():
                a_, _, b_, w = key.split("_", 3)
                nm = f"mx{names[a_]}Vs{names[b_]}{dict(WT5)[w]}"
                mac += macro(nm, f"{c['mean']:+.4f}") + macro(nm + "Pos", f"{c['pos']}/{c['n']}") + macro(nm + "P", f"{c['p']:.3f}")
            for w, W in (("growth_6g", "Gr"), ("massive_iot", "Iot")):   # share of the teacher's advantage over MAPPO that survives
                m0 = rp["mappo"][w]["reward"]["mean"]
                for K, v in (("Plain", S_["ft"][w]["reward"]["mean"]), ("Mix", mx["mixft"][w]["reward"]["mean"])):
                    mac += macro(f"mxKept{K}{W}", f"{100 * (v - m0) / (sm1[w]['reward'] - m0):.0f}")
        if (REP / "smpc_mix_city.json").exists():
            cj = J("smpc_mix_city.json")["summary"]
            for wn, W in (("week", "Week"), ("holiday", "Hol")):
                for reg, G in (("city_10000", "City"), ("centre_900", "Centre")):
                    for k, K in (("mixft", "Ft"), ("mixmu", "Mu")):
                        mac += macro(f"mxc{G}{W}{K}", f"{cj[wn][reg][k]['reward']:.4f}") + macro(f"mxc{G}{W}{K}Ur", f"{100 * cj[wn][reg][k]['urllc']:.2f}")
        if (REP / "budget.json").exists():
            br = J("budget.json")["runs"]["long"].values()
            bl = {w: {q: float(np.mean([v[w][q] for v in br])) for q in ("reward", "urllc", "cvar90") if q in next(iter(br))[w]} for w, _ in WT5}
        src = [("Stochastic MPC, 1-step (teacher)", lambda w, q: sm1[w][q]), (f"Distilled actor ({n_})", lambda w, q: S_["bc"][w][q]["mean"]),
               (f"Distilled, then fine-tuned ({n_})", lambda w, q: S_["ft"][w][q]["mean"]),
               *([("Distilled, random mixes (10)", lambda w, q: mx["mixft"][w][q]["mean"])] if mx else []),
               ("MAPPO (10)", lambda w, q: rp["mappo"][w][q]["mean"]),
               *([(f"MAPPO + recent level ({S_['mu']['seeds']})", lambda w, q: S_["mu"][w][q]["mean"])] if "mu" in S_ else []),
               *([("MAPPO, $4\\times$ budget (10)", lambda w, q: bl[w][q])] if bl else []),
               *([("MAPPO + level, random mixes (10)", lambda w, q: mx["mixmu"][w][q]["mean"])] if mx else []),
               ("Residual on tuned rule (10)", lambda w, q: rp["res"][w][q]["mean"])]

        def show(w, q, v):
            return f"{100 * v:.1f}" if q in ("urllc", "cvar90") else f"{v:.4f}" if w in ("week", "holiday", "events") else f"{v:.3f}"
        txt = [[show(w, q, f(w, q)) for w, q in cols] for _, f in src]
        bestc = [(min if q == "cvar90" else max)((r[j] for r in txt), key=float) for j, (_, q) in enumerate(cols)]
        (OUT / "tab_distill.tex").write_text("".join(
            f"{name} & " + " & ".join(f"\\textbf{{{v}}}" if v == bestc[j] else v for j, v in enumerate(r)) + " \\\\\n"
            for (name, _), r in zip(src, txt)), encoding="utf-8")

    # ---------------- the combined actor (combined.json, combined_city.json, whatif_combined.json) ----------------
    if (REP / "combined.json").exists():
        cb = J("combined.json")
        cs_, sm1, rp = cb["summary"], J("smpc.json")["results"]["smpc_h1"], J("residual_plus.json")["summary"]
        names = {"one": "One", "oneres": "OneRes", "onedir": "OneDir", "onebc": "OneBc", "onegate": "Gate"}
        for k, K in names.items():
            for w, W in WT5:
                x = cs_[k][w]
                mac += macro(f"cb{K}{W}", f"{x['reward']['mean']:.4f}") + macro(f"cb{K}{W}Ci", f"{x['reward']['ci95']:.4f}")
                mac += macro(f"cb{K}{W}Ur", f"{100 * x['urllc']['mean']:.1f}")
            mac += macro(f"cb{K}Cvar", f"{100 * cs_[k]['events']['cvar90']['mean']:.1f}")
        for key, c in cb["comparisons"].items():
            _, _, b_, w = key.split("_", 3)
            nm = "cbVs" + {"smpc": "Mpc", "mappo": "Mappo", "res": "Res", "oneres": "OneRes", "onedir": "OneDir"}[b_] + dict(WT5)[w]
            mac += macro(nm, f"{c['mean']:+.4f}") + macro(nm + "Pos", f"{c['pos']}/{c['n']}") + macro(nm + "P", "<0.001" if c["p"] < 0.001 else f"{c['p']:.3f}")
        cols = [("week", "reward"), ("holiday", "reward"), ("events", "reward"), ("events", "urllc"), ("events", "cvar90"),
                ("growth_6g", "reward"), ("massive_iot", "reward"), ("week", "urllc")]
        mx = J("smpc_mix.json")["summary"]
        src = [("\\textbf{Combined actor} (10)", lambda w, q: cs_["one"][w][q]["mean"]), ("\\quad without the teacher (10)", lambda w, q: cs_["oneres"][w][q]["mean"]),
               ("\\quad without the rule (10)", lambda w, q: cs_["onedir"][w][q]["mean"]), ("\\quad cloned, not fine-tuned (10)", lambda w, q: cs_["onebc"][w][q]["mean"]),
               ("\\quad behind the twin gate (10)", lambda w, q: cs_["onegate"][w][q]["mean"]),
               ("Distilled, random mixes (10)", lambda w, q: mx["mixft"][w][q]["mean"]), ("Residual on tuned rule (10)", lambda w, q: rp["res"][w][q]["mean"]),
               ("MAPPO (10)", lambda w, q: rp["mappo"][w][q]["mean"]), ("Stochastic MPC, 1-step", lambda w, q: sm1[w][q])]

        def show(w, q, v):
            return f"{100 * v:.1f}" if q in ("urllc", "cvar90") else f"{v:.4f}" if w in ("week", "holiday", "events") else f"{v:.3f}"
        txt = [[show(w, q, f(w, q)) for w, q in cols] for _, f in src]
        bestc = [(min if q == "cvar90" else max)((r[j] for r in txt), key=float) for j, (_, q) in enumerate(cols)]
        (OUT / "tab_combined.tex").write_text("".join(
            f"{name} & " + " & ".join(f"\\textbf{{{v}}}" if v == bestc[j] else v for j, v in enumerate(r)) + " \\\\\n"
            for (name, _), r in zip(src, txt)), encoding="utf-8")
    if (REP / "combined_city.json").exists():
        cc_ = J("combined_city.json")["summary"]
        for wn, W in (("week", "Week"), ("holiday", "Hol")):
            for reg, G in (("city_10000", "City"), ("centre_900", "Centre")):
                for k, K in (("one", "One"), ("oneres", "OneRes"), ("onedir", "OneDir"), ("onegate", "Gate")):
                    x = cc_[wn][reg][k]
                    mac += macro(f"cbc{G}{W}{K}", f"{x['reward']:.4f}") + macro(f"cbc{G}{W}{K}Ur", f"{100 * x['urllc']:.2f}")
                    mac += macro(f"cbc{G}{W}{K}AboveMpc", f"{x['seeds_above_smpc']}/{x['seeds']}") + macro(f"cbc{G}{W}{K}AboveMappo", f"{x['seeds_above_mappo_mean']}/{x['seeds']}")
    if (REP / "whatif_combined.json").exists():
        wc = J("whatif_combined.json")["results"]
        evs = [("flash", "reactive", "Flash crowd, unplanned", "FlRe"), ("flash", "informed", "Flash crowd, planned", "FlIn"), ("outage", "reactive", "Site outage, unplanned", "OuRe"),
               ("outage", "informed", "Site outage, planned", "OuIn"), ("degrade", "reactive", "Capacity loss", "De"), ("interfere", "reactive", "Interference spike", "If")]
        fams = [("rule_tuned", "Tuned"), ("mpc", "Mpc"), ("smpc", "Smpc"), ("mappo", "Mappo"), ("resmappo", "Res"), ("mixft", "Mix"), ("oneres", "OneRes"), ("onedir", "OneDir"), ("one", "One"), ("onegate", "Gate")]
        rows = []
        for ev, va, label, E_ in evs:
            sw = wc[ev][va]["summary"]
            g = {k: {q: (sw[k][q]["mean"] if isinstance(sw[k][q], dict) else sw[k][q]) for q in ("reward", "urllc_sla")} for k, _ in fams}
            br, bu = max(round(v["reward"], 3) for v in g.values()), max(round(100 * v["urllc_sla"], 1) for v in g.values())
            cells = []
            for k, K in fams:
                r_, u_ = round(g[k]["reward"], 3), round(100 * g[k]["urllc_sla"], 1)
                mac += macro(f"cw{E_}{K}", f"{g[k]['reward']:.3f}") + macro(f"cw{E_}{K}Ur", f"{u_:.1f}")
                cells.append((f"\\textbf{{{r_:.3f}}}" if r_ == br else f"{r_:.3f}") + " / " + (f"\\textbf{{{u_:.1f}}}" if u_ == bu else f"{u_:.1f}"))
            rows.append(f"{label} & " + " & ".join(cells) + " \\\\\n")
        (OUT / "tab_whatif_combined.tex").write_text("".join(rows), encoding="utf-8")

    # ---------------- four times the MAPPO training budget (budget.json) ----------------
    if (REP / "budget.json").exists():
        bg = J("budget.json")
        mac += macro("bgSeeds", bg["summary"]["long"]["seeds"])
        for w, W in WT5 + (("val", "Val"),):
            g = bg["paired_long_minus_short"][w]
            mac += macro(f"bgGain{W}", f"{g['gain']['mean']:+.4f}") + macro(f"bgGain{W}Ci", f"{g['gain']['ci95']:.4f}")
            mac += macro(f"bgPos{W}", f"{g['seeds_positive']}/{g['gain']['n']}")
            for k, K in (("short", "Short"), ("long", "Long")):
                x = bg["summary"][k][w]
                mac += macro(f"bg{K}{W}", f"{(x if w == 'val' else x['reward'])['mean']:.4f}")
        mac += macro("bgBestEp", f"{np.median(list(bg['best_episode'].values())):,.0f}".replace(",", "{,}"))

    # ---------------- energy-aware slicing (energy.json, energy_city.json) ----------------
    if (REP / "energy.json").exists():
        en = J("energy.json")
        P = lambda r, K: macro(f"{K}Save", f"{100 * r['saving']:.1f}") + macro(f"{K}Rew", F3(r["reward"])) + macro(f"{K}Ur", f"{100 * r['urllc_sla']:.1f}")
        mac += P(en["points"]["mappo"], "enMappo") + P(en["points"]["mpc"], "enMpc") + P(en["points"]["rule_tuned"], "enTuned")
        for b, B in (("0.05", "B"), ("0.1", "C"), ("0.2", "D"), ("0.4", "E")):
            mac += P(en["curves"]["mappo_e"][b], f"enMe{B}") + P(en["curves"]["mpc_e"][b], f"enPe{B}")
        for u, U in (("0.65", "A"), ("0.5", "B"), ("0.4", "C")):
            mac += P(en["curves"]["rule_e"][u], f"enRe{U}")
        mac += macro("enPon", f"{en['power_model']['P_on_W']:.0f}") + macro("enPfloor", f"{en['power_model']['P_floor_W']:.0f}")
    if (REP / "energy_city.json").exists():
        ec = J("energy_city.json")
        rows = {}
        for name, r in ec["controllers"].items():
            fam = name.rsplit("_s", 1)[0] if name.startswith("mappo") else name
            rows.setdefault(fam, []).append(r["city_10000"])
        avg = {f: {k: float(np.mean([x[k] for x in v])) for k in v[0]} for f, v in rows.items()}
        me = avg[f"mappo_e{ec['beta']}"]
        mac += macro("ecBeta", str(ec["beta"])) + macro("ecAlwaysOn", f"{ec['always_on_MWh_week']:,.0f}".replace(",", "{,}"))
        mac += macro("ecSave", f"{100 * me['saving']:.1f}") + macro("ecSaveMWh", f"{ec['always_on_MWh_week'] - me['energy_MWh_week']:.0f}")
        mac += macro("ecRew", F3(me["reward"])) + macro("ecUr", f"{100 * me['urllc_sla']:.1f}")
        mac += macro("ecMappoRew", F3(avg["mappo"]["reward"])) + macro("ecMappoUr", f"{100 * avg['mappo']['urllc_sla']:.1f}")
        mac += macro("ecRuleSave", f"{100 * avg['rule_e_0.5']['saving']:.1f}") + macro("ecRuleRew", F3(avg["rule_e_0.5"]["reward"]))
        mac += macro("ecRuleUr", f"{100 * avg['rule_e_0.5']['urllc_sla']:.1f}")
        mac += macro("ecYearGWh", f"{52 * (ec['always_on_MWh_week'] - me['energy_MWh_week']) / 1000:.1f}")

    # ---------------- what the policy looks at (policy_explain.json) ----------------
    if (REP / "policy_explain.json").exists():
        pe = J("policy_explain.json")
        ps_ = pe["summary"]
        for fam, K in (("ippo", "Ippo"), ("mappo", "Mappo")):
            for g, G in (("demand", "Demand"), ("prev_action", "Prev"), ("prev_sla", "Sla"), ("own_load", "Load"),
                         ("nbr_load", "Nbr"), ("time", "Time"), ("forecast", "Fc")):
                mac += macro(f"pe{K}{G}", F3(ps_[fam]["occlusion"][g]["mean"]))
            mac += macro(f"pe{K}Persist", F3(ps_[fam]["forecast_as_persistence"]["mean"]))
            mac += macro(f"pe{K}Oracle", F3(-ps_[fam]["forecast_as_oracle"]["mean"]))

    # ---------------- fixed results quoted in the text ----------------
    fc2 = J("forecast_city_v2.json")["regions"]
    mac += macro("cityGain", "/".join(f"{100 * v:.0f}" for v in fc2["city_10000"]["tgnn_v2"]["better_than_persistence"]))
    mac += macro("outerGain", "/".join(f"{100 * v:.0f}" for v in fc2["outer_9600"]["tgnn_v2"]["better_than_persistence"]))
    gate = J("marl_v2_gate.json")
    mac += macro("gateFallback", F3(gate["fallback_alone"]))
    sw = J("simu5g_sweep.json")
    mac += macro("simuKnee", f"{100 * sw['knee_header_fix']:.0f}")          # the sweep repeated on the corrected simulator build
    mac += macro("surrKnee", f"{100 * sw['knee_p95_doubles_at_utilisation']['surrogate']:.0f}")
    mac += macro("simuRho", f"{sw['spearman_header_fix']:.2f}")
    mac += packet_section() + robust_section() + other_section() + self_section() + alarm_section() + again_section() + region_section() + audit_section()
    (OUT / "numbers.tex").write_text("% generated by src/unified/paper_numbers.py -- do not edit\n" + mac, encoding="utf-8")
    survey = ROOT / "papers" / "survey" / "generated"
    survey.mkdir(parents=True, exist_ok=True)
    (survey / "numbers.tex").write_text((OUT / "numbers.tex").read_text(encoding="utf-8"), encoding="utf-8")

    # ---------------- figures ----------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "font.family": "serif"})
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.4), sharey=False)
    colors = {"maddpg_shared": "#4C72B0", "ippo": "#DD8452", "mappo": "#55A868"}
    for ax, wn in zip(axes, ("week", "holiday")):
        runs = ps["controllers"][wn]["runs"]
        for i, fam in enumerate(("maddpg_shared", "ippo", "mappo")):
            if fam not in runs:
                continue
            g = [x["gain_over_rich"] for x in runs[fam]]
            ax.scatter(np.full(len(g), i) + np.random.default_rng(i).uniform(-0.12, 0.12, len(g)), g, s=12, color=colors[fam], alpha=0.8)
            m, h = ci(g)
            ax.errorbar(i + 0.3, m, yerr=h, fmt="o", color="k", ms=3, capsize=2, lw=0.8)
        ax.axhline(0, color="0.4", lw=0.6, ls="--")
        ax.set_xticks(range(3)); ax.set_xticklabels(["Shared\nMADDPG", "IPPO", "MAPPO"])
        ax.set_title({"week": "Held-out week (16-22 Dec)", "holiday": "Holiday window (23-31 Dec)"}[wn])
        ax.set_ylabel("Reward gain over rich tuned expert")
        ax.grid(axis="y", lw=0.3, alpha=0.5)
    fig.tight_layout()
    fig.savefig(FIG / "controllers_seeds.pdf"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    order = [k for k in ("tgnn_v2", "no_graph", "global_scale", "core_only") if k in fa["results"]["week"]["city_10000"]]
    short = {"tgnn_v2": "Full", "no_graph": "No graph", "global_scale": "Global\nscale", "core_only": "Core-only\ntraining"}
    x = np.arange(len(order)); wbar = 0.13
    for j, (wn, hatch) in enumerate((("week", ""), ("holiday", "///"))):
        for s, col in enumerate(("#4C72B0", "#DD8452", "#55A868")):
            vals = [100 * fa["results"][wn]["city_10000"][k]["better_than_persistence"][s] for k in order]
            ax.bar(x + (j * 3 + s - 2.5) * wbar, np.maximum(vals, -60), wbar, color=col, hatch=hatch, edgecolor="white", lw=0.3,
                   label=f"{['eMBB', 'URLLC', 'mMTC'][s]}" if j == 0 else None)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xticks(x); ax.set_xticklabels([short[k] for k in order])
    ax.set_ylabel("MSE reduction vs persistence (%)")
    ax.legend(fontsize=6, ncol=3, loc="lower left")
    ax.set_title("City-wide; plain = week, hatched = holiday", fontsize=7)
    fig.tight_layout(); fig.savefig(FIG / "forecast_ablation.pdf"); plt.close(fig)

    if (REP / "policy_explain.json").exists():
        pe = J("policy_explain.json")
        groups = list(pe["groups"])
        glab = {"demand": "Current\ndemand", "prev_action": "Previous\naction", "prev_sla": "Previous\nSLA", "own_load": "Own\nload",
                "nbr_load": "Neighbour\nload", "time": "Time of\nday", "forecast": "Forecast"}
        fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.5), gridspec_kw={"width_ratios": [1.7, 1]})
        ax = axes[0]
        cats = groups + ["fc_persist"]
        x = np.arange(len(cats))
        for j, (fam, col) in enumerate((("ippo", "#4C72B0"), ("mappo", "#DD8452"))):
            rows = [r for k, r in pe["seeds"].items() if k.startswith(fam)]
            vals = [[r["occlusion"][g] for r in rows] for g in groups] + [[r["forecast_as_persistence"] for r in rows]]
            ax.bar(x + (j - 0.5) * 0.38, [np.mean(v) for v in vals], 0.38, yerr=[np.std(v, ddof=1) for v in vals],
                   color=col, label=fam.upper(), capsize=1.5, error_kw={"lw": 0.6})
        ax.axhline(0, color="k", lw=0.6)
        short_ = {"demand": "Demand", "prev_action": "Prev.\naction", "prev_sla": "Prev.\nSLA", "own_load": "Own\nload",
                  "nbr_load": "Nbr.\nload", "time": "Time\nof day", "forecast": "Fore-\ncast"}
        ax.set_xticks(x); ax.set_xticklabels([short_[g] for g in groups] + ["Fc. :=\ncurrent"], fontsize=6.5)
        ax.set_ylabel("Reward lost when hidden"); ax.legend(fontsize=7); ax.grid(axis="y", lw=0.3, alpha=0.5)
        ax.set_title("(a) Occlusion at run time, held-out week", fontsize=8)
        ax = axes[1]
        S = np.array(pe["summary"]["mappo"]["sensitivity"])
        im = ax.imshow(S, cmap="Purples", aspect="auto")
        ax.set_yticks(range(len(groups))); ax.set_yticklabels([glab[g].replace("\n", " ") for g in groups], fontsize=6.5)
        ax.set_xticks(range(4)); ax.set_xticklabels(pe["outputs"], fontsize=7)
        for i in range(S.shape[0]):
            for j in range(S.shape[1]):
                ax.text(j, i, f"{S[i, j]:.2f}", ha="center", va="center", fontsize=5.5, color="white" if S[i, j] > S.max() * 0.6 else "black")
        ax.set_title("(b) MAPPO share sensitivity", fontsize=8)
        fig.tight_layout(); fig.savefig(FIG / "policy_explain.pdf"); plt.close(fig)
    if (REP / "energy.json").exists():
        en = J("energy.json")
        fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.5))
        style = {"rule_e": ("Energy rule (eMBB target $u$)", "#55A868", "s"), "mpc_e": ("Energy MPC ($\\beta$)", "#4C72B0", "^"),
                 "mappo_e": ("Energy MAPPO ($\\beta$, 3 seeds)", "#DD8452", "o")}
        for ax, key, lab in ((axes[0], "reward", "Service reward"), (axes[1], "urllc_sla", "URLLC SLA met")):
            for c, (name, col, mk) in style.items():
                pts = sorted(en["curves"][c].values(), key=lambda r: r["saving"])
                if not pts:
                    continue
                ax.plot([100 * r["saving"] for r in pts], [r[key] for r in pts], marker=mk, color=col, ms=3.5, lw=1, label=name)
            for k, (lab2, mk) in {"equal": ("Equal split", "x"), "rule_tuned": ("Tuned rule", "D"), "mpc": ("MPC", "v"), "mappo": ("MAPPO (10 seeds)", "*")}.items():
                r = en["points"][k]
                ax.plot(100 * r["saving"], r[key], mk, color="k", ms=5 if mk != "*" else 7, label=lab2, ls="none")
            if (REP / "residual_plus.json").exists():           # residual actor on the energy rule (Section on other bases)
                re_ = J("residual_plus.json")["summary"]["res_e"]["week"]
                ax.plot(100 * re_["saving"]["mean"], re_[{"reward": "reward", "urllc_sla": "urllc"}[key]]["mean"], "P", color="#C44E52",
                        ms=6, ls="none", label="Residual on energy rule (10 seeds)")
            ax.set_xlabel("Energy saving vs always-on (%)"); ax.set_ylabel(lab); ax.grid(lw=0.3, alpha=0.5)
        axes[1].legend(fontsize=5.5, ncol=2, loc="lower right", bbox_to_anchor=(1.0, 0.09))
        axes[0].set_title("(a) Service reward against energy saving", fontsize=8)
        axes[1].set_title("(b) URLLC SLA against energy saving", fontsize=8)
        fig.tight_layout(); fig.savefig(FIG / "energy_pareto.pdf"); plt.close(fig)
    print("wrote", OUT, FIG)


if __name__ == "__main__":
    main()
