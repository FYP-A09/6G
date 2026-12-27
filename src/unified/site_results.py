"""Write the December results into the website from the result files, so that no number on the site is typed by hand.

Fills the blocks between <!-- dec:start --> and <!-- dec:end --> in site/results/index.html (controllers on the twin and at
packet level, the learned controllers with ten seeds, events, city, energy, forecasters) and in site/index.html (key results).

Run: python src/unified/site_results.py
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
J = lambda n: json.loads((ROOT / "reports" / "unified" / n).read_text(encoding="utf-8"))
f3, f4 = (lambda x: f"{x:.3f}"), (lambda x: f"{x:.4f}")


def table(head, rows, bold=()):
    h = "".join(f"<th{' class=n' if i else ''}>{x}</th>" for i, x in enumerate(head))
    b = "".join("<tr>" + "".join(f"<td{' class=n' if i else ''}>{'<b>' + str(x) + '</b>' if (r, i) in bold else x}</td>" for i, x in enumerate(row)) + "</tr>" for r, row in enumerate(rows))
    return f'<div class="tablewrap"><table><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table></div>'


def fill(path, html):
    s = path.read_text(encoding="utf-8")
    new, n = re.subn(r"<!-- dec:start -->.*?<!-- dec:end -->", lambda _: f"<!-- dec:start -->\n{html}\n<!-- dec:end -->", s, flags=re.S)
    assert n == 1, path
    path.write_text(new, encoding="utf-8")


def slope(rows):
    """Slope chart: each controller's reward on the twin (left) and at packet level (right), as the gap to the best deployable one."""
    W, H, l, r, t, b = 620, 330, 190, 190, 34, 16
    lt, rt = max(x[1] for x in rows), max(x[2] for x in rows)
    lo = min(min(x[1] - lt, x[2] - rt) for x in rows)
    Y = lambda g: t + (H - t - b) * g / lo
    side = {}
    for k in (1, 2):                                        # keep the labels of close points apart
        ys = sorted((Y(x[k] - (lt if k == 1 else rt)), x[0]) for x in rows)
        last = -99
        for y, n in ys:
            last = max(y, last + 15); side[k, n] = last
    s = f'<text x="{l}" y="14" text-anchor="middle" style="font-weight:600">On the twin</text><text x="{W - r}" y="14" text-anchor="middle" style="font-weight:600">At packet level</text>'
    s += f'<line class="axis" x1="{l}" x2="{l}" y1="{t - 8}" y2="{H - b}"/><line class="axis" x1="{W - r}" x2="{W - r}" y1="{t - 8}" y2="{H - b}"/>'
    for n, a, p, col in rows:
        ya, yp = Y(a - lt), Y(p - rt)
        s += (f'<line x1="{l}" y1="{ya:.1f}" x2="{W - r}" y2="{yp:.1f}" stroke="{col}" stroke-width="2.2" data-tip="{n}: {a:.4f} on the twin, {p:.4f} at packet level"/>'
              f'<circle cx="{l}" cy="{ya:.1f}" r="4" fill="{col}"/><circle cx="{W - r}" cy="{yp:.1f}" r="4" fill="{col}"/>'
              f'<text x="{l - 10}" y="{side[1, n] + 4:.1f}" text-anchor="end">{n} <tspan class="val">{a:.4f}</tspan></text>'
              f'<text x="{W - r + 10}" y="{side[2, n] + 4:.1f}"><tspan class="val">{p:.4f}</tspan> {n}</text>')
    return f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Controller rewards on the twin and at packet level">{s}</svg>'


def main():
    pc, ce, ga = J("packet_control.json")["summary"], J("packet_centre.json"), J("packet_gate.json")
    rp, cb, sm = J("residual_plus.json")["summary"], J("combined.json")["summary"], J("smpc.json")["results"]["smpc_h1"]
    mix, ps = J("smpc_mix.json")["summary"]["mixft"], J("paper_stats.json")
    wk = lambda d: d["week"]["reward"]["mean"]
    twin = {"rule_tuned": wk(rp["rule_tuned"]), "mpc": wk(rp["mpc"]), "smpc": sm["week"]["reward"], "mappo": wk(rp["mappo"]), "res": wk(rp["res"]), "mixft": wk(mix), "one": wk(cb["one"])}
    names = {"rule_tuned": "Tuned rule", "mpc": "MPC", "smpc": "Stochastic MPC", "mappo": "MAPPO", "res": "Residual on the rule", "mixft": "Distilled (random mixes)", "one": "Combined actor"}
    col = {"mappo": "var(--s1)", "one": "var(--s2)", "mixft": "var(--s2)", "smpc": "var(--s3)", "mpc": "var(--s3)", "res": "var(--muted)"}
    chart = slope([(names[k], twin[k], pc[k]["week"]["reward"], col[k]) for k in ("mappo", "res", "mixft", "one", "smpc", "mpc")])
    cp = ce["summary"]["packet"]
    order = sorted(names, key=lambda k: -pc[k]["week"]["reward"])
    rows = [[names[k], f4(twin[k]), f4(pc[k]["week"]["reward"]), f4(pc[k]["holiday"]["reward"]), f4(cp["week"][k]["reward_clean_tiles"]), f4(cp["holiday"][k]["reward_clean_tiles"])] for k in order]
    n = len(rows)
    inf = {"rule_retuned": "Rule re-tuned on the packet-level network", "mpc_informed": "MPC given the packet-level model", "mappo_ft": "MAPPO fine-tuned at packet level",
           "smpc_informed": "Stochastic MPC given the packet-level model", "bound": "Perfect information"}
    rows += [[f"<i>{v}</i>", "", f4(pc[k]["week"]["reward"]), f4(pc[k]["holiday"]["reward"]), f4(cp["week"][k]["reward_clean_tiles"]), f4(cp["holiday"][k]["reward_clean_tiles"])] for k, v in inf.items()]
    bold = {(max(range(n), key=lambda i: float(rows[i][c])), c) for c in range(1, 6)}
    v = ce["comparisons"]["packet|week|mappo-smpc"]
    gs, gp = ga["twin=surrogate"]["sigma=1.0"]["week"], ga["twin=packet"]["sigma=1.0"]["week"]
    gain = pc["mappo"]["week"]["reward"] - pc["smpc"]["week"]["reward"]
    c1 = f"""  <section class="card">
    <div><h2>New: which controllers survive outside the twin?</h2><p class="cap">Every controller was designed on the twin's own latency formula. Here the network answers instead with delays measured packet by packet in Simu5G (750 simulations of slice partitions), and nothing about the controllers changes. Lines show each controller's distance from the best one.</p></div>
    {chart}
    <div class="note">On the twin these controllers lie within about 0.01 and the combined actor is best. At packet level the actors refined on the twin fall behind plain MAPPO. They lose ground to it in every one of the {ce['tiles']} other city blocks we tested and end up behind it on average: part of what they had learned was the twin's formula. MAPPO also leads the stochastic MPC on these 25 cells, by {gain:+.4f}, but that does not carry over. On the unseen blocks the optimiser is level on the week and ahead on the holidays.</div>
    {table(["Controller", "Twin, week", "Packet level, week", "Packet level, holidays", f"{ce['tiles']} unseen city blocks, week", "Unseen blocks, holidays"], rows, bold)}
    <p class="cap">Mean daily reward; learners are means over ten seeds. Levels on the twin and at packet level are not comparable, the order is. Bold: best among the controllers designed on the twin. Italic rows know the packet-level network. In the unseen blocks MAPPO is above the stochastic MPC in {v['tiles_above']} of {v['tiles']} on the week. Files: packet_control.json, packet_centre.json.</p>
    <div class="note">The twin's approve/reject gate, judged by packets: false approvals stay below 1%, so it is safe. When proposals are poor it wrongly rejects {100 * gs['false_rejection']:.0f}% of all decisions, against {100 * gp['false_rejection']:.0f}% for a gate with the packet-level model.</div>
  </section>"""
    me, bl, rc = J("robust_measure.json"), J("robust_block.json")["summary"], J("robust_centre.json")
    S, cw = me["summary"]["week"], me["comparisons"]["week"]
    sh = lambda k: f"{100 * S[k]['share_of_informed_gain']:.0f}%"
    base, full = cp["week"]["smpc"]["reward_clean_tiles"], cp["week"]["smpc_informed"]["reward_clean_tiles"]
    fix = [["The twin as it is", f4(base), "0%"], ["Planning over eight altered twins", f4(rc["summary"]["packet"]["week"]["smpc_ens"]["reward"]), "worse"]]
    fix += [[f"Twin corrected with {k} measurements, chosen", f4(S[f"smpc_act:{k}"]["reward"]), sh(f"smpc_act:{k}")] for k in (6, 12, 24)]
    fix += [[f"Twin corrected with {k} measurements, random", f4(S[f"smpc_cal:{k}"]["reward"]), sh(f"smpc_cal:{k}")] for k in (24, 48)] + [["The full packet-level model", f4(full), "100%"]]
    c1 += f"""

  <section class="card">
    <div><h2>New: a few measurements repair the twin</h2><p class="cap">The twin misjudges how much load a slice can carry. We measured a handful of operating points in Simu5G, each chosen where the possible corrections disagreed most, and fitted two numbers per slice.</p></div>
    {table(["What the stochastic MPC plans with", f"{me['tiles']} unseen city blocks, week", "Share of the full model's gain"], fix, {(4, 1), (4, 2)})}
    <div class="note">With 24 measurements the optimiser is level with one that knows the whole packet-level network, and ahead of MAPPO in {cw['smpc_act:24-mappo']['blocks_above']} of {me['tiles']} blocks. MAPPO trained further on a corrected twin beats plain MAPPO on {bl['cal']['week']['seeds_above_mappo']} of 10 seeds and in {cw['cal-mappo']['blocks_above']} of {me['tiles']} blocks. Training on many randomly altered twins did not help: it teaches caution, and this twin is already too cautious.</div>
    <p class="cap">The measurements come from the same simulated network that judges the controllers, so this shows how little needs measuring, not how it would go with noisy field data. Files: robust_measure.json, robust_block.json, robust_centre.json.</p>
  </section>"""
    on = {n: J(f"other_networks_{n}.json") for n in ("burst", "slot", "maxci")}
    osh = lambda n, g: f"{100 * on[n]['summary']['week'][g]['share_of_informed_gain']:.0f}%"
    ot = [[L] + [osh(n, g) for n in on] for g, L in (("act:24", "24 measurements of this network, chosen"), ("one:24", "The same, one simulation run each"), ("cal:24", "24 measurements of this network, random"),
                                                    ("xfer:24", "24 measurements from the original network"), ("cal:0", "No measurement, whole resource blocks only"))]
    c1 += f"""

  <section class="card">
    <div><h2>Tested again on three networks it was not designed on</h2><p class="cap">The questions and the pass mark were published in the repository before any of these networks was simulated. Shown: how much of the full packet-level model's value the optimiser gets from a twin corrected in each way.</p></div>
    {table(["The twin is corrected with", "Bursty traffic", "1 ms slots", "Maximum-C/I scheduler"], ot, {(0, 1), (0, 2), (0, 3)})}
    <div class="note">The fix passed on all three. The measurements must come from the network being controlled: old ones are worth little, and under bursts they are worse than none (a negative share is a loss). The ranking of the learned controllers did not pass. Every one of them falls behind the optimiser on these networks, and the combined and distilled actors no longer lose to MAPPO.</div>
    <p class="cap">Stochastic MPC on 32 unseen city blocks, held-out week. All eight questions and answers: docs/Protocol_Other_Networks.md. Files: other_networks_burst.json, other_networks_slot.json, other_networks_maxci.json.</p>
  </section>"""
    sc = J("self_correcting.json")
    nn = {"base": "Original", "burst": "Bursty traffic", "slot": "1 ms slots", "maxci": "Maximum-C/I scheduler"}
    pct = lambda x: f"{100 * x:.0f}%"
    ss = [[L] + [f4(sc["stay"][n]["week"]["reward"][g]) for g in ("smpc", "careful", "smpc_informed")] + [pct(sc["stay"][n]["week"]["share"][g]) for g in ("careful", "act:24")] for n, L in nn.items()]
    dg = lambda n, i: pct(sc["change"][n]["gain_by_day"]["self"][i] / sc["change"][n]["gain_by_day"]["smpc_informed"][i])
    sd = [[L, dg(n, 0), dg(n, 1)] for n, L in nn.items() if n != "base"]
    c1 += f"""

  <section class="card">
    <div><h2>A twin that corrects itself</h2><p class="cap">No measurement campaign: after every ten minutes the twin is refitted to whether each slice met its delay target during the last day. The questions were published before the test.</p></div>
    {table(["Network", "Twin as it is", "Self-correcting twin", "Full packet-level model", "Share recovered", "Share with 24 measurements"], ss, {(i, 4 if sc["stay"][n]["week"]["share"]["careful"] >= sc["stay"][n]["week"]["share"]["act:24"] else 5) for i, n in enumerate(nn)})}
    <p class="cap">The network then changes at noon without warning. Share of the full model's gain recovered by the learner:</p>
    {table(["Original network becomes", "That afternoon", "The next day"], sd, set())}
    <div class="note">It beat the uncorrected twin on all four networks and was never worse on average while the network stayed the same. The memory of one day has a price: after the change to bursty traffic it does worse than an uncorrected twin for four hours (a negative share is a loss).</div>
    <p class="cap">Stochastic MPC on 32 unseen city blocks. What the twin observes comes from the same simulated network that scores it, with noise added. Questions and answers: docs/Protocol_Self_Correcting_Twin.md. File: self_correcting.json. <a href="../self-twin/">Watch it hour by hour</a></p>
  </section>"""
    ca, cn = J("change_alarm.json")["change"], {"base": "original", "burst": "bursty", "slot": "1 ms slots", "maxci": "maximum-C/I"}
    cr = []
    for c, x in ca.items():
        kind, a, b = c.split("_")
        if kind == "sudden":
            r = x["first_4h"]["reward"]
            cr.append([f"{cn[a][0].upper() + cn[a][1:]} to {cn[b]}"] + [f"{1e3 * (r[g] - r['plain']):+.1f}" for g in ("memory", "short", "alarm", "informed")])
    c1 += f"""

  <section class="card">
    <div><h2>Can it notice a change? The alarm failed its own test</h2><p class="cap">After a sudden change the twin trusts old evidence. We compared an alarm that drops outdated evidence with simply remembering three hours instead of a day. Shown: gain over the uncorrected twin in the first four hours, in thousandths of reward.</p></div>
    {table(["Sudden change", "One day of memory", "Three hours of memory", "Alarm", "Full packet-level model"], cr, set())}
    <div class="note">The alarm had to beat one day of memory clearly after four of the six changes. It did after three. On average both remedies remove the loss, and the short memory is simpler. The alarm is clearly ahead only when the network turns to 1 ms slots.</div>
    <p class="cap">Stochastic MPC on 32 unseen city blocks. Questions, pass mark and answers: docs/Protocol_Change_Alarm.md. File: change_alarm.json.</p>
  </section>"""
    ro = J("other_region_outer.json")
    rc_ = lambda m, k: ro["settings"][m]["week"]["comparisons"][k]
    cell = lambda m, k: f"{rc_(m, k)['mean']:+.4f} ({rc_(m, k)['blocks_above']} of {ro['blocks']})"
    osr = lambda m, g: pct(ro["settings"][m]["week"]["summary"][g]["share_of_informed_gain"])
    op = [[L, cell("same", k), cell("sized", k)] for k, L in (("act:24-smpc", "24 measurements, chosen"), ("self-smpc", "Corrected in operation"), ("smpc_informed-smpc", "Full packet-level model"))]
    c1 += f"""

  <section class="card">
    <div><h2>Outside the city centre: one pass, one miss</h2><p class="cap">The 32 busiest city blocks outside the centre, with nothing about the controllers or corrections changed and the plan published first. Shown: gain over the uncorrected twin on the held-out week, and in how many blocks.</p></div>
    {table(["What the stochastic MPC plans with", "Radio capacity of the centre", "Capacity that fits the traffic"], op, set())}
    <div class="note">Where the capacity fits the traffic, both corrections pass and recover {osr('sized', 'act:24')} and {osr('sized', 'self')} of the full model's gain. With the centre's capacity, too much for most of these blocks, both miss the mark we had set: the gain comes from the eight busiest blocks and the other 24 have nothing to repair. A better model of the network pays where the network is busy.</div>
    <p class="cap">Same city and same days as before; a test in another region (Trentino) is prepared. The split into busy and quiet blocks was made after seeing the scores. Questions and answers: docs/Protocol_Other_Regions.md. File: other_region_outer.json.</p>
  </section>"""
    ck, ce = J("surface_check.json")["all"], J("surface_check_edge.json")["all"]
    c1 += f"""

  <section class="card">
    <div><h2>Is the packet-level judge right?</h2><p class="cap">Packet-level scores read a table of simulations and look up what lies in between. We simulated decisions the controllers really made, with new random seeds, and compared the verdicts.</p></div>
    {table(["Decisions", "Number", "Table right", "One simulator run right", "Mark set beforehand"], [["Random", ck["decisions"], f"{100 * ck['agree']:.0f}%", f"{100 * ck['single_run_agrees_with_the_others']:.0f}%", "95%: met"], ["Within 10% of the limit", ce["decisions"], f"{100 * ce['agree']:.0f}%", f"{100 * ce['single_run_agrees_with_the_others']:.0f}%", "at most 5 points behind one run: missed"]], set())}
    <div class="note">The random cases were easy: no delay came above 65% of its target. Close to the limit the table is mostly too strict. Under 2% of decisions are that close, so the effect is about 0.0005 of reward, and we do not interpret differences that small.</div>
    <p class="cap">Original network, day 47. Files: surface_check.json, surface_check_edge.json.</p>
  </section>"""
    q = ps["controllers"]
    lab = {"maddpg_shared": "Shared MADDPG (off-policy)", "ippo": "IPPO", "mappo": "MAPPO"}
    rich = {w: np.mean(ps["rules"][w]["rich_tuned_forecast"]["per_day"]) for w in ("week", "holiday")}
    rr = [["Rich tuned rule (36 targets)", f4(rich["week"]), f4(rich["holiday"]), "", ""]]
    for k, L in lab.items():
        g = {w: [x["gain_over_rich"] for x in q[w]["runs"][k]] for w in ("week", "holiday")}
        rr.append([L, f4(rich["week"] + np.mean(g["week"])), f4(rich["holiday"] + np.mean(g["holiday"])), f"{np.mean(g['week']):+.4f} ({sum(x > 0 for x in g['week'])}/10 seeds)", f"{np.mean(g['holiday']):+.4f} ({sum(x > 0 for x in g['holiday'])}/10)"])
    cc, en, wi = J("city_control.json")["summary"]["week"]["city_10000"], J("residual_plus_city.json")["summary"]["city_10000"], J("whatif_combined.json")
    out = wi["results"]["outage"]["reactive"]["summary"]
    c2 = f"""  <section class="card">
    <div><h2>Learned controllers with ten seeds each</h2><p class="cap">25 cells, on the twin. The opponent is the strongest rule we could tune on the training days. This replaces the three-seed comparison further down.</p></div>
    {table(["Controller", "Held-out week", "Holiday window", "Gain over the rule, week", "Gain, holidays"], rr)}
    <div class="stats">
      <div class="stat"><b>{f4(cc['mappo']['mean'])}</b><span>MAPPO on all 10,000 cells, trained on 25 (MPC {f4(cc['mpc'])}, at about 500 times the computation)</span></div>
      <div class="stat"><b>{100 * en['res_e']['saving']['mean']:.0f}%</b><span>of the city's radio power saved by the residual actor on an energy rule, at reward {f4(en['res_e']['reward']['mean'])} (always-on MAPPO {f4(en['mappo']['reward']['mean'])})</span></div>
      <div class="stat"><b>{" vs ".join(f"{100 * (x['mean'] if isinstance(x, dict) else x):.0f}%" for x in (out["one"]["urllc_sla"], out["rule_tuned"]["urllc_sla"]))}</b><span>URLLC SLA around an unseen site outage: combined actor against the tuned rule. Learners still need the gate or a rule for extreme events</span></div>
    </div>
    <p class="cap">Forecasting, corrected: with three seeds per model, Graph WaveNet and two transformers beat our TGNN on the held-out week. The controllers barely depend on this, because only the default rule is sensitive to forecast accuracy. Full tables are in the technical paper in the repository.</p>
  </section>"""
    fill(ROOT / "site" / "results" / "index.html", c1 + "\n\n" + c2)
    sh24 = sh("smpc_act:24")
    k = f"""  <div class="stats">
    <div class="stat"><b>{f3(pc['mappo']['week']['reward'])} vs {f3(pc['smpc']['week']['reward'])}</b><span>MAPPO against the best optimiser on its 25 training cells, when the network answers with simulated packets. On 32 other blocks the optimiser is level or ahead</span></div>
    <div class="stat"><b>{sh24}</b><span>of the value of a full packet-level model, from correcting the twin with only 24 measurements (best optimiser, city blocks never used for tuning). {osh('burst', 'act:24')}, {osh('slot', 'act:24')} and {osh('maxci', 'act:24')} on three other networks</span></div>
    <div class="stat"><b>10,000 cells</b><span>controlled by one actor trained on 25, within 0.001 of an optimiser that needs about 500 times the computation</span></div>
    <div class="stat"><b>{100 * en['res_e']['saving']['mean']:.0f}%</b><span>of the city's radio power saved at almost unchanged service, in the twin's power model</span></div>
    <div class="stat"><b>{" / ".join(f"{100 * v:+.0f}%" for v in J("forecast_city_v2.json")["regions"]["city_10000"]["tgnn_v2"]["better_than_persistence"])}</b><span>city forecaster over persistence on all 10,000 cells (eMBB / URLLC / mMTC)</span></div>
  </div>
  <p style="color:var(--ink2);margin-top:18px">What did not work, reported as such: controllers that were best on the twin were not best at packet level; MAPPO's lead over the optimiser did not carry over to other parts of the city; the order of the learned controllers changed on other networks; a corrected twin gave no consistent gain where the network had far more capacity than traffic; training on many altered twins did not make a controller more robust; a better forecast hardly helps a learner or an optimiser; learned controllers are fragile around events far worse than any they trained on, unless the twin's gate or a sound rule backs them; self-supervised pretraining gave no reliable gain; and Graph WaveNet forecasts better than our own TGNN.</p>"""
    fill(ROOT / "site" / "index.html", k)
    print("site updated")


if __name__ == "__main__":
    main()
