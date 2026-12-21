"""Result figures of the manuscript and the CSV files with the plotted numbers (figures_v3/data/*.csv).
Sources: results_v2/eval_summary.csv, eval_paired.csv, eval_episodes.csv, eval_failures.csv (closed loop),
results_v2/replay/test_E*.csv (open loop), results_v2/picker_state_env.json (leave intention),
data/v2/identity_model.json (calibrated cue maps), results_v2/eval/PROPOSED/E1_S3_seed203 (example episode)."""
import os as _os
_PF = _os.environ.get("PF_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import json, sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Patch
from matplotlib.lines import Line2D

R = _PF + "/results_v2"; OUT = _PF + "/figures_v3"; DATA = f"{OUT}/data"
plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 7.5, "axes.linewidth": 0.6, "xtick.major.width": 0.5,
                     "ytick.major.width": 0.5, "axes.edgecolor": "#52514e", "axes.labelcolor": "#0b0b0b", "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})
ORDER = ["PROPOSED", "NO_SKEL", "RULE_INTENT", "NO_HOLD", "APP_REID", "APP_REID_REJ", "BOOST", "BOOST_REJ", "POS_GATE"]
NAME = {"PROPOSED": "Proposed method", "NO_SKEL": "Proposed w/o skeleton", "RULE_INTENT": "Proposed, rule intention", "NO_HOLD": "Proposed w/o hold",
        "APP_REID": "Appearance re-ID", "APP_REID_REJ": "Appearance re-ID + rejection", "BOOST": "Online boosting",
        "BOOST_REJ": "Online boosting + rejection", "POS_GATE": "Position gating"}
# reference categorical palette (validated order); proposed = slot 1, ablations muted, baselines slots 2-4
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"
COL = {"PROPOSED": BLUE, "NO_SKEL": "#8fb5e6", "RULE_INTENT": "#8fb5e6", "NO_HOLD": "#8fb5e6",
       "APP_REID": ORANGE, "APP_REID_REJ": "#f4a984", "BOOST": AQUA, "BOOST_REJ": "#86d5b8", "POS_GATE": YELLOW}
HATCH = {"APP_REID_REJ": "////", "BOOST_REJ": "////"}
GREYTXT = "#52514e"

def save(fig, name):
    fig.savefig(f"{OUT}/{name}.pdf", bbox_inches="tight", pad_inches=0.03); fig.savefig(f"{OUT}/{name}.png", dpi=600, bbox_inches="tight", pad_inches=0.03); plt.close(fig); print("saved", name)

def stars(p):
    return "**" if p < 0.01 else ("*" if p < 0.05 else "")

# ---------------------------------------------------------------- closed loop: co-primary and key metrics
S = pd.read_csv(f"{R}/eval_summary.csv").set_index("method"); P = pd.read_csv(f"{R}/eval_paired.csv")
E = pd.read_csv(f"{R}/eval_episodes.csv")
MET = [("wrong_t", "Wrong-following (s)", 1), ("n_wrong_switch", "Wrong switches", 1),
       ("success", "Success (%)", 100), ("contact", "Contact episodes (%)", 100)]
rows = []
for m in ORDER:
    for c, lab, k in MET:
        q = P[(P.method == m) & (P.metric == c)]
        rows.append(dict(method=m, label=NAME[m], metric=c, mean=S.loc[m, c] * k, ci_lo=S.loc[m, c + "_lo"] * k,
                         ci_hi=S.loc[m, c + "_hi"] * k, p_holm_vs_proposed=float(q.p_holm.iloc[0]) if len(q) else np.nan,
                         n_episodes=int(S.loc[m, "episodes"])))
D1 = pd.DataFrame(rows); D1.to_csv(f"{DATA}/fig_closed_loop.csv", index=False)
fig, axs = plt.subplots(1, 4, figsize=(170 / 25.4, 66 / 25.4), sharey=True)
fig.subplots_adjust(left=0.255, right=0.985, top=0.9, bottom=0.1, wspace=0.14)
y = np.arange(len(ORDER))[::-1].astype(float); y[:4] += 0.5
for ax, (c, lab, k), tag in zip(axs, MET, "abcd"):
    d = D1[D1.metric == c].set_index("method").loc[ORDER]
    bars = ax.barh(y, d["mean"], height=0.62, color=[COL[m] for m in ORDER], edgecolor="white", linewidth=0.6)
    for b, m in zip(bars, ORDER): b.set_hatch(HATCH.get(m, ""))
    ax.errorbar(d["mean"], y, xerr=[d["mean"] - d.ci_lo, d.ci_hi - d["mean"]], fmt="none", ecolor="#333333", elinewidth=0.6, capsize=1.6)
    for yy, m in zip(y, ORDER):
        s = stars(d.loc[m, "p_holm_vs_proposed"]) if m != "PROPOSED" else ""
        ax.text(d.loc[m, "ci_hi"] + 0.02 * d.ci_hi.max(), yy, f"{d.loc[m, 'mean']:.0f}{s}" if k != 1 or c == "wrong_t" else f"{d.loc[m, 'mean']:.1f}{s}",
                va="center", fontsize=6.8, color="#0b0b0b")
    ax.set_xlim(0, d.ci_hi.max() * 1.32); ax.set_title(f"({tag}) {lab}", fontsize=7.8, loc="left", pad=3)
    ax.grid(axis="x", color="#e6e5e0", lw=0.5); ax.set_axisbelow(True); ax.tick_params(axis="y", length=0)
axs[0].set_yticks(y); axs[0].set_yticklabels([NAME[m] for m in ORDER])
for a in axs: a.axhline(3.0 + 0.5 * 0, color="#cfcdc6", lw=0.5, ls=":") if False else None
save(fig, "fig_closed_loop")

# ---------------------------------------------------------------- closed loop per scenario
M4 = ["PROPOSED", "APP_REID", "APP_REID_REJ", "BOOST", "BOOST_REJ", "POS_GATE"]
rows = []
for m in M4:
    for sc in ("S1", "S2", "S3"):
        g = E[(E.method == m) & (E.scen == sc)]
        r = dict(method=m, label=NAME[m], scenario=sc, n=len(g), wrong_t_mean=g.wrong_t.mean(), wrong_t_sd=g.wrong_t.std(),
                 switches_mean=g.n_wrong_switch.mean(), success_pct=100 * g.success.mean())
        # 95% bootstrap CI over seeds (resampling seeds, all episodes of a drawn seed), 2000 draws, fixed RNG
        rng = np.random.default_rng(7); seeds = g.seed.unique(); byS = {s_: g[g.seed == s_] for s_ in seeds}
        bs = {k: [] for k in ("wrong_t", "n_wrong_switch", "success")}
        for _ in range(2000):
            gg = pd.concat([byS[s_] for s_ in rng.choice(seeds, len(seeds))])
            for k in bs: bs[k].append(gg[k].mean())
        for k, kk, f in (("wrong_t", "wrong_t_mean", 1), ("n_wrong_switch", "switches_mean", 1), ("success", "success_pct", 100)):
            r[kk + "_lo"], r[kk + "_hi"] = f * np.percentile(bs[k], 2.5), f * np.percentile(bs[k], 97.5)
        rows.append(r)
D2 = pd.DataFrame(rows); D2.to_csv(f"{DATA}/fig_scenarios.csv", index=False)
fig, axs = plt.subplots(1, 3, figsize=(170 / 25.4, 62 / 25.4))
fig.subplots_adjust(left=0.07, right=0.99, top=0.87, bottom=0.34, wspace=0.3)
x = np.arange(3); w = 0.135
for ax, (c, lab), tag in zip(axs, [("wrong_t_mean", "Wrong-following time (s)"), ("switches_mean", "Switches to a co-worker"), ("success_pct", "Success (%)")], "abc"):
    for i, m in enumerate(M4):
        d = D2[D2.method == m]
        ax.bar(x + (i - 2.5) * w, d[c], width=w, color=COL[m], edgecolor="white", linewidth=0.6, label=NAME[m], hatch=HATCH.get(m, ""))
        ax.errorbar(x + (i - 2.5) * w, d[c], yerr=[d[c] - d[c + "_lo"], d[c + "_hi"] - d[c]], fmt="none", ecolor="#333333", elinewidth=0.5, capsize=1.0)
    ax.set_xticks(x); ax.set_xticklabels(["S1 casual", "S2 uniform", "S3 uniform,\nmatched"])
    ax.set_title(f"({tag}) {lab}", fontsize=7.8, loc="left", pad=3); ax.grid(axis="y", color="#e6e5e0", lw=0.5); ax.set_axisbelow(True)
    ax.tick_params(axis="x", length=0)
axs[0].legend(ncol=3, loc="upper center", bbox_to_anchor=(1.85, -0.24), fontsize=7.2, handlelength=1.2)
save(fig, "fig_scenarios")

# ---------------------------------------------------------------- outcome decomposition
F = pd.read_csv(f"{R}/eval_failures.csv").set_index("method").loc[ORDER]
CAT = [("success", "success", BLUE), ("final_wrong", "ends with another person", ORANGE), ("final_none", "ends with no target", YELLOW),
       ("contact", "contact", RED), ("not_done", "picker not done / too far", "#a3a29c")]
F["not_done"] = F["not_done"] + F["too_far"]
F.drop(columns=["too_far", "ep_contact"]).rename(columns={"not_done": "not_done_or_too_far"}).reset_index().assign(label=lambda d: d.method.map(NAME)).to_csv(f"{DATA}/fig_outcomes.csv", index=False)
fig, ax = plt.subplots(figsize=(120 / 25.4, 62 / 25.4)); fig.subplots_adjust(left=0.33, right=0.98, top=0.96, bottom=0.3)
left = np.zeros(len(ORDER))
for c, lab, col in CAT:
    v = F[c].values
    ax.barh(y, v, left=left, height=0.62, color=col, edgecolor="white", linewidth=0.8, label=lab)
    for yy, l0, vv in zip(y, left, v):
        if vv >= 8:
            ax.text(l0 + vv / 2, yy, str(vv), ha="center", va="center", fontsize=6.6, color="white" if col in (BLUE, RED, ORANGE) else "#0b0b0b")
    left += v
ax.set_yticks(y); ax.set_yticklabels([NAME[m] for m in ORDER]); ax.set_xlim(0, 135); ax.set_xlabel("episodes (of 135)")
ax.tick_params(axis="y", length=0); ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.4, -0.25), fontsize=7.0, handlelength=1.0)
save(fig, "fig_outcomes")

# ---------------------------------------------------------------- open loop (test split)
O = pd.concat([pd.read_csv(f"{R}/replay_v3/test_E{e}.csv") for e in (1, 2, 3)])
OM = ["PROPOSED", "APP_REID", "BOOST", "POS_GATE"]; K = ["correct", "wrong", "uncertain", "lost"]
rows = []
for sc in ("S1", "S2", "S3", "all"):
    G = O if sc == "all" else O[O.scen == sc]
    for m in OM:
        g = G[G.method == m]; T = g[K].values.sum()
        rows.append(dict(scenario=sc, method=m, label=NAME[m], sessions=len(g), **{k + "_pct": 100 * g[k].sum() / T for k in K},
                         wrong_switches_per_h=g.wrong_switches.sum() / (T / 3600)))
D3 = pd.DataFrame(rows); D3.to_csv(f"{DATA}/fig_open_loop.csv", index=False)
fig, axs = plt.subplots(1, 4, figsize=(170 / 25.4, 50 / 25.4), sharey=True)
fig.subplots_adjust(left=0.13, right=0.99, top=0.86, bottom=0.27, wspace=0.1)
KC = [("correct_pct", "picker followed", BLUE), ("wrong_pct", "another person followed", ORANGE),
      ("uncertain_pct", "ambiguity held", "#b5b3ab"), ("lost_pct", "no target", "#e6e5e0")]
yy = np.arange(len(OM))[::-1]
for ax, sc in zip(axs, ("S1", "S2", "S3", "all")):
    d = D3[D3.scenario == sc].set_index("method").loc[OM]; left = np.zeros(len(OM))
    for c, lab, col in KC:
        ax.barh(yy, d[c], left=left, height=0.62, color=col, edgecolor="white", linewidth=0.6, label=lab)
        if c == "wrong_pct":
            for y0, l0, v in zip(yy, left, d[c]):
                ax.text(l0 + v + 1.0, y0, f"{v:.1f}", va="center", fontsize=6.6, color="#0b0b0b") if v < 12 else ax.text(l0 + v / 2, y0, f"{v:.1f}", ha="center", va="center", fontsize=6.6, color="white")
        left += d[c].values
    ax.set_xlim(0, 100); ax.set_xticks([0, 25, 50, 75, 100]); ax.set_xticklabels(["0", "", "50", "", ""]); ax.set_title({"S1": "S1 casual", "S2": "S2 uniform", "S3": "S3 uniform, matched", "all": "all scenarios"}[sc], fontsize=7.8, pad=3)
    ax.tick_params(axis="y", length=0); ax.set_xlabel("share of time (%)")
axs[0].set_yticks(yy); axs[0].set_yticklabels([NAME[m] for m in OM])
axs[0].legend(ncol=4, loc="upper center", bbox_to_anchor=(2.2, -0.3), fontsize=7.2, handlelength=1.0)
save(fig, "fig_open_loop")

# ---------------------------------------------------------------- leave intention trade-off
J = json.load(open(f"{R}/picker_state_env.json"))
sw = pd.DataFrame(J["sweep"]); sw.to_csv(f"{DATA}/fig_leave_tradeoff.csv", index=False)
rule = J["rule"]; pd.DataFrame([dict(method="speed-distance rule", **rule)]).to_csv(f"{DATA}/fig_leave_rule.csv", index=False)
fig, axs = plt.subplots(1, 2, figsize=(130 / 25.4, 56 / 25.4)); fig.subplots_adjust(left=0.09, right=0.98, top=0.9, bottom=0.32, wspace=0.35)
for ax, c, lab, tag in [(axs[0], "delay_p90", "90th-percentile delay (s)", "a"), (axs[1], "delay_median", "median delay (s)", "b")]:
    ax.plot(sw.false_starts_per_h, sw[c], "-o", color=BLUE, ms=2.8, lw=1.2, label="proposed picker-state model ($\\kappa_\\ell$ sweep)")
    for _, r in sw.iterrows():
        ax.annotate(f"{r.threshold:.2g}", (r.false_starts_per_h, r[c]), xytext=(2, 2), textcoords="offset points", fontsize=6.0, color=GREYTXT)
    sel = sw[np.isclose(sw.threshold, J["threshold"])]
    ax.plot(sel.false_starts_per_h, sel[c], "o", ms=5.5, mfc="none", mec=BLUE, mew=1.0)
    ax.plot(rule["false_starts_per_h"], rule[c], "s", color=ORANGE, ms=4, label="speed–distance rule")
    ax.set_xscale("log"); ax.set_xlabel("false starts per hour of work (log)"); ax.set_ylabel(lab)
    ax.set_title(f"({tag})", loc="left", fontsize=7.8, pad=3); ax.grid(color="#e6e5e0", lw=0.5); ax.set_axisbelow(True)
axs[0].legend(fontsize=7.0, loc="upper center", bbox_to_anchor=(1.2, -0.3), ncol=2)
save(fig, "fig_leave_tradeoff")

# ---------------------------------------------------------------- calibrated cue maps
Mo = json.load(open(_PF + "/data/v2/identity_model.json"))
ca = Mo["colour_agg"]; rows = [dict(cue="colour", x=float(a), llr=float(b)) for a, b in zip(ca["x"], ca["llr"])]
ra = Mo["reapp"]
#print("reapp bins keys", type(ra["bins"]), (list(ra["bins"][0].keys()) if isinstance(ra["bins"], list) else list(ra["bins"].keys())))

rows += [dict(cue=f"reappearance {b['lo']:g}-{b['hi']:g} s", x=float(a), llr=float(l)) for b in ra["bins"] for a, l in zip(b["x"], b["llr"])]
pd.DataFrame(rows).to_csv(f"{DATA}/fig_cue_maps.csv", index=False)
CC = pd.read_csv(f"{R}/calib_colour_agg.csv"); CC.to_csv(f"{DATA}/fig_cue_maps_colour_auc.csv", index=False)
fig, axs = plt.subplots(1, 2, figsize=(130 / 25.4, 50 / 25.4)); fig.subplots_adjust(left=0.1, right=0.98, top=0.86, bottom=0.22, wspace=0.32)
ax = axs[0]; ax.plot(ca["x"], ca["llr"], "-o", color=BLUE, lw=1.2, ms=1.8)
ax.axhline(0, color="#a3a29c", lw=0.6); ax.set_xlabel("aggregated classifier log-odds $m$"); ax.set_ylabel("calibrated LLR $\\Lambda_{col}$")
ax.set_title("(a) scene-adaptive colour", loc="left", fontsize=7.8, pad=3); ax.grid(color="#e6e5e0", lw=0.5); ax.set_axisbelow(True)
for (lo, hi), col in zip([(3, 10), (10, 30)], [BLUE, ORANGE]):
    b = [q for q in ra["bins"] if abs(q["lo"] - lo) < 1e-6][0]
    axs[1].plot(b["x"], b["llr"], "-o", color=col, lw=1.2, ms=1.8, label=f"re-appearance after {lo}–{hi} s")
axs[1].axhline(0, color="#a3a29c", lw=0.6); axs[1].set_xlabel("distance from the picker's last position $d$ (m)"); axs[1].set_ylabel("calibrated LLR $\\Lambda_{re}$")
axs[1].set_title("(b) re-appearance place", loc="left", fontsize=7.8, pad=3); axs[1].legend(fontsize=7.0); axs[1].grid(color="#e6e5e0", lw=0.5); axs[1].set_axisbelow(True)
save(fig, "fig_cue_maps")

# ---------------------------------------------------------------- example episode (illustration): E1, S3, seed 203, proposed
EP = f"{R}/eval/PROPOSED/E1_S3_seed203"
rs = pd.read_csv(f"{EP}/robot_state.csv"); gt = pd.read_csv(f"{EP}/people_ground_truth.csv.gz")
pk = gt[gt.role == "picker"]
rs["picker_gt_dist"] = np.hypot(rs.x - np.interp(rs.t, pk.t, pk.x), rs.y - np.interp(rs.t, pk.t, pk.y))
rs[["t", "x", "y", "behaviour", "identity_state", "target_label", "confidence", "picker_gt_dist"]].to_csv(f"{DATA}/fig_episode_robot.csv", index=False)
gt[["t", "person_id", "role", "x", "y", "phase"]].iloc[::5].to_csv(f"{DATA}/fig_episode_people.csv", index=False)
LAY = json.load(open(_PF + "/data/v2/fig_layouts.json"))["E1"]
STY = {"wall": ("#4D4D4D", "#4D4D4D"), "shelf": ("#C9B79C", "#8C7A5B"), "pallet_load": ("#E3C98F", "#A88A45"), "pallet_stack": ("#E3C98F", "#A88A45"),
       "table": ("#B9C7D6", "#5F7A96"), "cart": ("#B9C7D6", "#5F7A96"), "fixture": ("#B9C7D6", "#5F7A96"), "barrier": ("#B9C7D6", "#5F7A96"), "column": ("#7A7A7A", "#4D4D4D")}
SC = {"TRACK": BLUE, "AMBIG": ORANGE, "LOST": RED}
fig = plt.figure(figsize=(170 / 25.4, 92 / 25.4))
ax = fig.add_axes([0.0, 0.08, 0.52, 0.9])
ax.add_patch(Rectangle((-10.25, -6.88), 20.5, 13.76, fc="#FAFAF7", ec="none", zorder=0))
for (x0, x1, y0, y1), k in LAY["rects"]:
    fc, ec = STY.get(k, ("#DDDDDD", "#999999")); ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fc=fc, ec=ec, lw=0.3, zorder=2))
for pid, g in gt[gt.role != "picker"].groupby("person_id"):
    ax.plot(g.x, g.y, color="#a3a29c", lw=0.4, alpha=0.7, zorder=3)
ax.plot(pk.x, pk.y, color="#6250d6", lw=0.8, zorder=4)
for st, col in SC.items():
    m = (rs.identity_state == st).values
    ax.scatter(rs.x[m][::3], rs.y[m][::3], s=1.2, color=col, zorder=5, linewidths=0)
ax.plot(*LAY["dispatch"], marker="D", ms=3.5, mfc="#008300", mec="white", mew=0.3, zorder=6)
ax.set_xlim(-10.45, 10.45); ax.set_ylim(-7.7, 7.05); ax.set_aspect("equal"); ax.axis("off")
ax.plot([7.2, 10.2], [-7.4, -7.4], color="k", lw=0.8); ax.text(6.9, -7.4, "3 m", ha="right", va="center", fontsize=6.8)
ax.set_title("(a) proposed method, E1, scenario S3, seed 203: paths", fontsize=7.8, loc="left", pad=2)
hs = [Line2D([], [], color="#6250d6", lw=1), Line2D([], [], color="#a3a29c", lw=0.8)] + [Line2D([], [], marker="o", ls="none", color=c, ms=3) for c in SC.values()]
ax.legend(hs, ["picker (ground truth)", "co-workers", "robot: identity TRACK", "robot: AMBIG", "robot: LOST"], ncol=3, fontsize=6.8,
          loc="upper center", bbox_to_anchor=(0.5, -0.015), handlelength=1.4, columnspacing=0.8)
# timelines
t = rs.t.values
a1 = fig.add_axes([0.6, 0.70, 0.38, 0.25]); a1.plot(t, rs.picker_gt_dist, color="#0b0b0b", lw=0.7)
a1.axhline(1.3, color=BLUE, lw=0.6, ls="--"); a1.text(0.99 * t.max(), 0.55, "$d^*$", fontsize=6.8, color=BLUE, ha="right", va="bottom")
a1.set_ylabel("robot–picker\ndistance (m)"); a1.set_xlim(0, t.max()); a1.grid(color="#e6e5e0", lw=0.5); a1.set_axisbelow(True)
a1.set_title("(b) time line", fontsize=7.8, loc="left", pad=2); a1.tick_params(labelbottom=False)
a2 = fig.add_axes([0.6, 0.50, 0.38, 0.16]); a2.plot(t, rs.confidence, color=ORANGE, lw=0.7)
a2.set_ylabel("$P_b$ / confidence"); a2.set_ylim(0, 1.05); a2.set_xlim(0, t.max()); a2.tick_params(labelbottom=False); a2.grid(color="#e6e5e0", lw=0.5)
a3 = fig.add_axes([0.6, 0.255, 0.38, 0.19]); a3.set_xlim(0, t.max()); a3.set_ylim(0, 3)
BC = {"HOLD": "#8fb5e6", "FOLLOW": BLUE, "VERIFY": "#eda100", "SEARCH": RED, "YIELD": "#1baf7a", "RETREAT": "#e87ba4", "MAKE_WAY": "#1baf7a"}
def bands(ax, vals, y0, cmap):
    v = np.asarray(vals); ch = np.r_[0, np.flatnonzero(v[1:] != v[:-1]) + 1, len(v)]
    for i0, i1 in zip(ch[:-1], ch[1:]):
        ax.add_patch(Rectangle((t[i0], y0), t[min(i1, len(t) - 1)] - t[i0], 0.8, color=cmap.get(v[i0], "#cccccc"), lw=0))
bands(a3, rs.identity_state, 2.1, SC); bands(a3, rs.behaviour, 1.1, BC)
tl = np.where(rs.target_label.values == 0, "picker", np.where(rs.target_label.values > 0, "other", "none"))
bands(a3, tl, 0.1, {"picker": BLUE, "other": ORANGE, "none": "#e6e5e0"})
a3.set_yticks([0.5, 1.5, 2.5]); a3.set_yticklabels(["target", "behaviour", "identity"]); a3.tick_params(axis="y", length=0)
a3.set_xlabel("time (s)"); a3.spines["left"].set_visible(False)
used = [b for b in BC if b in set(rs.behaviour)]
def rowlegend(title, cols, labels, y0):
    hs = [Patch(color="none")] + [Patch(color=c) for c in cols]
    fig.legend(hs, [title] + labels, ncol=len(hs), fontsize=6.6, loc="lower left", bbox_to_anchor=(0.585, y0),
               handlelength=1.0, handletextpad=0.4, columnspacing=0.7, borderpad=0.1)
rowlegend("identity:", [SC[k] for k in ("TRACK", "AMBIG", "LOST")], ["track", "ambiguous", "lost"], 0.105)
rowlegend("behaviour:", [BC[b] for b in used], [b.lower().replace("_", " ") for b in used], 0.055)
rowlegend("target:", [BLUE, ORANGE, "#e6e5e0"], ["picker", "another person", "none"], 0.005)
save(fig, "fig_episode")
