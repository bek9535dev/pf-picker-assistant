"""Fill the numbers of the closed-loop results, the discussion, the conclusions and the abstract into the manuscript.

The text templates in text_templates/ contain placeholders @NAME@; every placeholder is computed here from the
per-episode results (results/episode_metrics.csv, results/paired_tests.csv, results/identity_decisions.csv), so that
every number of the text can be traced to the published data. Run after analyze.py and export_figure_data.py:
    python fill_text.py
Writes manuscript/latex/sections/results_loop.tex, discussion.tex and abstract.tex and manuscript/cover_letter.md,
sets the abstract in manuscript.tex and prints checks of the qualitative statements of the text (they must all read OK)."""
import os as _os
_PF = _os.environ.get("PF_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import json, math, os, re, numpy as np, pandas as pd

ROOT = _PF + ""; R = f"{ROOT}/results"; TPL = f"{ROOT}/scripts/text_templates"
SEC = f"{ROOT}/manuscript/latex/sections"; TEX = f"{ROOT}/manuscript/latex/manuscript.tex"
ORDER = ["PROPOSED", "NO_MOTION", "NO_HOLD", "FIXED_CAM", "NO_SIDE", "APP_REID", "BOOST", "POS_GATE"]
BASE = ["APP_REID", "BOOST", "POS_GATE"]; ABL = ["NO_MOTION", "NO_HOLD", "FIXED_CAM", "NO_SIDE"]
NAME = {"NO_MOTION": "no motion", "NO_HOLD": "no hold", "FIXED_CAM": "fixed camera", "NO_SIDE": "no hold pose",
        "APP_REID": "appearance re-identification", "BOOST": "online boosting", "POS_GATE": "position gating", "PROPOSED": "the proposed method"}
WORDS = {0: "no", 1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine"}

E = pd.read_csv(f"{R}/episode_metrics.csv"); T = pd.read_csv(f"{R}/paired_tests.csv")
D = pd.read_csv(f"{R}/identity_decisions.csv"); EP = json.load(open(f"{ROOT}/figures_source/data/Figure6_episode.json"))
D["o"] = np.where(D.chosen == 0, "picker", np.where(D.chosen > 0, "coworker", "none"))

def f1(x): return f"{x:.1f}"
def f0(x): return f"{x:.0f}"
def mean(m, col, scen=None):
    g = E[E.method == m] if scen is None else E[(E.method == m) & (E.scen == scen)]
    return float(g[col].mean())
def rng(vals, fmt=f1, sep="--"):
    lo, hi = min(vals), max(vals)
    return fmt(lo) if fmt(lo) == fmt(hi) else f"{fmt(lo)}{sep}{fmt(hi)}"
def p_holm(m, met):
    v = T[(T.comparison == f"PROPOSED vs {m}") & (T.metric == met)].p_holm
    return float(v.iloc[0]) if len(v) else float("nan")
def share(m, kind, outcome):
    g = D[(D.method == m) & (D.kind == kind)]
    return 100 * float((g.o == outcome).mean()) if len(g) else float("nan")
def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * (c - h), 100 * (c + h)
def join(items):
    items = list(items)
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]

V = {}
P = E[E.method == "PROPOSED"]; n_ep = len(P)
V["N_EP"] = str(n_ep); V["N_TOTAL"] = str(len(E))
# wrong person
V["WRONG_P"] = f1(mean("PROPOSED", "wrong_pct")); V["WRONG_P_MED"] = f1(P.wrong_pct.median())
V["WRONG_APP"], V["WRONG_BOOST"], V["WRONG_POS"] = (f1(mean(m, "wrong_pct")) for m in BASE)
V["WRONG_P_S3"] = f1(mean("PROPOSED", "wrong_pct", "S3")); V["WRONG_BASE_S3"] = rng([mean(m, "wrong_pct", "S3") for m in BASE])
V["WRONG_ABL_RANGE"] = rng([mean(m, "wrong_pct") for m in ABL], sep=" and ")
V["WRONG_NOMOT"] = f1(mean("NO_MOTION", "wrong_pct")); V["WRONG_NOMOT_S3"] = f1(mean("NO_MOTION", "wrong_pct", "S3"))
sig = [NAME[m] for m in BASE if p_holm(m, "wrong_pct") < 0.05]
V["WRONG_SIG_LIST"] = join(sig) if sig else "none of the baselines"
V["WRONG_BASE_RANGE"] = rng([mean(m, "wrong_pct") for m in BASE])
red = [100 * (1 - mean("PROPOSED", "wrong_pct") / mean(m, "wrong_pct")) for m in BASE]
V["WRONG_RED_RANGE"] = rng(red, fmt=f0)
# identity decisions
V["N_CLOSE"] = str(int(((D.method == "PROPOSED") & (D.kind == "close")).sum()))
V["CLOSE_PICK"] = f0(share("PROPOSED", "close", "picker")); V["CLOSE_CW"] = f0(share("PROPOSED", "close", "coworker"))
V["CLOSE_NONE"] = f0(share("PROPOSED", "close", "none"))
V["CLOSE_DELAY"] = f1(D[(D.method == "PROPOSED") & (D.kind == "close")].duration.median())
V["CLOSE_PICK_NOMOT"] = f0(share("NO_MOTION", "close", "picker")); V["CLOSE_PICK_FIX"] = f0(share("FIXED_CAM", "close", "picker"))
V["N_LOST"] = str(int(((D.method == "PROPOSED") & (D.kind == "lost")).sum()))
V["LOST_PICK"] = f0(share("PROPOSED", "lost", "picker")); V["LOST_PICK_NOMOT"] = f0(share("NO_MOTION", "lost", "picker"))
V["LOST_PICK_FIX"] = f0(share("FIXED_CAM", "lost", "picker"))
V["BASE_REACQ_NONE"] = " and ".join(f0(share(m, "reacquire", "none")) + "\\%" for m in ("APP_REID", "POS_GATE"))
V["BASE_REACQ_CW"] = " and ".join(f0(share(m, "reacquire", "coworker")) + "\\%" for m in ("APP_REID", "POS_GATE"))
V["BASE_REACQ_PICK"] = " and ".join(f0(share(m, "reacquire", "picker")) + "\\%" for m in ("APP_REID", "POS_GATE"))
# lost and ambiguous
V["LOST_P"] = f1(mean("PROPOSED", "lost_t")); V["LOST_BASE_RANGE"] = rng([mean(m, "lost_t") for m in BASE], fmt=f0)
pl = max(p_holm(m, "lost_t") for m in BASE)
V["LOST_TEST"] = "$p_{\\mathrm{Holm}}<0.001$" if pl < 0.001 else f"$p_{{\\mathrm{{Holm}}}}\\le{pl:.3f}$"
V["LOST_RED_RANGE"] = rng([100 * (1 - mean("PROPOSED", "lost_t") / mean(m, "lost_t")) for m in BASE], fmt=f0)
V["AMB_P"] = f0(mean("PROPOSED", "uncertain_t")); V["AMB_SHARE"] = f0(100 * (P.uncertain_t / P.t_end).mean())
for s in ("S1", "S2", "S3"):
    V[f"AMB_P_{s}"] = f0(mean("PROPOSED", "uncertain_t", s))
V["AMB_ABL_RANGE"] = rng([mean(m, "uncertain_t") for m in ABL], fmt=f0)
# camera
V["INVIEW_P"] = f0(mean("PROPOSED", "in_view_pct")); V["INVIEW_FIX"] = f0(mean("FIXED_CAM", "in_view_pct"))
V["INVIEW_BASE_RANGE"] = rng([mean(m, "in_view_pct") for m in BASE], fmt=f0)
V["INVIEW_FIX_S3"] = f0(mean("FIXED_CAM", "in_view_pct", "S3")); V["INVIEW_P_S3"] = f0(mean("PROPOSED", "in_view_pct", "S3"))
# base motion at work
V["REPOS_P"] = f1(mean("PROPOSED", "repos_path")); V["REPOS_P_MED"] = f1(P.repos_path.median())
V["STARTS_P"] = f1(mean("PROPOSED", "repos_starts")); V["REPOS_NOHOLD"] = f1(mean("NO_HOLD", "repos_path"))
V["STARTS_NOHOLD"] = f1(mean("NO_HOLD", "repos_starts")); V["REPOS_BASE_RANGE"] = rng([mean(m, "repos_path") for m in BASE])
rep = open(f"{R}/report_numbers.txt").read()
mm = re.search(r"^PROPOSED \{'FOLLOW': '[\d.]+ m \((\d+)%\)', 'HOLD': '[\d.]+ m \((\d+)%\)', 'SEARCH': '[\d.]+ m \((\d+)%\)'\}", rep, re.M)
V["REPOS_FOLLOW_SHARE"], V["REPOS_HOLD_SHARE"], V["REPOS_SEARCH_SHARE"] = mm.groups()
# success, time-outs, waiting
k = int(P.success.sum()); lo, hi = wilson(k, n_ep)
V["SUCC_P"] = f0(100 * k / n_ep); V["SUCC_P_K"] = str(k); V["SUCC_P_CI"] = f"{lo:.0f}--{hi:.0f}"
V["SUCC_RANGE"] = rng([100 * mean(m, "success") for m in ORDER[1:]], fmt=f0)
to = P[P.reason == "timeout"]; V["TO_P"] = WORDS.get(len(to), str(len(to))) if len(to) < 10 else str(len(to))
V["TO_P"] = str(len(to)); V["TO_P_CORRECT"] = str(int((to.final_label == 0).sum()))
V["TEND_P_S1"] = f0(mean("PROPOSED", "t_end", "S1")); V["TEND_P_S3"] = f0(mean("PROPOSED", "t_end", "S3"))
V["PWAIT_P"] = f1(mean("PROPOSED", "picker_wait_t")); V["PWAIT_P_S3"] = f0(mean("PROPOSED", "picker_wait_t", "S3"))
V["PWAIT_RANGE"] = rng([mean(m, "picker_wait_t") for m in ORDER[1:]])
# safety
V["CREST_P"] = str(int(P.n_contact_rest.sum())); V["CMOV_MAX"] = str(int(max(E[E.method == m].n_contact_moving.sum() for m in ORDER)))
V["INTR_P"] = f0(mean("PROPOSED", "intr_t")); V["INTR_RANGE"] = rng([mean(m, "intr_t") for m in ORDER[1:]], fmt=f0)
V["CW_P"] = f1(mean("PROPOSED", "coworker_wait_t")); V["CW_P_MED"] = f1(P.coworker_wait_t.median())
DL = E[E.coworker_wait_t > 150].sort_values(["method", "scen", "seed"])   # mutual waiting until the time limit (checked in the trajectories)
V["N_DEADLOCK"] = WORDS.get(len(DL), str(len(DL))); V["N_DEADLOCK_WORD"] = V["N_DEADLOCK"]
V["DEADLOCK_WHO"] = join(f"{WORDS.get(n, n)} of {NAME[m]}" for m, n in DL.method.value_counts().reindex(ORDER).dropna().astype(int).items())
V["DEADLOCK_LIST"] = "; ".join(f"{NAME[r.method]} in {r.scen} with seed {r.seed}: {r.coworker_wait_t:.0f}~s" for r in DL.itertuples())
last = {}
for l in open(f"{R}/episodes.jsonl"):
    r = json.loads(l); last[(r["method"], r["scen"], r["seed"])] = r
cm = [c for (m, _, _), r in last.items() if m != "PROPOSED" for c in r.get("contacts", []) if abs(c["robot_v"]) > 0.02 or abs(c["robot_w"]) > 0.05]
V["CMOV_OTHER_RANGE"] = rng([E[E.method == m].n_contact_moving.sum() for m in ORDER[1:]], fmt=f0)
V["CMOV_SEARCH_SHARE"] = f0(100 * np.mean([c["behaviour"] == "SEARCH" for c in cm])) if cm else "0"
V["DEADLOCK_TEXT"] = open(f"{TPL}/deadlock_text.tex").read().strip()
# example episode
V["EP_SEED"] = str(EP["seed"]); V["EPISODE_TEXT"] = open(f"{TPL}/episode_text.tex").read().strip()

V["WRONG_P_MD"] = V["WRONG_P"]; V["WRONG_BASE_RANGE_MD"] = V["WRONG_BASE_RANGE"].replace("--", "–")
V["LOST_BASE_RANGE_MD"] = V["LOST_BASE_RANGE"].replace("--", "–")

def fill(name):
    s = open(f"{TPL}/{name}").read()
    for key in set(re.findall(r"@([A-Z0-9_]+)@", s)):
        if key not in V:
            raise KeyError(f"placeholder {key} in {name} has no value")
        s = s.replace(f"@{key}@", V[key])
    return s

open(f"{SEC}/results_loop.tex", "w").write(fill("results_loop.tex"))
open(f"{SEC}/discussion.tex", "w").write(fill("discussion_main.tex") + "\n" + open(f"{TPL}/discussion_limitations.tex").read() + "\n" + fill("conclusions.tex"))
abstract = fill("abstract.tex").strip()
open(f"{SEC}/abstract.tex", "w").write(abstract + "\n")
open(f"{ROOT}/manuscript/cover_letter.md", "w").write(fill("cover_letter.md"))
tex = open(TEX).read(); tex = re.sub(r"\\abstract\{.*?\}\n", lambda m: "\\abstract{" + abstract + "}\n", tex, count=1, flags=re.S)
open(TEX, "w").write(tex)
print("abstract words:", len(re.sub(r"\\[a-zA-Z]+|[{}~$]", " ", abstract).split()))

# checks of the qualitative statements of the text
checks = {
    "wrong-person time of the proposed method below every baseline": all(mean("PROPOSED", "wrong_pct") < mean(m, "wrong_pct") for m in BASE),
    "difference in wrong-person time largest in S3": max(("S1", "S2", "S3"), key=lambda s: np.mean([mean(m, "wrong_pct", s) for m in BASE]) - mean("PROPOSED", "wrong_pct", s)) == "S3",
    "no motion: higher wrong-person time overall and in S3": mean("NO_MOTION", "wrong_pct") > mean("PROPOSED", "wrong_pct") and mean("NO_MOTION", "wrong_pct", "S3") > mean("PROPOSED", "wrong_pct", "S3"),
    "no motion vs proposed wrong-person time not significant": p_holm("NO_MOTION", "wrong_pct") >= 0.05,
    "no motion: fewer correct close decisions": share("NO_MOTION", "close", "picker") < share("PROPOSED", "close", "picker"),
    "lost time significant against each baseline": pl < 0.05,
    "ambiguous time shorter in S1 than in S2 and S3": mean("PROPOSED", "uncertain_t", "S1") < min(mean("PROPOSED", "uncertain_t", "S2"), mean("PROPOSED", "uncertain_t", "S3")),
    "in view significant against fixed camera and baselines": all(p_holm(m, "in_view_pct") < 0.05 for m in ["FIXED_CAM"] + BASE),
    "fixed camera: lowest in-view share in S3": mean("FIXED_CAM", "in_view_pct", "S3") == min(mean("FIXED_CAM", "in_view_pct", s) for s in ("S1", "S2", "S3")),
    "base motion at work: proposed not lower than no hold": mean("PROPOSED", "repos_path") >= mean("NO_HOLD", "repos_path"),
    "base motion at work: no significant difference": all(p_holm(m, "repos_path") >= 0.05 for m in ORDER[1:]),
    "starts at work: no hold more starts": mean("NO_HOLD", "repos_starts") > mean("PROPOSED", "repos_starts"),
    "success: no significant difference": all(p_holm(m, "success") >= 0.05 for m in ORDER[1:]),
    "proposed: no contact with moving base": int(P.n_contact_moving.sum()) == 0,
    "proposed: all at-rest contacts": int(P.n_contact.sum()) == int(P.n_contact_rest.sum()),
    "proposed: intrusion time highest or near highest": mean("PROPOSED", "intr_t") >= np.median([mean(m, "intr_t") for m in ORDER]),
    "episode time grows from S1 to S3": mean("PROPOSED", "t_end", "S1") < mean("PROPOSED", "t_end", "S3"),
    "pan-tilt roughly doubles in-view share": 1.5 < mean("PROPOSED", "in_view_pct") / mean("FIXED_CAM", "in_view_pct") < 2.6,
    "most time-outs of the proposed method with the correct picker": int((to.final_label == 0).sum()) * 2 >= len(to),
}
for k_, ok in checks.items():
    print(("OK      " if ok else "CHECK   ") + k_)
print({k_: V[k_] for k_ in sorted(V) if k_ != "EPISODE_TEXT"})
