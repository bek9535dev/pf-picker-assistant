"""Sensitivity of the schedule selection to the weights of J_sel (Part A3.3 of the revision).
For w_wrong in {3, 5, 10} and w_uncertain in {0.1, 0.3, 0.5}, the commit schedule (eta0, eta1, T_eta, lambda_min) of
the published grid that maximises J_sel = f_correct - w_wrong f_wrong - w_uncertain f_uncertain on the calibration
split is selected (de-duplicated replay, analysis/jweights.sh), and its shares on the test split are reported. The
published schedule is not changed.   -> results_v2/jweights_summary.csv, results_v2/jweights_grid.csv"""
import os, glob, re, pandas as pd
ROOT = os.environ.get("PF_ROOT", os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
J = f"{ROOT}/results_v2/jweights"; K = ["correct", "wrong", "uncertain", "lost"]
rows = []
for f in glob.glob(f"{J}/*.csv"):
    m = re.match(r"(calib|test)_([0-9.]+_[0-9.]+_[0-9.]+_-?[0-9.]+)_(E\d)_(S\d)\.csv", os.path.basename(f))
    D = pd.read_csv(f); rows.append(D.assign(split=m.group(1), cfg=m.group(2)))
D = pd.concat(rows)
G = D.groupby(["split", "cfg"]).agg(n=("session", "size"), **{k: (k, "sum") for k in K}, sw=("wrong_switches", "sum")).reset_index()
tot = G[K].sum(1)
for k in K:
    G[k] = G[k] / tot
G["switch_per_h"] = G.sw / (tot / 3600); G.drop(columns="sw").to_csv(f"{ROOT}/results_v2/jweights_grid.csv", index=False)
cal = G[G.split == "calib"].set_index("cfg"); tst = G[G.split == "test"].set_index("cfg")
out = []
for ww in (3, 5, 10):
    for wu in (0.1, 0.3, 0.5):
        Jv = cal.correct - ww * cal.wrong - wu * cal.uncertain; c = Jv.idxmax(); t = tst.loc[c]
        out.append(dict(w_wrong=ww, w_uncertain=wu, selected=c, J_calib=round(Jv.max(), 4), published=c == "0.85_0.7_15_-1",
                        test_correct=round(100 * t.correct, 1), test_wrong=round(100 * t.wrong, 1), test_uncertain=round(100 * t.uncertain, 1),
                        test_lost=round(100 * t.lost, 1), test_switch_per_h=round(t.switch_per_h, 1)))
S = pd.DataFrame(out); S.to_csv(f"{ROOT}/results_v2/jweights_summary.csv", index=False); print(S.to_string(index=False))
print((G.assign(**{k: (100 * G[k]).round(1) for k in K})).to_string(index=False))
