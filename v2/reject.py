"""Reject option for the appearance-based baselines (revision, Part A1.5): "Appearance re-ID + reject" (APP_REID_REJ)
and "Online boosting + reject" (BOOST_REJ).

The confidence of the followed track is the margin of the method's own classifier: probability of the followed track
minus the best probability of another visible track (the probability itself if no other track is scored), computed
at every step on which the followed track is observed by the camera and carried forward per track otherwise (0 before
the first observation). This is the score function selected on the calibration split by the risk-coverage analysis
(analysis/risk_coverage.py, results_v2/risk_coverage_select.csv); the threshold was set on the calibration split so
that the open-loop coverage of the baseline equals that of the proposed model there (results_v2/reject_thresholds.json).
While the score is below the threshold the identity state is reported as AMBIG: the robot holds exactly as the
proposed method does when it is uncertain, and the time is counted as ambiguity."""
import os, json
import identity as ID

ROOT = os.environ.get("PF_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")))
THR = json.load(open(os.path.join(ROOT, "results_v2", "reject_thresholds.json")))


def scores(M, T, t, pose):
    """Probabilities of all visible tracks under the baseline's own classifier (read-only)."""
    sc = {}
    if isinstance(M, ID.AppearanceReID):
        for o in T.tracks:
            if o.hits >= 3:
                v = M.score(o, t)
                if v is not None:
                    sc[o.id] = v
    elif isinstance(M, ID.Boosting) and M.clf is not None:
        for o in T.tracks:
            if o.hits >= 3:
                f = M.feat(o, t, pose)
                if f is not None:
                    sc[o.id] = float(M.clf.predict_proba(f[None])[0, 1])
    return sc


class Gate:
    def __init__(self, ident, method):
        key = {"APP_REID_REJ": "APP_REID", "BOOST_REJ": "BOOST"}[method]
        self.M = ident; self.thr = float(THR[key]["threshold"]); self.last = {}; self.n_reject = 0

    def update(self, tracker, t, pose):
        tr, st = self.M.__class__.target(self.M, tracker)              # the method's own (ungated) target
        if tr is None:
            return
        sc = scores(self.M, tracker, t, pose)
        if tr.id in sc:
            others = [v for k, v in sc.items() if k != tr.id]
            self.last[tr.id] = sc[tr.id] - max(others) if others else sc[tr.id]

    def score(self, tid):
        return self.last.get(tid, 0.0)

    def gate(self, res):
        tr, st = res
        if st == "TRACK" and tr is not None and self.score(tr.id) < self.thr:
            self.n_reject += 1
            return tr, "AMBIG"
        return tr, st
