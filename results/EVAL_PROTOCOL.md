# Closed-loop evaluation protocol (Gazebo, held-out seeds 201+)

Changes of the simulation relative to the recorded dataset (26 Nov 2026), identical for every method:
- People model (v2/people.py): gridlock among people — a person that cannot move for 10 s while another person is
  within 1.2 m squeezes past the other people for 3 s (racks and robot still respected). Deployed 26 Nov 09:25.
  Old version: v2/archive/people_pre_gridlock_2611.py.
- Basket handover (v2/scenario.py, PF_HANDOVER=1 default): at the dispatch point the picker stands at least 4 s and
  until the robot has been within 2 m for 1 s, at most 30 s (the recorded dataset used a fixed 4-s stand, so a robot
  a few metres behind at the end failed although it was following correctly). Metrics: handover_wait, handover_ok.
  Old versions: v2/archive/people_pre_handover_2611.py, v2/archive/scenario_pre_handover_2611.py.

Success: picker done, final target = picker, robot within 3.5 m of the picker at the end, no contact.

Identity parameters: data/v2/identity_model.json (copy of the calibration of the calibration split, seeds 101-110,
see v2/identity_calibrate_all.sh and results_v2/tune/calib_summary.csv for the commit schedule).
Picker-state models: data/v2/picker_state_model.joblib (all features), picker_state_model_noskel.joblib (NO_SKEL).

Round 2 (26 Nov 2026, from 20:40; round 1 = results_v2/eval_round1, 41 episodes, discarded after the analysis of
its failures — the robot lost the picker after holding in ambiguity, see claude/Sensors_v2_holat.md):
- Basket scan re-anchoring for every method (runner.scan_event, identity.Base.anchor): during a visit, after the
  picker has stood 1 s within 1 m of the robot, the identity is set to the track nearest to the robot (< 1.2 m).
- Fusion-based methods (PROPOSED, NO_SKEL, RULE_INTENT, NO_HOLD): follow-to-verify in ambiguity (most probable
  candidate P >= 0.4 farther than 2.5 m: drive to 2 m short of it at <= 0.8 m/s) and coasting after the loss of the
  picker's track while walking (towards p_e + v_e min(a + 1, 3) for up to 6 s at <= 0.9 m/s).
- Development checks of these changes: calibration seed 105 only (results_v2/dev_closed*).

Round 3 (26 Nov 2026, from 22:20; round 2 = results_v2/eval_round2, 18 episodes, stopped):
- identity: acting threshold of a continuity hypothesis ETA_ACT = 0.5 (the robot keeps following the most probable
  continuation of the picker's track while the event stays open; commit rule unchanged); open-loop check on the
  calibration split: correct 53 -> 56 %, wrong 4.3 -> 5.3 %, uncertain 33 -> 29 %.
- basket scan anchors only a standing track (speed < 0.3 m/s) — in round 2 a passing co-worker was anchored twice.
- Final evaluation seeds: 202-206 (fresh). Seed 201 was inspected episode by episode in rounds 1-2 and is therefore
  development data of the closed loop, reported separately if at all. Round 3 restarted 22:45 on 202-206.

## Primary endpoints and headline method (fixed 28 Nov 2026 14:35, before the last 9 episodes and before the final summary)
- Headline method: PROPOSED (full model, hold state included), as specified before round 3. NO_HOLD, NO_SKEL and
  RULE_INTENT are reported as ablations; no configuration is promoted after seeing the final results.
- Co-primary endpoints: (1) wrong-following time per episode, (2) episode success (definition above).
  Both are reported with 95 % bootstrap CIs over seeds and paired tests (Wilcoxon / exact McNemar) vs. every
  baseline, Holm-corrected over the 3 baselines x 2 endpoints.
- Secondary: identity switches per hour, ambiguity time, lost time, following lag, contacts, task time, blocking.
- All 7 methods appear in the main table; all metrics are reported whichever direction they go.
