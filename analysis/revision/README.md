# Analyses of the revision (Sensors, manuscript sensors-4787216)

These scripts produce every new number of the revised article. No new Gazebo episode was run. The inputs are:

- the released records of the 1215 closed-loop episodes;
- the 144 recorded sessions;
- the published open-loop replay.

`run_revision.sh` runs them in order. Results are written to `results/revision/` and `results_v2/`.

| Script | Reviewer comment | What it computes |
|---|---|---|
| `contacts.py` | R3-2 | Contacts at leg level (as published) and with the whole body. The whole body is the convex hull of the motion-capture joints below the tote top, per clip. Also the robot speed at every contact onset. |
| `contacts2.py` | R3-2 | Gait-phase bounds of whole-body contact: 40 frames of the current clip per step. "Certain" means all frames intersect the footprint, "possible" means any frame does. |
| `braking.py` | R3-1 | Stopping manoeuvre from every executed step, along the straight path checked by (C3) and along the braking arc, against the present position of every person. |
| `stop_test.py` | R3-1 | Sudden-stop test in the offline kinematic simulator. People stop abruptly and the command is executed with a 0.1 s delay. Run with `PF_C3_ARC=0/1`. |
| `static_exact.py`, `static_clearance2.py` | R3-7 | Exact penetration of the robot footprint into the static collision models along the true path. |
| `posterior_recal.py` | R1-10, R2 | Three-parameter recalibration of the identification posterior (temperature, prior exponent, null offset), with ECE and Brier score. |
| `lso_params.py` | R3-6 | Leave-subject-out population statistics of the person-dependent cues (4 folds of the 16 motion-capture subjects). |
| `full_step_bench.py` | R1-8, R3-8 | Wall-clock time of the complete on-board control step without the simulator, on recorded sensor streams. |

## Options added to the code (default off, the published behaviour is unchanged)

| Option | File | Effect |
|---|---|---|
| `PF_ABL=uniform_prior` | `v2/identity.py` | Ablation: uniform prior over the candidates instead of the measured switch priors. |
| `PF_ABL=no_null` | `v2/identity.py` | Ablation: no null hypothesis. |
| `PF_ETA=e,e,T` | `v2/identity.py` | Fixed commit threshold. |
| `PF_RECAL=T,a,beta` | `v2/identity.py` | Recalibrated posterior. The fitted values are in `results/revision/recal_params.json`. |
| `PF_BOOST_GAIT=1` | `v2/identity.py` | Online boosting with the laser cruise speed and step length added as gait features. |
| `PF_C3_ARC=1` | `v2/nav.py` | Stop check (C3) along the braking arc (Equation 13 of the revised article). |
