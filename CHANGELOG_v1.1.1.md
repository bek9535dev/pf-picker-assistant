# v1.1.1 (revision of the article, December 2026)

- `figures/png`, `figures/data`: regenerated from the 135-episode results; v1.1.0 contained the figures and data of an earlier 45-episode run (e.g. 52 s wrong-following, 2% contact), which did not match the submitted article (47 s, 5%).
- `v2/identity.py`: options for the revision analyses (`PF_ABL`, `PF_RECAL`, `PF_BOOST_GAIT`); defaults reproduce the published behaviour.
- `v2/nav.py`: option `PF_C3_ARC=1`, stop check (C3) along the braking arc; default reproduces the published behaviour.
- `analysis/revision/`: scripts of all analyses added in the revision (see its README).
- `results/revision/`: their results.
