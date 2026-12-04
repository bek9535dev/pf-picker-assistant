#!/bin/bash
PF_ROOT=${PF_ROOT:-$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)}; export PF_ROOT
# make_splits.sh: symlink directories of the dataset splits (calibration seeds 101-110, evaluation seeds 111-116)
cd $PF_ROOT/dataset_v2; mkdir -p splits/calib splits/test
for d in sessions/E*_S*_seed*; do
  s=${d##*seed}; n=$(basename $d)
  [ -s $d/result.json ] || continue
  if [ $s -le 110 ]; then ln -sfn ../../$d splits/calib/$n; else ln -sfn ../../$d splits/test/$n; fi
done
echo calib $(ls splits/calib | wc -l) test $(ls splits/test | wc -l)
