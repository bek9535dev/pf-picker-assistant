#!/bin/bash
PF_ROOT=${PF_ROOT:-$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)}; export PF_ROOT
# build_package.sh: the complete system as four independent ZIP files of at most 340 MB (see README.md, "Package parts").
set -e
ROOT=$PF_ROOT; OUT=/home/claude/package; N=picker_assistant_sensors_2026
rm -rf $OUT; mkdir -p $OUT/$N
cd $ROOT
tar -cf - --exclude='locks' --exclude='__pycache__' --exclude='*.pyc' --exclude='plugin/build' \
    README.md env.sh urdf worlds models plugin scripts data dataset results figures figures_source logs | tar -xf - -C $OUT/$N
tar -cf - --exclude='_body.docx' --exclude='_pandoc.tex' --exclude='*.aux' --exclude='*.log' --exclude='*.blg' \
    --exclude='*.out' --exclude='*.synctex.gz' manuscript | tar -xf - -C $OUT/$N
cd $OUT
zip -q -r part1_manuscript_code_results.zip $N/README.md $N/env.sh $N/manuscript $N/figures_source $N/figures $N/scripts \
    $N/results $N/data $N/urdf $N/plugin $N/worlds $N/logs
zip -q -r part2_dataset_S1_S2.zip $N/dataset -x "$N/dataset/sessions/S3_*"
zip -q -r part3_dataset_S3.zip $N/dataset -x "$N/dataset/sessions/S1_*" "$N/dataset/sessions/S2_*"
zip -q -r part4_models.zip $N/models
ls -la $OUT
