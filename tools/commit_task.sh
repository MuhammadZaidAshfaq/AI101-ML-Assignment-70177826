#!/usr/bin/env bash
# Commit the output of one task run as separate, meaningful commits.
#   ./tools/commit_task.sh A2
# Run it after the notebook has been executed and the report built.
set -e
T=${1:?usage: commit_task.sh <TASK>  e.g. A2}
case "$T" in
  A1) D=A1_Breast_Cancer;;      A2) D=A2_Concrete_Strength;;  A3) D=A3_Dry_Bean;;
  B1) D=B1_Fake_Job_Postings;;  B2) D=B2_Wine_Reviews;;       B3) D=B3_Clothing_Reviews;;
  C1) D=C1_EN_UR_Translation;;  C2) D=C2_News_Summarisation;; C3) D=C3_Image_Captioning;;
  *) echo "unknown task $T"; exit 1;;
esac
git add "$D/figures"      && git commit -m "$T: EDA and result figures from the notebook run" || true
git add "$D/results.json" && git commit -m "$T: test-set metrics written by the notebook"     || true
git add "$D/${T}_notebook.ipynb" && git commit -m "$T: executed notebook with outputs"        || true
git add "$D/report"       && git commit -m "$T: build report PDF from the notebook results"   || true
echo "done - $(git rev-list --count HEAD) commits on this branch"
