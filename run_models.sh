#!/bin/zsh
# Steps 05c -> 10: embeddings, feature matrix, models, evaluation, SHAP/subgroups.
# Run AFTER the LLM labelling job (s05b) has finished.
#   cd <project folder>; nohup caffeinate -i ./run_models.sh > ~/data/ed-resource-ml/models_run.log 2>&1 &
set -e
cd "$(dirname "$0")"
source ~/venvs/edml/bin/activate
if pgrep -f s05b_llm_cc > /dev/null; then
  echo "The LLM labelling job (s05b) is still running. Wait until it finishes."; exit 1
fi
step() { echo; echo "=== $(date '+%H:%M:%S')  $*"; python "$@"; }

step src/s05c_embed_cc.py
step src/s07_matrix.py
# main analysis (safeguarded split): tunes LightGBM, ~30-60 min per task
step src/s08_models.py --task resource --trials 25
step src/s08_models.py --task critical --trials 25
# co-primary: all stays, no safeguard (reuses tuned parameters)
step src/s08_models.py --task resource --trials 0 --all-stays --suffix allstays
step src/s08_models.py --task critical --trials 0 --all-stays --suffix allstays
# sensitivity analyses (LightGBM, reuse tuned parameters)
step src/s08_models.py --task resource --trials 0 --models lgbm --sets A_structured,E_full --label-def strict  --suffix strict
step src/s08_models.py --task resource --trials 0 --models lgbm --sets A_structured,E_full --label-def liberal --suffix liberal
step src/s08_models.py --task resource --trials 0 --models lgbm --sets A_structured,E_full --exclude-ed-death  --suffix noeddeath
step src/s08_models.py --task resource --trials 0 --models lr,lgbm --sets C_plus_llm,E_full --llm-direct-only --suffix llmdirect
step src/s08_models.py --task critical --trials 0 --models lr,lgbm --sets C_plus_llm,E_full --llm-direct-only --suffix llmdirect
# evaluation (aggregate outputs only)
step src/s09a_descriptives.py
for t in resource critical; do
  step src/s09b_evaluate.py --task $t
  step src/s09b_evaluate.py --task $t --suffix allstays
  step src/s09b_evaluate.py --task $t --suffix llmdirect
done
for s in strict liberal noeddeath; do step src/s09b_evaluate.py --task resource --suffix $s; done
step src/s10_shap_subgroups.py
echo; echo "=== $(date '+%H:%M:%S')  ALL DONE. Tell Claude: 'run_models finished'"
