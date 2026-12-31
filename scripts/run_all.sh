#!/bin/bash
source ${DYNOSLAM_ROOT:-$HOME/dynoslam}/scripts/env.sh
cd ${DYNOSLAM_ROOT:-$HOME/dynoslam}
for v in cv_nokin cv_acc gat_stoch gat_det gat_det_nonoise gat_stoch_cleanpred gat_det_nonoise_sk005; do
  nice -n 10 python scripts/run_eval.py --variant $v --horizon 10 --workers 11 > results/log_${v}_h10.txt 2>&1
done
for v in cv_nokin cv_acc gat_stoch gat_det gat_det_nonoise; do
  nice -n 10 python scripts/run_eval.py --variant $v --horizon 20 --workers 11 > results/log_${v}_h20.txt 2>&1
done
