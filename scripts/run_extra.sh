#!/bin/bash
# runs after run_all.sh: stand-still forecast baseline and the dt check
source ${DYNOSLAM_ROOT:-$HOME/dynoslam}/scripts/env.sh
cd ${DYNOSLAM_ROOT:-$HOME/dynoslam}
nice -n 10 python scripts/run_eval.py --variant static_est --horizon 10 --workers 11 > results/log_static_est_h10.txt 2>&1
nice -n 10 python scripts/run_eval.py --variant cv_acc --horizon 10 --dt 0.11 --workers 11 > results/log_cv_acc_h10_dt011.txt 2>&1
nice -n 10 python scripts/run_eval.py --variant static_est --horizon 20 --workers 11 > results/log_static_est_h20.txt 2>&1
