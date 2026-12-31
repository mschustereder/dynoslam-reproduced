#!/bin/bash
# 12 shards x 500 episodes, seed = shard index; shard 0 becomes the test split
source ${DYNOSLAM_ROOT:-$HOME/dynoslam}/scripts/env.sh
cd ${DYNOSLAM_ROOT:-$HOME/dynoslam}/dynoslam/pyminisim
for s in $(seq 0 11); do
  nice -n 10 python ../../scripts/gen_seeded.py $s --mode dataset --num_episodes 500 \
    --ped_count 1 15 --speed_range 0.8 1.5 --tau_range 0.2 0.6 \
    --output ../../data_gen/shard_$s.csv > ../../data_gen/shard_$s.log 2>&1 &
done
wait
