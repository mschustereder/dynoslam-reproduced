#!/bin/bash
# builds scripts/cv_dynamic_slam_acc.py from upstream slam/cv_dynamic_slam.py with the acceleration factor re-enabled (lines 115-117)
ROOT=${DYNOSLAM_ROOT:-$HOME/dynoslam}
sed -e 's/from \.base_dynamic_slam/from slam.base_dynamic_slam/' \
    -e 's/class CVDynamicSLAM(/class CVDynamicSLAMAcc(/' \
    -e '115,117s/# //' \
    "$ROOT/dynoslam/slam/cv_dynamic_slam.py" > "$(dirname "$0")/cv_dynamic_slam_acc.py"
