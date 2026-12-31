# source this; keeps caches inside the folder
D=${DYNOSLAM_ROOT:-$HOME/dynoslam}
source $D/miniforge3/etc/profile.d/conda.sh
conda activate dynoslam
export PIP_CACHE_DIR=$D/.cache/pip XDG_CACHE_HOME=$D/.cache MPLCONFIGDIR=$D/.cache/matplotlib MPLBACKEND=Agg
export SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy PYGAME_HIDE_SUPPORT_PROMPT=1
export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
