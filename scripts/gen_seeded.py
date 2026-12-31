# seeds numpy, then runs the bundled generator unchanged: gen_seeded.py SEED <generator args>
import os, runpy, sys
sys.path.insert(0, os.getcwd())  # run from pyminisim/
import numpy as np

seed = int(sys.argv[1])
np.random.seed(seed)
sys.argv = ["examples.data_generator"] + sys.argv[2:]
runpy.run_module("examples.data_generator", run_name="__main__", alter_sys=True)
