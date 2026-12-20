"""pytest setup. Limit CPU threads: the tests are small, and with all 16 cores they starve a
training run on the same machine (and get slower themselves). Written by AI agent."""

import os

# Before importing torch: the linear-algebra libraries otherwise start one thread per core in every
# process, and test groups run in parallel starve each other (26 s became > 170 s).
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(v, "3")

import torch

torch.set_num_threads(3)
