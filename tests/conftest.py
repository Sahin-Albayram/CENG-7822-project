"""pytest setup. Limit CPU threads: the tests are small, and with all 16 cores they starve a
training run on the same machine (and get slower themselves). Written by AI agent."""

import torch

torch.set_num_threads(3)
