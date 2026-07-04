"""Global determinism utilities.

Import and call seed_everything(seed) at the start of every script so that
training, evaluation, and the degradation experiments are reproducible.

The primary reported run uses SEED = 0. The five repeated runs used for the
statistical tests (Comment H5) use SEEDS = [0, 1, 2, 3, 4].
"""
import os
import random

import numpy as np

SEED = 0
SEEDS = [0, 1, 2, 3, 4]


def seed_everything(seed: int = SEED) -> int:
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # required for
    # deterministic CUDA matmul under PyTorch
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except Exception:
            pass
    except ImportError:
        pass
    return seed
