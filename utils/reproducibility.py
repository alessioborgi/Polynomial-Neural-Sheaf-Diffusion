"""
    - Deterministic / reproducibility hardening (per-fold seeding, deterministic flags)

"""

import os
import random
from typing import Any, List

import torch
import numpy as np
import wandb
from tqdm import tqdm
from torch_geometric.data import Data



#### WANDB utils ####
def reset_wandb_env():
    ''' Clear any WANDB_ env vars that might interfere with wandb.init()'''
    exclude = {"WANDB_PROJECT", "WANDB_ENTITY", "WANDB_API_KEY"}
    for k in list(os.environ.keys()):
        if k.startswith("WANDB_") and k not in exclude:
            del os.environ[k]


# reproducibility.py

import os
import random
import numpy as np
import torch


def truthy(x) -> bool:
    return str(x).lower() in ("1", "true", "yes", "y", "on")


def fold_seed(base_seed: int, fold: int) -> int:
    """
        Unique seed mapping: base_seed + fold --> unique seed.
    """
    return int(base_seed) + 10_000 * int(fold)


def set_reproducible(seed: int, deterministic: bool = True, strict: bool = False):
    """
        Set and makes the model output to be Reproducible.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)

    if deterministic:
        # cuBLAS determinism.
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

        # Reduce numeric drift.
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

        if strict:
            # May raise if nondeterministic ops are used (common with scatter/sparse).
            try:
                torch.use_deterministic_algorithms(True)
                torch.set_deterministic_debug_mode("warn")  # "error" for stricter
            except Exception:
                pass
