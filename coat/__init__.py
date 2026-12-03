import os

__version__ = "1.0.0"

_THREADS = max(1, int(os.environ.get("COAT_NUM_THREADS", "2")))
for _var in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_var, str(_THREADS))
try:
    import torch

    torch.set_num_threads(_THREADS)
except Exception:
    pass
