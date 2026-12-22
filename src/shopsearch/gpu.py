"""GPU memory guard for the shared GPU.

Under Windows (WDDM) a CUDA job that outgrows free GPU memory is not stopped with an
out-of-memory error: the driver pages to system RAM and the job slows 50x or stalls. Capping our
own allocator turns that into a clean failure, and before failing the caching allocator frees
its cache and retries. The cap is SHOPSEARCH_GPU_FRACTION of total memory (default 0.18, about
4.6 GB on a 24 GB card; 0 disables it).
"""

from __future__ import annotations

import os


def limit_gpu_memory() -> None:
    import torch

    frac = float(os.environ.get("SHOPSEARCH_GPU_FRACTION", "0.18"))
    if torch.cuda.is_available() and frac > 0:
        torch.cuda.set_per_process_memory_fraction(frac)
