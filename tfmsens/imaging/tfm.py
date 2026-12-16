"""Total focusing method (TFM): delay-and-sum over all tx-rx pairs with Hilbert envelope."""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from ..sim.geometry import Surface
from .backends.numba_backend import analytic_signal, beamform
from .delays import delay_table


@lru_cache(maxsize=1)
def _cuda_available() -> bool:
    try:
        import torch
    except ImportError:
        return False
    return bool(torch.cuda.is_available())


def resolve_backend(backend: str = "auto") -> str:
    if backend in ("numba", "torch"):
        return backend
    if backend != "auto":
        raise ValueError(f"unknown backend {backend!r}")
    return "torch" if _cuda_available() else "numba"


def tfm_batch(fmcs, x, z, surface: Surface | None = None, backend: str = "auto", **kwargs) -> np.ndarray:
    """Envelope images (B, len(z), len(x)) float32 for FMC cases sharing one geometry and grid."""
    fmcs = list(fmcs)
    if not fmcs:
        raise ValueError("no FMC cases given")
    x = np.asarray(x, dtype=float)
    z = np.asarray(z, dtype=float)
    cfg = fmcs[0].cfg
    D = delay_table(fmcs[0].el_x, x, z, surface, cfg, naive=surface is None)
    if resolve_backend(backend) == "torch":
        from .backends.torch_backend import tfm_torch
        flat = tfm_torch(fmcs, D, **kwargs)
    else:
        flat = np.empty((len(fmcs), D.shape[0]), dtype=np.float32)
        for b, f in enumerate(fmcs):
            beamform(analytic_signal(f.data), D, D, f.t0, f.fs, flat[b])
    return flat.reshape(len(fmcs), z.size, x.size)


def tfm(fmc, x, z, surface: Surface | None = None, backend: str = "auto") -> np.ndarray:
    """Envelope image (len(z), len(x)) float32.

    surface=None: straight rays at c_steel from the array (naive; also correct for contact).
    surface given: water-to-steel refraction with Fermat delays through the surface.
    """
    return tfm_batch([fmc], x, z, surface, backend)[0]
