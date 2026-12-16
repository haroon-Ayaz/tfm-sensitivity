"""PyTorch CUDA backend: gather-based delay-and-sum, batched over FMC cases. Imported lazily.

Not exercised on machines without CUDA. Precision: float32 throughout (float16 is not used because
time-of-flight errors of a fraction of a sample at fs = 100 MHz are not acceptable for the envelope).
"""

from __future__ import annotations

import numpy as np

from .numba_backend import analytic_signal


def tfm_torch(fmcs, D: np.ndarray, device: str = "cuda", batch_chunk: int = 4, pix_chunk: int = 512) -> np.ndarray:
    """Envelope images for a list of FMC cases sharing one delay table D (npix, n_el). Returns (B, npix) float32."""
    import torch

    dev = torch.device(device)
    ne = D.shape[1]
    P = ne * ne
    npix = D.shape[0]
    Dt = torch.as_tensor(D, dtype=torch.float32, device=dev)
    ii = torch.arange(ne, device=dev)
    tx = ii.repeat_interleave(ne)  # pair index p = j * ne + r
    rx = ii.repeat(ne)
    out = np.empty((len(fmcs), npix), dtype=np.float32)
    for b0 in range(0, len(fmcs), batch_chunk):
        grp = fmcs[b0:b0 + batch_chunk]
        B = len(grp)
        nt = max(f.data.shape[-1] for f in grp)
        A = np.zeros((B, P, nt), dtype=np.complex64)
        for i, f in enumerate(grp):
            an = analytic_signal(f.data)
            A[i, :, :an.shape[-1]] = an.reshape(P, -1)
        Ar = torch.as_tensor(np.ascontiguousarray(A.real), device=dev)
        Ai = torch.as_tensor(np.ascontiguousarray(A.imag), device=dev)
        t0 = torch.tensor([float(f.t0) for f in grp], dtype=torch.float32, device=dev).view(B, 1, 1)
        fs = torch.tensor([float(f.fs) for f in grp], dtype=torch.float32, device=dev).view(B, 1, 1)
        acc = torch.empty((B, npix), dtype=torch.float32, device=dev)
        with torch.no_grad():
            for p0 in range(0, npix, pix_chunk):
                p1 = min(npix, p0 + pix_chunk)
                Dp = Dt[p0:p1]
                tau = (Dp[:, tx] + Dp[:, rx]).t().unsqueeze(0)          # (1, P, pc)
                pos = (tau - t0) * fs                                    # (B, P, pc)
                valid = ((pos >= 0) & (pos < nt - 1)).float()
                i0 = torch.floor(pos).clamp(0, nt - 2)
                frac = pos - i0
                i0l = i0.long()
                re = torch.gather(Ar, 2, i0l) * (1 - frac) + torch.gather(Ar, 2, i0l + 1) * frac
                im = torch.gather(Ai, 2, i0l) * (1 - frac) + torch.gather(Ai, 2, i0l + 1) * frac
                re = (re * valid).sum(dim=1)
                im = (im * valid).sum(dim=1)
                acc[:, p0:p1] = torch.sqrt(re * re + im * im) / P
        out[b0:b0 + B] = acc.cpu().numpy()
    return out
