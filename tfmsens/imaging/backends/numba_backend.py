"""Numba CPU backend: analytic signal and the delay-and-sum kernel (prange over pixels, all cores)."""

from __future__ import annotations

import math

import numpy as np
import scipy.fft
from numba import njit, prange


FFT_WORKERS = -1  # set to 1 inside single-threaded worker processes


def analytic_signal(x) -> np.ndarray:
    """Complex analytic signal along the last axis (FFT Hilbert transform), complex64."""
    x = np.asarray(x)
    n = x.shape[-1]
    N = scipy.fft.next_fast_len(n, real=False)
    X = scipy.fft.fft(x, n=N, axis=-1, workers=FFT_WORKERS)
    h = np.zeros(N, dtype=X.real.dtype)
    h[0] = 1.0
    if N % 2 == 0:
        h[1:N // 2] = 2.0
        h[N // 2] = 1.0
    else:
        h[1:(N + 1) // 2] = 2.0
    X *= h
    y = scipy.fft.ifft(X, axis=-1, workers=FFT_WORKERS)[..., :n]
    return np.ascontiguousarray(y, dtype=np.complex64)


@njit(parallel=True, fastmath=True, cache=True)
def _bf(A, tdel, rdel, t0, fs, out):
    """out[p] = |mean over pairs (j, r) of A[j, r] interpolated at tdel[p, j] + rdel[p, r]|."""
    npix = tdel.shape[0]
    ntx = tdel.shape[1]
    nrx = rdel.shape[1]
    nt = A.shape[2]
    norm = 1.0 / (ntx * nrx)
    for p in prange(npix):
        acc = 0j
        for j in range(ntx):
            for r in range(nrx):
                pos = (tdel[p, j] + rdel[p, r] - t0) * fs
                i0 = int(math.floor(pos))
                if i0 >= 0 and i0 < nt - 1:
                    f = pos - i0
                    acc += (1.0 - f) * A[j, r, i0] + f * A[j, r, i0 + 1]
        out[p] = abs(acc) * norm


def beamform(A: np.ndarray, tdel: np.ndarray, rdel: np.ndarray, t0: float, fs: float, out: np.ndarray) -> None:
    """Delay-and-sum envelope. A: complex64 (n_tx, n_rx, n_t); tdel (npix, n_tx) and rdel (npix, n_rx) in s."""
    _bf(A, np.ascontiguousarray(tdel, dtype=np.float64), np.ascontiguousarray(rdel, dtype=np.float64),
        float(t0), float(fs), out)
