"""tfmsens: simulated phased-array FMC imaging (TFM, S-scan) for calibration-transfer studies."""

import os as _os

# Pin the Numba thread pool before numba is imported: honour NCPU (the pod's real CPU quota) when set,
# otherwise use all cores. Avoids a Numba config conflict on recompilation.
_os.environ.setdefault("NUMBA_NUM_THREADS", _os.environ.get("NCPU", str(_os.cpu_count() or 1)))

from .config import Config, load_config  # noqa: E402

__version__ = "0.1.0"
__all__ = ["Config", "load_config", "__version__"]
