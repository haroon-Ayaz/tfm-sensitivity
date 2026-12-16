# Shared contract

Agent T1 (physics: simulator, imaging, surface) implements `tfmsens/config.py`, `tfmsens/sim/`, `tfmsens/imaging/`.
Agent T2 (calibration, POD, transfer, docs) codes against this and may stub it until T1 lands.
Add freely; do not rename; document changes here. SI units everywhere (m, s, Hz). 2D: x lateral, z depth (down).

```python
# tfmsens/config.py: single source of physical constants, loaded from config/default.yaml
@dataclass(frozen=True)
class Config:
    c_steel: float = 5900.0      # longitudinal, m/s
    c_water: float = 1480.0
    f0: float = 5e6              # centre frequency
    n_cycles: float = 3.0        # toneburst length
    n_el: int = 64
    pitch: float = 0.6e-3
    fs: float = 100e6            # sampling rate (>= 50 MHz)
    atten_db_per_m_steel: float = 20.0    # illustrative
    noise_std: float = 0.0
    seed: int = 0
def load_config(path=None, **overrides) -> Config

# tfmsens/sim/geometry.py
@dataclass(frozen=True)
class Surface:                    # steel front surface z = profile(x); for contact inspection use kind="contact"
    kind: str                    # "contact" | "flat" | "convex" | "concave"  (immersion for the last three)
    water_path: float = 0.0      # array-to-surface distance at the array centre (immersion)
    radius: float = float("inf") # curvature radius for convex/concave
    def z(self, x: np.ndarray) -> np.ndarray

@dataclass(frozen=True)
class Scatterer:                 # side-drilled hole modelled as a point scatterer
    x: float; z: float           # z measured from the array plane (array at z = 0)
    diameter: float              # m; amplitude scales with diameter (document the law used)

@dataclass(frozen=True)
class Specimen:
    surface: Surface
    thickness: float             # backwall depth below the front surface
    scatterers: tuple[Scatterer, ...]

# tfmsens/sim/fmc.py
@dataclass
class FMC:
    data: np.ndarray             # float32 (n_tx, n_rx, n_t)
    fs: float
    t0: float                    # time of sample 0
    el_x: np.ndarray             # element x positions (n_el,)
    cfg: Config
    specimen: Specimen
def simulate_fmc(specimen: Specimen, cfg: Config, rng: np.random.Generator | None = None) -> FMC
def simulate_fmc_batch(specimens: Sequence[Specimen], cfg: Config, seeds: Sequence[int], workers: int | None = None) -> list[FMC]

# tfmsens/imaging/
def tfm(fmc: FMC, x: np.ndarray, z: np.ndarray, surface: Surface | None = None,
        backend: str = "auto") -> np.ndarray
    """Envelope image (len(z), len(x)), float32. surface=None: straight rays at c_steel from the array (the
    'naive' method, also correct for contact). surface given: water-to-steel refraction, delays by Fermat
    (minimise total time over surface points). backend: 'numba' (CPU, all cores), 'torch' (CUDA), 'auto'."""
def sscan(fmc: FMC, angles_deg: np.ndarray, focal_depth: float, x: np.ndarray, z: np.ndarray) -> np.ndarray
def extract_surface(fmc: FMC) -> Surface | Callable   # profile from front-wall echoes (immersion)
def peak_amplitude(image: np.ndarray, x: np.ndarray, z: np.ndarray, x0: float, z0: float, radius: float) -> float
```
