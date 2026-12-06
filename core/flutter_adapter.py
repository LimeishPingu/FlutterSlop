#!/usr/bin/env python3
"""
Adapter between the RamSTARS geometry/aero model and the FlutterShy Python port.

FlutterShy works in ft / slug / lb units and expects a flight-condition vector
(Mach, velocity, altitude/density, speed of sound).  This module converts the
SI geometry/material inputs used by aero_calculator.py, runs the FlutterShy
fin flutter analysis, and returns SI and imperial results.

The adapter is intentionally thin: it does not modify FlutterShy itself.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional
import csv

import numpy as np

from fluttershy_python import atmos, calculate_fin_properties, flutter_shy
from fin_frequencies import JointProperties, compute_fin_frequencies

M_TO_FT = 1.0 / 0.3048
KG_TO_SLUG = 1.0 / 14.5939029372
PA_TO_LB_FT2 = 0.020885434233
KG_M3_TO_SLUG_FT3 = 0.00194032033
MPS_TO_FPS = M_TO_FT


@dataclass
class FinMaterial:
    name: str
    youngs_modulus_pa: float
    density_kg_m3: float
    poisson_ratio: float = 0.30
    shear_knockdown: float = 1.0
    shear_modulus_pa: Optional[float] = None
    flexural_strength_pa: Optional[float] = None

    @property
    def shear_modulus(self) -> float:
        if self.shear_modulus_pa is not None:
            return self.shear_modulus_pa
        return (
            self.shear_knockdown
            * self.youngs_modulus_pa
            / (2.0 * (1.0 + self.poisson_ratio))
        )


# Typical bulk/effective properties.  FDM parts are strongly anisotropic and
# infill-dependent; treat these as screening values, not allowables.  Composite
# presets apply a 0.7 shear knockdown to the isotropic E/[2(1+nu)] estimate.
# For critical fins, replace E/G and strength with measured print-direction data.
DEFAULT_MATERIALS = {
    "g10_fr4": FinMaterial(
        "G10/FR4", 20.0e9, 1850.0, 0.30,
        shear_knockdown=0.7, flexural_strength_pa=300.0e6
    ),
    "fiberglass": FinMaterial(
        "Fiberglass composite", 20.0e9, 1850.0, 0.30,
        shear_knockdown=0.7, flexural_strength_pa=250.0e6
    ),
    "carbon_fiber": FinMaterial(
        "Carbon fiber composite", 70.0e9, 1600.0, 0.30,
        shear_knockdown=0.7, flexural_strength_pa=600.0e6
    ),
    "aluminum_6061": FinMaterial(
        "Aluminum 6061-T6", 68.9e9, 2700.0, 0.33,
        flexural_strength_pa=275.0e6
    ),
    "plywood": FinMaterial(
        "Plywood", 8.0e9, 680.0, 0.30,
        shear_knockdown=0.7, flexural_strength_pa=60.0e6
    ),
    "balsa": FinMaterial(
        "Balsa", 3.0e9, 170.0, 0.30,
        shear_knockdown=0.7, flexural_strength_pa=20.0e6
    ),
    # Fused-filament / resin 3D-print materials.
    "pla": FinMaterial(
        "PLA", 3.5e9, 1240.0, 0.35, flexural_strength_pa=90.0e6
    ),
    "petg": FinMaterial(
        "PETG", 2.1e9, 1270.0, 0.38, flexural_strength_pa=65.0e6
    ),
    "abs": FinMaterial(
        "ABS", 2.1e9, 1040.0, 0.35, flexural_strength_pa=45.0e6
    ),
    "asa": FinMaterial(
        "ASA", 2.1e9, 1070.0, 0.35, flexural_strength_pa=50.0e6
    ),
    "nylon": FinMaterial(
        "Nylon (PA12/PA6)", 2.0e9, 1100.0, 0.39,
        flexural_strength_pa=70.0e6
    ),
    "polycarbonate": FinMaterial(
        "Polycarbonate", 2.35e9, 1200.0, 0.37,
        flexural_strength_pa=75.0e6
    ),
    "tpu": FinMaterial(
        "TPU (flexible)", 0.05e9, 1200.0, 0.48,
        flexural_strength_pa=20.0e6
    ),
    "cf_pla": FinMaterial(
        "Carbon-fiber PLA", 6.0e9, 1250.0, 0.35,
        shear_knockdown=0.7, flexural_strength_pa=100.0e6
    ),
    "cf_petg": FinMaterial(
        "Carbon-fiber PETG", 5.0e9, 1300.0, 0.35,
        shear_knockdown=0.7, flexural_strength_pa=90.0e6
    ),
    "glass_petg": FinMaterial(
        "Glass-filled PETG", 3.5e9, 1350.0, 0.35,
        shear_knockdown=0.7, flexural_strength_pa=75.0e6
    ),
    "polypropylene": FinMaterial(
        "Polypropylene", 1.5e9, 900.0, 0.42,
        flexural_strength_pa=35.0e6
    ),
    "hips": FinMaterial(
        "HIPS", 2.0e9, 1040.0, 0.35, flexural_strength_pa=30.0e6
    ),
    "pmma": FinMaterial(
        "PMMA/acrylic", 3.0e9, 1180.0, 0.35,
        flexural_strength_pa=70.0e6
    ),
    "pei_ultem": FinMaterial(
        "PEI/Ultem", 3.2e9, 1270.0, 0.36,
        flexural_strength_pa=100.0e6
    ),
    "peek": FinMaterial(
        "PEEK", 3.6e9, 1300.0, 0.38, flexural_strength_pa=110.0e6
    ),
}


_MATERIAL_ALIASES = (
    ("cf petg", "cf_petg"),
    ("carbon fiber petg", "cf_petg"),
    ("carbon petg", "cf_petg"),
    ("cf pla", "cf_pla"),
    ("carbon fiber pla", "cf_pla"),
    ("carbon pla", "cf_pla"),
    ("glass filled petg", "glass_petg"),
    ("glass petg", "glass_petg"),
    ("polycarbonate", "polycarbonate"),
    ("polypropylene", "polypropylene"),
    ("acrylic", "pmma"),
    ("pmma", "pmma"),
    ("ultem", "pei_ultem"),
    ("pei", "pei_ultem"),
    ("peek", "peek"),
    ("hips", "hips"),
    ("fiberglass", "fiberglass"),
    ("g10", "g10_fr4"),
    ("fr4", "g10_fr4"),
    ("carbon fiber", "carbon_fiber"),
    ("carbon", "carbon_fiber"),
    ("aluminum", "aluminum_6061"),
    ("plywood", "plywood"),
    ("balsa", "balsa"),
    ("pla", "pla"),
    ("petg", "petg"),
    ("abs", "abs"),
    ("asa", "asa"),
    ("nylon", "nylon"),
    ("tpu", "tpu"),
)


def material_key_from_name(name):
    """Map an OpenRocket material name to a ``DEFAULT_MATERIALS`` key.

    Returns ``None`` when the name is unknown so the caller can decide whether
    to warn or fall back.  Specific composite aliases are checked before the
    generic base-polymer names.
    """
    if not name:
        return None
    text = str(name).casefold().replace("_", " ").replace("-", " ")
    for alias, key in _MATERIAL_ALIASES:
        if alias in text:
            return key
    return None



def _as_array(value, n: int) -> np.ndarray:
    arr = np.atleast_1d(np.asarray(value, dtype=float))
    if arr.size == 1:
        return np.full(n, float(arr[0]))
    if arr.size != n:
        raise ValueError(f"Expected scalar or length-{n} array, got length {arr.size}")
    return arr


def compute_fin_flutter(
    fin_props: dict,
    material: FinMaterial,
    mach: np.ndarray,
    velocity_mps: np.ndarray,
    altitude_m: np.ndarray,
    *,
    airfoil: str = "hexagonal",
    chamfer_height_m: Optional[float] = None,
    frequency_model: str = "transfer",
    root_spring_stiffness: Optional[float] = None,
    joint_properties: Optional[JointProperties] = None,
    bending_freq_rad_s: Optional[float] = None,
    torsion_freq_rad_s: Optional[float] = None,
    cg_fraction: float = 0.50,
    elastic_axis_fraction: float = 0.50,
    g_h: float = 0.005,
    g_alpha: float = 0.005,
    subsonic_correction: str = "none",
    mach_gate: float = 1.01,
    invk_step: float = 0.001,
    invk_max: float = 8.0,
) -> dict:
    """
    Run FlutterShy for a fin over a flight-condition vector.

    Parameters
    ----------
    fin_props : dict
        RamSTARS fin dict: cr, ct, span, thickness, fin_count, ...
    material : FinMaterial
    mach, velocity_mps, altitude_m : arrays
        Flight-condition vectors.  ``altitude_m`` is used for the atmosphere.
    airfoil : str
        FlutterShy airfoil model: rectangular, hexagonal, diamond, biconvex.
    cg_fraction, elastic_axis_fraction : float
        Chord-normalized cg and elastic-axis locations (0 = LE, 1 = TE).
    """
    mach = np.atleast_1d(np.asarray(mach, dtype=float))
    velocity_mps = np.atleast_1d(np.asarray(velocity_mps, dtype=float))
    altitude_m = np.atleast_1d(np.asarray(altitude_m, dtype=float))
    n = max(len(mach), len(velocity_mps), len(altitude_m))
    mach = _as_array(mach, n)
    velocity_mps = _as_array(velocity_mps, n)
    altitude_m = _as_array(altitude_m, n)

    fin_input = {
        "rootchord": float(fin_props["cr"]) * M_TO_FT,
        "tipchord": float(fin_props["ct"]) * M_TO_FT,
        "span": float(fin_props["span"]) * M_TO_FT,
        "thickness": float(fin_props["thickness"]) * M_TO_FT,
        "airfoil": airfoil,
        "density": material.density_kg_m3 * KG_M3_TO_SLUG_FT3,
        "E": material.youngs_modulus_pa * PA_TO_LB_FT2,
        "poisson": material.poisson_ratio,
    }
    if airfoil.lower() == "hexagonal" and chamfer_height_m is not None:
        fin_input["chamferHeight"] = float(chamfer_height_m) * M_TO_FT
    fin = calculate_fin_properties(fin_input)

    # Optional measured/FEA frequencies override the beam estimates.
    if bending_freq_rad_s is not None or torsion_freq_rad_s is not None:
        if bending_freq_rad_s is not None:
            fin["freq_h"] = float(bending_freq_rad_s)
        if torsion_freq_rad_s is not None:
            fin["freq_alpha"] = float(torsion_freq_rad_s)
    else:
        fh, fa = compute_fin_frequencies(
            fin_props,
            material.youngs_modulus_pa,
            material.shear_modulus,
            material.density_kg_m3,
            model=frequency_model,
            root_spring=root_spring_stiffness,
            joint=joint_properties,
            poisson=material.poisson_ratio,
        )
        fin["freq_h"] = fh
        fin["freq_alpha"] = fa

    altitude_ft = altitude_m * M_TO_FT
    rho, _p, _t, a, _mu = atmos(altitude_ft)
    rho = np.atleast_1d(rho)
    a = np.atleast_1d(a)
    rho = _as_array(rho, n)
    a = _as_array(a, n)

    velocity_fps = velocity_mps * MPS_TO_FPS
    b = float(fin["b"])
    m = float(fin["m"])
    mu = m / (np.pi * rho * b * b)

    params = {
        "c": float(fin["c"]),
        "m": m,
        "x_bar": _as_array(cg_fraction, n),
        "r_bar": _as_array(fin["r_bar"], n),
        "freq_h": _as_array(fin["freq_h"], n),
        "freq_alpha": _as_array(fin["freq_alpha"], n),
        "a_h": _as_array(elastic_axis_fraction, n),
        "g_h": _as_array(g_h, n),
        "g_alpha": _as_array(g_alpha, n),
        "b": _as_array(b, n),
        "mach": mach,
        "rho": rho,
        "a": a,
        "Velocity": velocity_fps,
        "mu": mu,
        "machGate": mach_gate,
        "invkstepsize": invk_step,
        "invkMax": invk_max,
        "subsonicCorrection": subsonic_correction,
    }

    result = flutter_shy(params)
    v_f_fps = np.asarray(result["V_f"], dtype=float)
    m_f = np.asarray(result["M_f"], dtype=float)

    # FlutterShy returns zero when no flutter root was found.  Treat those as
    # invalid rather than as a zero flutter speed.
    valid = np.isfinite(v_f_fps) & (v_f_fps > 1.0)
    v_f_fps = np.where(valid, v_f_fps, np.nan)
    m_f = np.where(valid, m_f, np.nan)

    with np.errstate(divide="ignore", invalid="ignore"):
        safety = np.where(velocity_fps > 1.0, v_f_fps / velocity_fps, np.nan)

    if np.any(np.isfinite(safety)):
        idx = int(np.nanargmin(safety))
        min_safety = float(safety[idx])
        min_v_f_fps = float(v_f_fps[idx])
        min_m_f = float(m_f[idx])
        critical_mach = float(mach[idx])
    else:
        idx = -1
        min_safety = np.nan
        min_v_f_fps = np.nan
        min_m_f = np.nan
        critical_mach = np.nan

    return {
        "fin": fin,
        "mach": mach,
        "velocity_mps": velocity_mps,
        "altitude_m": altitude_m,
        "flutter_velocity_mps": v_f_fps / MPS_TO_FPS,
        "flutter_mach": m_f,
        "safety_factor": safety,
        "min_safety_factor": min_safety,
        "min_flutter_velocity_mps": min_v_f_fps / MPS_TO_FPS,
        "min_flutter_mach": min_m_f,
        "critical_mach": critical_mach,
        "critical_index": idx,
    }


def load_rasaero_flight_csv(
    path: str | Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load time, Mach, velocity, and altitude from a flight CSV.

    Accepts both RASAero and OpenRocket flight exports, including OpenRocket's
    native format, which prefixes the header and every comment/event line with
    ``#`` and interleaves ``# Event ...`` lines between data rows.  The loader
    is column-name tolerant: it looks for a time column, a Mach column, a
    velocity/speed column (preferring "total" over "vertical"), and an
    altitude column, and converts ft-based units to SI when the header
    indicates feet.  When no time column is present, a synthetic index is
    returned so the caller can still plot against a monotonic axis.
    """
    with open(path, newline="", encoding="utf-8", errors="ignore") as f:
        raw = f.read().splitlines()

    # Locate the header row.  OpenRocket writes it as
    # ``# Time (s),Altitude (m),Total velocity (m/s),Mach number``.
    header = None
    data_start = 0
    for i, line in enumerate(raw):
        s = line.strip()
        if not s:
            continue
        candidate = s.lstrip("#").strip()
        low = candidate.lower()
        if "time" in low and ("mach" in low or "altitude" in low):
            header = [
                c.strip(" \ufeff\u200b") for c in candidate.split(",")
            ]
            data_start = i + 1
            break
    if header is None:
        raise ValueError(f"Could not find a header row in {path}")

    # Collect data rows, skipping blank, comment, and event lines.
    data = []
    for line in raw[data_start:]:
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        fields = [c.strip() for c in s.split(",")]
        if len(fields) < len(header):
            continue
        data.append(fields)
    if not data:
        raise ValueError(f"No data rows in {path}")

    rows = [dict(zip(header, fields)) for fields in data]

    def find(*names):
        for key in rows[0]:
            low = key.lower().replace("_", " ").strip()
            if any(n in low for n in names):
                return key
        return None

    def find_velocity():
        # OpenRocket exports "Vertical velocity", "Lateral velocity", and
        # "Total velocity".  Flutter needs the total speed, so prefer the
        # "total" column before falling back to a generic velocity/speed.
        for key in rows[0]:
            low = key.lower().replace("_", " ").strip()
            if "total" in low and ("velocity" in low or "speed" in low):
                return key
        return find("velocity", "speed", "v ")

    time_key = find("time", "t (")
    mach_key = find("mach")
    vel_key = find_velocity()
    alt_key = find("altitude", "alt ")
    if mach_key is None or vel_key is None or alt_key is None:
        raise ValueError(
            f"Could not find Mach/velocity/altitude columns in {path}: {header}"
        )

    def to_float(row, key):
        return float(str(row[key]).strip())

    def is_feet(key):
        low = key.lower()
        return "(ft" in low or " ft" in low

    n = len(rows)
    if time_key is None:
        time = np.arange(n, dtype=float)
    else:
        time = np.array([to_float(r, time_key) for r in rows])
    mach = np.array([to_float(r, mach_key) for r in rows])
    velocity = np.array([to_float(r, vel_key) for r in rows])
    altitude = np.array([to_float(r, alt_key) for r in rows])
    if is_feet(vel_key):
        velocity = velocity / MPS_TO_FPS
    if is_feet(alt_key):
        altitude = altitude / M_TO_FT
    return time, mach, velocity, altitude


def summarize(result: dict) -> str:
    if not np.isfinite(result["min_safety_factor"]):
        return "No valid flutter solution found."
    return (
        f"min flutter F.S. = {result['min_safety_factor']:.2f} "
        f"at Mach {result['critical_mach']:.2f}; "
        f"flutter velocity = {result['min_flutter_velocity_mps']:.1f} m/s "
        f"(Mach {result['min_flutter_mach']:.2f})"
    )
