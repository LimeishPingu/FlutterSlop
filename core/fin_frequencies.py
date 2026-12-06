#!/usr/bin/env python3
"""
Fin bending and torsion frequency estimates.

Models provided:

  simple        - uniform cantilever formulas using the average chord
  transfer      - variable-property transfer matrix for bending and a
                  Rayleigh quotient for torsion, with an optional root spring
  rayleigh-ritz - two-dimensional swept-plate Rayleigh-Ritz bending model
                  plus a one-dimensional Rayleigh-Ritz torsion model.  The
                  fin root is rigidly clamped.

The transfer and Rayleigh-Ritz models use a rectangular section
approximation:
    I(y) = c(y) t^3 / 12
    J(y) = c(y) t^3 / 3
    m(y) = rho c(y) t
    I_alpha(y) = rho c(y) t (c(y)^2 + t^2) / 12

All inputs are SI: metres, Pa, kg/m^3, N*m/rad, rad/s.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.linalg import eigh
from scipy.optimize import brentq


@dataclass
class JointProperties:
    """Simplified Roark-style root joint properties.

    For a bolted joint, the rotational stiffness is approximated by summing
    the axial stiffness of the bolts times the square of their moment arm:

        k_theta = sum(k_bolt * r_i^2)

    For a bonded joint, the shear stiffness of the bond layer is used:

        k_theta ~ G_bond * A_bond * r^2 / t_bond
    """

    bolt_count: int = 0
    bolt_diameter_m: float = 0.0
    grip_length_m: float = 0.0
    bolt_modulus_pa: float = 200.0e9
    bolt_circle_radius_m: float = 0.0

    bonded_area_m2: float = 0.0
    bond_shear_modulus_pa: float = 1.0e9
    bond_thickness_m: float = 0.001


def estimate_root_spring_stiffness(fin_props: dict, joint: Optional[JointProperties]) -> float:
    """Estimate the fin-root rotational spring stiffness in N*m/rad.

    Returns a rigid value when no joint data is supplied.
    """
    if joint is None:
        return 1.0e12

    r = joint.bolt_circle_radius_m
    if r <= 0.0:
        r = 0.25 * float(fin_props["cr"])

    if joint.bolt_count > 0 and joint.bolt_diameter_m > 0.0 and joint.grip_length_m > 0.0:
        area = np.pi * (0.5 * joint.bolt_diameter_m) ** 2
        k_bolt = joint.bolt_modulus_pa * area / joint.grip_length_m
        return float(joint.bolt_count * k_bolt * r * r)

    if joint.bonded_area_m2 > 0.0 and joint.bond_thickness_m > 0.0:
        return float(
            joint.bond_shear_modulus_pa
            * joint.bonded_area_m2
            * r
            * r
            / joint.bond_thickness_m
        )

    return 1.0e12


def _chord_at(fin_props: dict, y: float) -> float:
    cr = float(fin_props["cr"])
    ct = float(fin_props["ct"])
    span = float(fin_props["span"])
    return cr + (ct - cr) * y / span


def _section(fin_props: dict, y: float, e_mod: float, g_mod: float, rho: float):
    c = _chord_at(fin_props, y)
    t = float(fin_props["thickness"])
    i = c * t**3 / 12.0
    j = c * t**3 / 3.0
    m = rho * c * t
    ip = c * t * (c * c + t * t) / 12.0
    i_alpha = rho * ip
    return e_mod * i, g_mod * j, m, i_alpha


def simple_frequencies(
    fin_props: dict,
    e_mod: float,
    g_mod: float,
    rho: float,
) -> tuple[float, float]:
    """Uniform cantilever formulas using the average chord."""
    cr = float(fin_props["cr"])
    ct = float(fin_props["ct"])
    span = float(fin_props["span"])
    t = float(fin_props["thickness"])
    c = 0.5 * (cr + ct)

    i = c * t**3 / 12.0
    j = c * t**3 / 3.0
    m = rho * c * t
    ip = c * t * (c * c + t * t) / 12.0
    i_alpha = rho * ip

    beta1 = 1.87510407
    freq_h = beta1**2 * np.sqrt(e_mod * i / (m * span**4))
    freq_alpha = (np.pi / (2.0 * span)) * np.sqrt(g_mod * j / i_alpha)
    return float(freq_h), float(freq_alpha)


def _field_bending(d: float, ei: float) -> np.ndarray:
    return np.array(
        [
            [1.0, d, d * d / (2.0 * ei), d**3 / (6.0 * ei)],
            [0.0, 1.0, d / ei, d * d / (2.0 * ei)],
            [0.0, 0.0, 1.0, d],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )


def _point_mass(m: float, omega: float) -> np.ndarray:
    return np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [omega * omega * m, 0.0, 0.0, 1.0],
        ]
    )


def _bending_det(
    omega: float,
    fin_props: dict,
    e_mod: float,
    g_mod: float,
    rho: float,
    n_seg: int,
    k_theta: float,
) -> float:
    span = float(fin_props["span"])
    d = span / n_seg
    transfer = np.eye(4)
    for i in range(n_seg):
        y = (i + 0.5) * d
        ei, _gj, m, _ia = _section(fin_props, y, e_mod, g_mod, rho)
        transfer = _field_bending(d, ei) @ transfer
        transfer = _point_mass(m * d, omega) @ transfer

    root = np.array(
        [
            [0.0, 0.0],
            [1.0, 0.0],
            [k_theta, 0.0],
            [0.0, 1.0],
        ]
    )
    tip = transfer @ root
    return float(np.linalg.det(tip[2:4, :]))


def _first_root(func, lo: float, hi: float, n_scan: int = 1200) -> float:
    xs = np.linspace(lo, hi, n_scan)
    vals = np.array([func(x) for x in xs])
    for i in range(1, len(xs)):
        if np.isfinite(vals[i - 1]) and np.isfinite(vals[i]) and vals[i - 1] * vals[i] < 0:
            return float(brentq(func, xs[i - 1], xs[i]))
    return float("nan")


def bending_frequency_transfer(
    fin_props: dict,
    e_mod: float,
    g_mod: float,
    rho: float,
    root_spring: float,
    n_seg: int = 60,
) -> float:
    fh_simple, _ = simple_frequencies(fin_props, e_mod, g_mod, rho)
    return _first_root(
        lambda w: _bending_det(w, fin_props, e_mod, g_mod, rho, n_seg, root_spring),
        0.1 * fh_simple,
        5.0 * fh_simple,
    )


def torsion_frequency_rayleigh(
    fin_props: dict,
    e_mod: float,
    g_mod: float,
    rho: float,
    n_seg: int = 200,
) -> float:
    span = float(fin_props["span"])
    d = span / n_seg
    num = 0.0
    den = 0.0
    for i in range(n_seg):
        y = (i + 0.5) * d
        _ei, gj, _m, i_alpha = _section(fin_props, y, e_mod, g_mod, rho)
        phi = np.sin(np.pi * y / (2.0 * span))
        dphi = (np.pi / (2.0 * span)) * np.cos(np.pi * y / (2.0 * span))
        num += gj * dphi * dphi * d
        den += i_alpha * phi * phi * d
    return float(np.sqrt(num / den))


def _rayleigh_ritz_bending(
    fin_props: dict,
    e_mod: float,
    rho: float,
    nu: float,
    n_span: int = 5,
    n_chord: int = 4,
    n_gauss: int = 8,
) -> float:
    """First bending frequency of a swept cantilever plate.

    A rectangular computational domain is mapped to the swept trapezoidal
    planform:
        x(q, r) = sweep*r + q*chord(r),  y = span*r
    where q is chord fraction and r is span fraction.  The root (r=0) is
    clamped, so every basis function has value and spanwise slope zero there.
    The classical thin-plate bending energy is integrated with Gauss
    quadrature and the resulting generalized eigenproblem is solved.
    """
    span = float(fin_props["span"])
    root_chord = float(fin_props["cr"])
    tip_chord = float(fin_props["ct"])
    thickness = float(fin_props["thickness"])
    sweep = float(fin_props.get("sweep", 0.0) or 0.0)
    if span <= 0.0 or thickness <= 0.0:
        return float("nan")

    plate_d = e_mod * thickness**3 / (12.0 * (1.0 - nu * nu))
    chord_slope = tip_chord - root_chord
    basis = [
        (p, m)
        for p in range(2, n_span + 2)
        for m in range(n_chord)
    ]
    n_basis = len(basis)
    stiffness = np.zeros((n_basis, n_basis))
    mass = np.zeros((n_basis, n_basis))

    gx, gw = np.polynomial.legendre.leggauss(n_gauss)
    qs = 0.5 * (gx + 1.0)
    ws = 0.5 * gw

    def derivatives(p, m, r, q):
        rp = r**p
        qm = q**m
        w = rp * qm
        w_q = 0.0 if m == 0 else rp * m * q ** (m - 1)
        w_r = p * r ** (p - 1) * qm
        w_qq = 0.0 if m < 2 else rp * m * (m - 1) * q ** (m - 2)
        w_qr = (
            0.0
            if p == 0 or m == 0
            else p * r ** (p - 1) * m * q ** (m - 1)
        )
        w_rr = (
            0.0
            if p < 2
            else p * (p - 1) * r ** (p - 2) * qm
        )
        return w, w_q, w_r, w_qq, w_qr, w_rr

    for i, (p1, m1) in enumerate(basis):
        for j in range(i, n_basis):
            p2, m2 = basis[j]
            k_sum = 0.0
            m_sum = 0.0
            for r, wr in zip(qs, ws):
                chord = root_chord + chord_slope * r
                if chord <= 0.0:
                    continue
                jacobian = span * chord
                x_r = sweep + r * chord_slope
                for q, wq in zip(qs, ws):
                    w1, q1, r1, qq1, qr1, rr1 = derivatives(
                        p1, m1, r, q
                    )
                    w2, q2, r2, qq2, qr2, rr2 = derivatives(
                        p2, m2, r, q
                    )
                    wx1 = q1 / chord
                    wx2 = q2 / chord
                    wxx1 = qq1 / chord**2
                    wxx2 = qq2 / chord**2
                    wxy1 = (
                        qr1 - chord_slope * wx1 - chord * wxx1 * x_r
                    ) / (chord * span)
                    wxy2 = (
                        qr2 - chord_slope * wx2 - chord * wxx2 * x_r
                    ) / (chord * span)
                    wyy1 = (
                        rr1
                        - wxx1 * x_r**2
                        - 2.0 * wxy1 * span * x_r
                    ) / span**2
                    wyy2 = (
                        rr2
                        - wxx2 * x_r**2
                        - 2.0 * wxy2 * span * x_r
                    ) / span**2
                    bending = (
                        wxx1 * wxx2
                        + wyy1 * wyy2
                        + nu * (wxx1 * wyy2 + wxx2 * wyy1)
                        + 2.0 * (1.0 - nu) * wxy1 * wxy2
                    )
                    k_sum += wq * wr * jacobian * bending
                    m_sum += wq * wr * jacobian * w1 * w2
            stiffness[i, j] = stiffness[j, i] = plate_d * k_sum
            mass[i, j] = mass[j, i] = rho * thickness * m_sum

    try:
        eigenvalues = eigh(
            stiffness, mass, eigvals_only=True, subset_by_index=[0, 0]
        )
    except Exception:
        return float("nan")
    if len(eigenvalues) == 0 or not np.isfinite(eigenvalues[0]):
        return float("nan")
    return float(np.sqrt(max(float(eigenvalues[0]), 0.0)))


def _rayleigh_ritz_torsion(
    fin_props: dict,
    g_mod: float,
    rho: float,
    n_modes: int = 6,
    n_gauss: int = 12,
) -> float:
    """First torsion frequency of a clamped-root swept fin.

    The spanwise coordinate follows the swept elastic axis.  Twist is
    represented by clamped-free sine modes in the normalized axis coordinate;
    the generalized eigenproblem uses the Saint-Venant torsional stiffness GJ
    and the section polar inertia.
    """
    span = float(fin_props["span"])
    root_chord = float(fin_props["cr"])
    tip_chord = float(fin_props["ct"])
    thickness = float(fin_props["thickness"])
    sweep = float(fin_props.get("sweep", 0.0) or 0.0)
    length = float(np.hypot(span, sweep))
    if length <= 0.0 or thickness <= 0.0 or g_mod <= 0.0:
        return float("nan")

    chord_slope = tip_chord - root_chord
    stiffness = np.zeros((n_modes, n_modes))
    inertia = np.zeros((n_modes, n_modes))

    gx, gw = np.polynomial.legendre.leggauss(n_gauss)
    rs = 0.5 * (gx + 1.0)
    ws = 0.5 * gw
    for i in range(n_modes):
        p = 2 * i + 1
        for j in range(i, n_modes):
            q = 2 * j + 1
            k_sum = 0.0
            m_sum = 0.0
            for r, w in zip(rs, ws):
                chord = root_chord + chord_slope * r
                if chord <= 0.0:
                    continue
                gj = g_mod * chord * thickness**3 / 3.0
                polar = (
                    rho
                    * chord
                    * thickness
                    * (chord * chord + thickness * thickness)
                    / 12.0
                )
                dz = length * w
                # Clamped-free sine modes; derivative is with respect to
                # physical arc length z.
                angle_i = p * np.pi * r / 2.0
                angle_j = q * np.pi * r / 2.0
                phi_i = np.sin(angle_i)
                phi_j = np.sin(angle_j)
                dphi_i = p * np.pi / (2.0 * length) * np.cos(angle_i)
                dphi_j = q * np.pi / (2.0 * length) * np.cos(angle_j)
                k_sum += dz * gj * dphi_i * dphi_j
                m_sum += dz * polar * phi_i * phi_j
            stiffness[i, j] = stiffness[j, i] = k_sum
            inertia[i, j] = inertia[j, i] = m_sum

    try:
        eigenvalues = eigh(
            stiffness, inertia, eigvals_only=True, subset_by_index=[0, 0]
        )
    except Exception:
        return float("nan")
    if len(eigenvalues) == 0 or not np.isfinite(eigenvalues[0]):
        return float("nan")
    return float(np.sqrt(max(float(eigenvalues[0]), 0.0)))


def rayleigh_ritz_frequencies(
    fin_props: dict,
    e_mod: float,
    g_mod: float,
    rho: float,
    n_span: int = 5,
    n_chord: int = 4,
    n_gauss: int = 8,
    poisson: Optional[float] = None,
) -> tuple[float, float]:
    """Return clamped-root swept-fin (bending, torsion) frequencies in rad/s.

    Bending uses a two-dimensional Rayleigh-Ritz plate model over the swept
    planform; torsion uses a one-dimensional Rayleigh-Ritz model along the
    swept elastic axis.  Both roots are rigidly clamped.  The model assumes a
    solid, isotropic, constant-thickness fin and is intended as an engineering
    estimate for highly swept planforms where the unswept beam models are
    weakest.
    """
    if e_mod <= 0.0 or rho <= 0.0:
        return float("nan"), float("nan")
    if g_mod <= 0.0:
        g_mod = e_mod / (2.0 * 1.3)
    if poisson is None:
        nu = e_mod / (2.0 * g_mod) - 1.0
    else:
        nu = float(poisson)
    nu = float(np.clip(nu, 0.0, 0.49))
    f_bend = _rayleigh_ritz_bending(
        fin_props, e_mod, rho, nu, n_span=n_span, n_chord=n_chord,
        n_gauss=n_gauss,
    )
    f_torsion = _rayleigh_ritz_torsion(
        fin_props, g_mod, rho, n_gauss=max(n_gauss * 2, 12)
    )
    return f_bend, f_torsion


RR_SWEEP_THRESHOLD_DEG = 60.0


def sweep_angle_deg(fin_props: dict) -> float:
    """Return the leading-edge sweep angle in degrees.

    The input is the leading-edge sweep *length* and the semi-span, so the
    angle is atan(sweep / span).  Forward sweep is treated as a magnitude.
    """
    span = abs(float(fin_props.get("span", 0.0) or 0.0))
    sweep = abs(float(fin_props.get("sweep", 0.0) or 0.0))
    if span <= 0.0:
        return 0.0
    return float(np.degrees(np.arctan2(sweep, span)))


def compute_fin_frequencies(
    fin_props: dict,
    e_mod: float,
    g_mod: float,
    rho: float,
    model: str = "simple",
    root_spring: Optional[float] = None,
    joint: Optional[JointProperties] = None,
    poisson: Optional[float] = None,
) -> tuple[float, float]:
    """Return (bending, torsion) frequencies in rad/s.

    The Rayleigh-Ritz model is selected only for leading-edge sweep angles
    above 60 degrees.  Below that threshold an explicit Rayleigh-Ritz request
    falls back to the transfer model; the user can still call
    ``rayleigh_ritz_frequencies`` directly for diagnostics.
    """
    if model == "simple":
        return simple_frequencies(fin_props, e_mod, g_mod, rho)

    if model in ("rayleigh-ritz", "rayleigh_ritz", "rayleighritz"):
        if sweep_angle_deg(fin_props) > RR_SWEEP_THRESHOLD_DEG:
            return rayleigh_ritz_frequencies(
                fin_props, e_mod, g_mod, rho, poisson=poisson
            )
        model = "transfer"

    if model != "transfer":
        raise ValueError(f"Unknown frequency model: {model}")

    if root_spring is None:
        root_spring = estimate_root_spring_stiffness(fin_props, joint)

    fh = bending_frequency_transfer(fin_props, e_mod, g_mod, rho, root_spring)
    fa = torsion_frequency_rayleigh(fin_props, e_mod, g_mod, rho)
    return fh, fa
