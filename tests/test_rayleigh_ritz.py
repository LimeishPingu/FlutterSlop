#!/usr/bin/env python3
"""Checks for the swept-fin Rayleigh-Ritz frequency solver."""

from __future__ import annotations

import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CORE = os.path.join(ROOT, "core")
if CORE not in sys.path:
    sys.path.insert(0, CORE)

from fin_frequencies import (  # noqa: E402
    RR_SWEEP_THRESHOLD_DEG,
    compute_fin_frequencies,
    rayleigh_ritz_frequencies,
    sweep_angle_deg,
)


def main():
    base = {
        "cr": 0.15,
        "ct": 0.05,
        "span": 0.08,
        "sweep": 0.0,
        "thickness": 0.003,
    }
    e_mod = 20.0e9
    g_mod = 7.69e9
    rho = 1850.0

    bend, torsion = rayleigh_ritz_frequencies(
        base, e_mod, g_mod, rho
    )
    assert math.isfinite(bend) and bend > 0.0
    assert math.isfinite(torsion) and torsion > 0.0

    swept = dict(base, sweep=0.15)
    assert sweep_angle_deg(swept) > RR_SWEEP_THRESHOLD_DEG
    bend_swept, torsion_swept = rayleigh_ritz_frequencies(
        swept, e_mod, g_mod, rho
    )
    assert math.isfinite(bend_swept) and bend_swept > 0.0
    assert math.isfinite(torsion_swept) and torsion_swept > 0.0
    assert bend_swept < bend
    assert torsion_swept < torsion

    through_api = compute_fin_frequencies(
        swept, e_mod, g_mod, rho, model="rayleigh-ritz"
    )
    assert abs(through_api[0] - bend_swept) < 1e-9
    assert abs(through_api[1] - torsion_swept) < 1e-9

    below_threshold = dict(base, sweep=0.04)
    assert sweep_angle_deg(below_threshold) < RR_SWEEP_THRESHOLD_DEG
    transfer = compute_fin_frequencies(
        below_threshold, e_mod, g_mod, rho, model="transfer"
    )
    fallback = compute_fin_frequencies(
        below_threshold, e_mod, g_mod, rho, model="rayleigh-ritz"
    )
    assert abs(transfer[0] - fallback[0]) < 1e-12
    assert abs(transfer[1] - fallback[1]) < 1e-12

    print(
        "Rayleigh-Ritz: OK "
        f"(unswept {bend:.1f}/{torsion:.1f} rad/s, "
        f"swept {bend_swept:.1f}/{torsion_swept:.1f} rad/s)"
    )


if __name__ == "__main__":
    main()
