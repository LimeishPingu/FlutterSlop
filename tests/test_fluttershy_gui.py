#!/usr/bin/env python3
"""Headless checks for the FlutterShy GUI simplified view and material inputs."""

from __future__ import annotations

import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CORE = os.path.join(ROOT, "core")
if CORE not in sys.path:
    sys.path.insert(0, CORE)

from PyQt6.QtTest import QTest  # noqa: E402
from PyQt6.QtWidgets import QApplication  # noqa: E402

from flutter_adapter import DEFAULT_MATERIALS  # noqa: E402
from fluttershy_python.flutter_shy_gui import FlutterShyGUI  # noqa: E402


def main():
    app = QApplication.instance() or QApplication([])
    win = FlutterShyGUI()
    win.show()
    app.processEvents()

    assert win.simplified_toggle.isChecked()
    assert win.simple_controls.isVisible()
    assert not win.ork_group.isVisible()
    assert win.cr.isVisible()
    assert win.material.isVisible()
    assert not win.airfoil.isVisible()
    assert win.verdict_group.isVisible()
    assert not win.canvas.isVisible()
    assert win.unit_toggle.currentIndex() == 1
    assert abs(win.simple_elevation.value() - 2920.0) < 1e-9
    assert "rayleigh-ritz" in [
        win.freq_model.itemText(i) for i in range(win.freq_model.count())
    ]

    time, mach, velocity, agl = win._simplified_flight()
    assert len(time) == len(mach) == len(velocity) == len(agl)
    assert abs(agl[0]) < 1e-9
    assert abs(agl[-1] - win._alt_from_display(
        win.simple_burnout_alt.value()
    )) < 1e-9
    assert abs(velocity[0]) < 1e-9
    assert abs(velocity[-1] - win._vel_from_display(
        win.simple_max_velocity.value()
    )) < 1e-9

    # Unit toggle converts flight, fin-dimension, and material values without
    # changing the physical values.
    imperial_top = win.simple_max_velocity.value()
    imperial_cr = win.cr.value()
    imperial_e = win.youngs_modulus.value()
    assert win._fin_length_unit == "in"
    assert win._modulus_unit == "Mpsi"
    assert abs(win.cr.value() - 0.15 / 0.0254) < 1e-3
    assert "Mpsi" in win.material_props.text()
    assert "lb/in³" in win.material_props.text()

    win.unit_toggle.setCurrentIndex(0)
    app.processEvents()
    assert win.simple_max_velocity.suffix().strip() == "m/s"
    assert abs(
        win.simple_max_velocity.value()
        - imperial_top * 0.3048
    ) < 0.2
    assert abs(win.simple_elevation.value() - 890.016) < 0.01
    assert win._fin_length_unit == "m"
    assert abs(win.cr.value() - 0.15) < 1e-3
    assert win.geometry_labels[0][0].text().endswith("(m)")
    assert win._modulus_unit == "GPa"
    assert abs(
        win.youngs_modulus.value() - imperial_e * 6.894757
    ) < 0.01
    assert "GPa" in win.material_props.text()
    assert "kg/m³" in win.material_props.text()
    assert abs(win._fin_props()["cr"] - 0.15) < 1e-6

    win.unit_toggle.setCurrentIndex(1)
    app.processEvents()
    assert abs(win.cr.value() - imperial_cr) < 1e-3
    assert abs(win.youngs_modulus.value() - imperial_e) < 1e-3
    assert abs(win.simple_elevation.value() - 2920.0) < 1e-6

    # Dark mode updates the application palette and theme stylesheet.
    initial_dark = win.dark_mode
    win.dark_mode_toggle.setChecked(not initial_dark)
    app.processEvents()
    assert win.dark_mode is (not initial_dark)
    assert "QMainWindow" in QApplication.instance().styleSheet()
    win.dark_mode_toggle.setChecked(initial_dark)
    app.processEvents()

    # Editing a value and reverting it must restore the same result. The
    # debounced auto-calculation is what keeps the displayed result current.
    original_fs = win.last_result["min_safety_factor"]
    original_v = win.simple_max_velocity.value()
    win.simple_max_velocity.setValue(original_v + 100.0)
    QTest.qWait(250)
    app.processEvents()
    changed_fs = win.last_result["min_safety_factor"]
    assert changed_fs != original_fs
    win.simple_max_velocity.setValue(original_v)
    QTest.qWait(250)
    app.processEvents()
    assert abs(win.last_result["min_safety_factor"] - original_fs) < 1e-12

    g10 = DEFAULT_MATERIALS["g10_fr4"]
    assert abs(
        win.youngs_modulus.value()
        - win._modulus_to_display(g10.youngs_modulus_pa)
    ) < 1e-3
    assert abs(win.poisson_ratio.value() - g10.poisson_ratio) < 1e-9
    assert abs(
        g10.shear_modulus
        - 0.7 * g10.youngs_modulus_pa / (2.0 * (1.0 + g10.poisson_ratio))
    ) < 1e-6

    for key, material in DEFAULT_MATERIALS.items():
        win.material.setCurrentIndex(win.material.findData(key))
        app.processEvents()
        assert abs(
            win.youngs_modulus.value()
            - win._modulus_to_display(material.youngs_modulus_pa)
        ) < 1e-3
        assert abs(win.poisson_ratio.value() - material.poisson_ratio) < 1e-9
        assert win._modulus_unit in win.material_props.text()
        assert win._density_unit in win.material_props.text()
        assert win._modulus_unit in win.material.currentText()

    win.youngs_modulus.setValue(50.0)
    win.poisson_ratio.setValue(0.28)
    win.calculate()
    app.processEvents()
    assert "custom" in win.material_props.text().lower()
    assert win.will_flutter_answer.text() in ("YES", "NO", "UNKNOWN")
    assert "Min. FOS during flight" in win.min_fos_label.text()

    win.simplified_toggle.setChecked(False)
    app.processEvents()
    assert not win.verdict_group.isVisible()
    assert win.canvas.isVisible()
    assert win.results_group.isVisible()
    assert not win.simple_controls.isVisible()
    assert win.ork_group.isVisible()

    win.close()
    print("FlutterShy GUI simplified/material: OK")


if __name__ == "__main__":
    main()
