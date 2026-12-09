"""FlutterShy fin flutter GUI (barebones PyQt6).

Minimal PyQt6 front-end for the FlutterShy Python port.  Runs the supersonic
(Kearns) and subsonic (Theodorsen / TR496 / TR685) fin-flutter analysis over
either a synthetic Mach/altitude sweep or an imported RASAero/OpenRocket
flight CSV.

Run with::

    python core/fluttershy_python/flutter_shy_gui.py
"""

import os
import sys
from dataclasses import replace

# This file lives in ``core/fluttershy_python``; add ``core`` so the shared
# adapter (``flutter_adapter``) and the port itself are importable.
_CORE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _CORE not in sys.path:
    sys.path.insert(0, _CORE)


def _ensure_dependencies():
    """Auto-install missing third-party packages on first launch.

    The GUI needs PyQt6, numpy, scipy, and matplotlib.  If any are absent,
    attempt ``pip install`` before the imports below fail.  This is a
    convenience for source checkouts; packaged executables already bundle
    everything and skip this step.
    """
    import importlib.util
    import subprocess

    _REQUIRED = [
        ("PyQt6", "PyQt6"),
        ("numpy", "numpy"),
        ("scipy", "scipy"),
        ("matplotlib", "matplotlib"),
    ]
    missing = [
        pkg for mod, pkg in _REQUIRED
        if importlib.util.find_spec(mod) is None
    ]
    if not missing:
        return
    try:
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", *missing]
        )
    except Exception:
        # Let the import error surface normally if pip cannot run.
        pass


_ensure_dependencies()

import numpy as np
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QColor, QPalette
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QGridLayout, QGroupBox, QLabel, QDoubleSpinBox, QSpinBox, QComboBox,
    QPushButton, QMessageBox, QScrollArea, QSplitter, QFileDialog,
    QInputDialog, QCheckBox, QSizePolicy,
)
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure

from flutter_adapter import (
    DEFAULT_MATERIALS,
    compute_fin_flutter,
    load_rasaero_flight_csv,
    material_key_from_name,
    summarize,
)
from fluttershy_python import atmos
from fluttershy_python.ork_import import (
    list_openrocket_simulations,
    load_fin_geometries,
    load_openrocket_burnout,
)


class FlutterShyGUI(QMainWindow):
    BULLETIN_INITIAL = (
        "Hey there! First, run a sim, and export these values: "
        "Time (s), Altitude (m), Total velocity (m/s), Mach number. "
        "Then, just run! This box will change when you run with the sim files"
    )
    BULLETIN_BAD_FORMAT = (
        '.... I did say "Time (s), Altitude (m), Total velocity (m/s), '
        'Mach number."'
    )

    def __init__(self):
        super().__init__()
        self.setWindowTitle("FlutterShy — Fin Flutter Analysis")
        self.resize(1100, 740)
        self.imported_flight = None
        self._csv_bad = False
        self.imperial = True
        self.last_result = None
        self.last_time = None
        self._ork_burnout_m = None
        self._ork_burnout_time_s = None
        self._ork_filename = None
        self._ork_fin_name = None
        self._ork_fin_shape = None
        self._ork_simulation_name = None
        self._system_dark = (
            self.palette().color(QPalette.ColorRole.Window).lightness()
            < 128
        )
        self.dark_mode = self._system_dark
        self._auto_calc_timer = QTimer(self)
        self._auto_calc_timer.setSingleShot(True)
        self._auto_calc_timer.setInterval(150)
        self._auto_calc_timer.timeout.connect(self.calculate)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(self._build_input_panel())
        splitter.addWidget(self._build_output_panel())
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([380, 720])
        self.setCentralWidget(splitter)

        self._build_figure()
        self._apply_theme()
        self.calculate()

    # ------------------------------------------------------------------ input
    def _spin(self, lo, hi, val, dec=4, step=0.01):
        s = QDoubleSpinBox()
        s.setRange(lo, hi)
        s.setDecimals(dec)
        s.setSingleStep(step)
        s.setValue(val)
        return s

    def _int_spin(self, lo, hi, val):
        s = QSpinBox()
        s.setRange(lo, hi)
        s.setValue(val)
        return s

    def _fin_length_to_display(self, value_m):
        return (
            float(value_m) / 0.0254
            if self.imperial
            else float(value_m)
        )

    def _fin_length_from_display(self, value):
        return (
            float(value) * 0.0254
            if self.imperial
            else float(value)
        )

    @property
    def _fin_length_unit(self):
        return "in" if self.imperial else "m"

    def _fin_length_spin(self, lo_m, hi_m, val_m, dec=4, step_m=0.01):
        if self.imperial:
            return self._spin(
                lo_m / 0.0254,
                hi_m / 0.0254,
                val_m / 0.0254,
                dec,
                step_m / 0.0254,
            )
        return self._spin(lo_m, hi_m, val_m, dec, step_m)

    def _modulus_to_display(self, value_pa):
        if self.imperial:
            return float(value_pa) / 6.894757e9
        return float(value_pa) / 1e9

    def _modulus_from_display(self, value):
        if self.imperial:
            return float(value) * 6.894757e9
        return float(value) * 1e9

    @property
    def _modulus_unit(self):
        return "Mpsi" if self.imperial else "GPa"

    def _modulus_spin(self, lo_pa, hi_pa, val_pa, step_pa, dec=4):
        return self._spin(
            self._modulus_to_display(lo_pa),
            self._modulus_to_display(hi_pa),
            self._modulus_to_display(val_pa),
            dec,
            self._modulus_to_display(step_pa),
        )

    def _density_to_display(self, value_kg_m3):
        if self.imperial:
            return float(value_kg_m3) * 3.6127292e-5
        return float(value_kg_m3)

    @property
    def _density_unit(self):
        return "lb/in³" if self.imperial else "kg/m³"

    def _build_input_panel(self):
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        panel = QWidget()
        lay = QVBoxLayout(panel)

        simple = QGroupBox("Simplified Inputs")
        self.simple_controls = simple
        sg = QGridLayout(simple)
        sg.setColumnStretch(1, 1)
        self.simple_load_ork_btn = QPushButton("Load .ork...")
        self.simple_load_ork_btn.clicked.connect(self._load_ork)
        self.simple_ork_info = QLabel("No OpenRocket file loaded")
        self.simple_ork_info.setWordWrap(True)
        self.simple_max_velocity_label = QLabel("Max velocity (ft/s)")
        self.simple_max_velocity = self._spin(
            0.0, 20000.0, 1800.0, 2, 10.0
        )
        self.simple_max_velocity.setSuffix(" ft/s")
        self.simple_burnout_alt_label = QLabel("Burnout altitude AGL (ft)")
        self.simple_burnout_alt = self._spin(
            0.0, 200000.0, 10000.0, 2, 100.0
        )
        self.simple_burnout_alt.setSuffix(" ft")
        self.simple_elevation_label = QLabel("Launch elevation (ft MSL)")
        self.simple_elevation = self._spin(
            -1000.0, 30000.0, 2920.0, 3, 10.0
        )
        self.simple_elevation.setSuffix(" ft")
        self.simple_calc_btn = QPushButton("Calculate Flutter")
        self.simple_calc_btn.clicked.connect(self.calculate)
        sg.addWidget(self.simple_load_ork_btn, 0, 0, 1, 2)
        sg.addWidget(self.simple_ork_info, 1, 0, 1, 2)
        sg.addWidget(self.simple_max_velocity_label, 2, 0)
        sg.addWidget(self.simple_max_velocity, 2, 1)
        sg.addWidget(self.simple_burnout_alt_label, 3, 0)
        sg.addWidget(self.simple_burnout_alt, 3, 1)
        sg.addWidget(self.simple_elevation_label, 4, 0)
        sg.addWidget(self.simple_elevation, 4, 1)
        sg.addWidget(self.simple_calc_btn, 5, 0, 1, 2)
        self.simple_controls.setStyleSheet(
            "QGroupBox { font-size: 14px; } QLabel { font-size: 14px; }"
        )
        lay.addWidget(simple)

        # ---- OpenRocket import ----
        ork = QGroupBox("Airframe")
        self.ork_group = ork
        og = QGridLayout(ork)
        self.load_ork_btn = QPushButton("Load .ork...")
        self.load_ork_btn.clicked.connect(self._load_ork)
        self.ork_info = QLabel("No OpenRocket file loaded")
        self.ork_info.setWordWrap(True)
        self.ork_burnout_info = QLabel(
            "OpenRocket burnout altitude: not available"
        )
        self.ork_burnout_info.setWordWrap(True)
        og.addWidget(self.load_ork_btn, 0, 0)
        og.addWidget(self.ork_info, 1, 0)
        og.addWidget(self.ork_burnout_info, 2, 0)
        lay.addWidget(ork)

        geo = QGroupBox("Fin Dimensions")
        g = QGridLayout(geo)
        g.setColumnStretch(1, 1)
        self.fin_count = self._int_spin(1, 12, 4)
        self.cr = self._fin_length_spin(0.001, 5.0, 0.15, 4, 0.01)
        self.ct = self._fin_length_spin(0.0, 5.0, 0.05, 4, 0.01)
        self.span = self._fin_length_spin(0.001, 5.0, 0.08, 4, 0.01)
        self.sweep = self._fin_length_spin(0.0, 5.0, 0.06, 4, 0.01)
        self.thickness = self._fin_length_spin(
            0.0001, 0.1, 0.003, 5, 0.0005
        )
        self.geometry_labels = []
        geometry_rows = [
            ("Root chord cr", self.cr),
            ("Tip chord ct", self.ct),
            ("Span", self.span),
            ("Sweep length", self.sweep),
            ("Thickness", self.thickness),
        ]
        g.addWidget(QLabel("Fin count"), 0, 0)
        g.addWidget(self.fin_count, 0, 1)
        for i, (base, widget) in enumerate(geometry_rows, start=1):
            label = QLabel(f"{base} ({self._fin_length_unit})")
            self.geometry_labels.append((label, base))
            g.addWidget(label, i, 0)
            g.addWidget(widget, i, 1)
        lay.addWidget(geo)

        mat = QGroupBox("Material")
        mg = QGridLayout(mat)
        mg.setColumnStretch(1, 1)
        self.material = QComboBox()
        self.material.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.material.setMinimumContentsLength(10)
        self.material.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed
        )
        self._refresh_material_combo()
        self.material.setCurrentIndex(
            list(DEFAULT_MATERIALS).index("g10_fr4")
        )
        self.youngs_modulus = self._modulus_spin(
            0.01e9, 1000.0e9, 20.0e9, 0.5e9
        )
        self.youngs_modulus.setSuffix(f" {self._modulus_unit}")
        self.youngs_modulus.setToolTip(
            "Young's modulus used for the fin bending and torsion frequencies. "
            "Selecting a material preset fills this value; edit it to use "
            "measured or print-direction properties."
        )
        self.poisson_ratio = self._spin(0.0, 0.49, 0.30, 3, 0.01)
        self.poisson_ratio.setToolTip(
            "Poisson's ratio used to derive the shear modulus G = E / [2(1+nu)]."
        )
        self.material_props = QLabel("")
        self.material_props.setWordWrap(True)
        self.reset_material_btn = QPushButton("Reset to preset")
        self.reset_material_btn.clicked.connect(self._apply_material_preset)
        mg.addWidget(QLabel("Material"), 0, 0)
        mg.addWidget(self.material, 0, 1)
        mg.addWidget(QLabel("Elastic modulus E"), 1, 0)
        mg.addWidget(self.youngs_modulus, 1, 1)
        mg.addWidget(QLabel("Poisson ratio ν"), 2, 0)
        mg.addWidget(self.poisson_ratio, 2, 1)
        mg.addWidget(self.material_props, 3, 0, 1, 2)
        mg.addWidget(self.reset_material_btn, 4, 0, 1, 2)
        self.material.currentIndexChanged.connect(self._apply_material_preset)
        self.youngs_modulus.valueChanged.connect(self._update_material_summary)
        self.poisson_ratio.valueChanged.connect(self._update_material_summary)
        self._apply_material_preset()
        lay.addWidget(mat)

        air = QGroupBox("Airfoil")
        ag = QGridLayout(air)
        self.airfoil = QComboBox()
        self.airfoil.addItems(["rectangular", "hexagonal", "diamond", "biconvex"])
        self.airfoil.setCurrentText("hexagonal")
        ag.addWidget(QLabel("Section"), 0, 0)
        ag.addWidget(self.airfoil, 0, 1)
        lay.addWidget(air)

        flight = QGroupBox("Flight Data")
        f = QGridLayout(flight)
        self.flight_source = QComboBox()
        self.flight_source.addItems(["Synthetic sweep", "Imported simulation (CSV)"])
        self.mach_max = self._spin(0.2, 10.0, 5.0, 2, 0.1)
        self.alt_max = self._spin(
            0.0, 60000.0,
            3000.0 if not self.imperial else 3000.0 / 0.3048,
            2, 100.0,
        )
        self.alt_max.setSuffix(" ft" if self.imperial else " m")
        self.n_points = self._int_spin(10, 1000, 80)
        self.load_csv_btn = QPushButton("Load flight CSV...")
        self.load_csv_btn.clicked.connect(self._load_flight_csv)
        self.csv_info = QLabel("No simulation data loaded")
        self.csv_info.setWordWrap(True)
        f.addWidget(QLabel("Source"), 0, 0)
        f.addWidget(self.flight_source, 0, 1)
        f.addWidget(QLabel("Max Mach"), 1, 0)
        f.addWidget(self.mach_max, 1, 1)
        self.alt_max_label = QLabel("Max altitude (m)")
        f.addWidget(self.alt_max_label, 2, 0)
        f.addWidget(self.alt_max, 2, 1)
        f.addWidget(QLabel("Points"), 3, 0)
        f.addWidget(self.n_points, 3, 1)
        f.addWidget(self.load_csv_btn, 4, 0, 1, 2)
        f.addWidget(self.csv_info, 5, 0, 1, 2)
        lay.addWidget(flight)
        self.flight_source.currentIndexChanged.connect(self._toggle_flight_source)
        self._toggle_flight_source()

        fp = QGroupBox("Flutter Parameters")
        pg = QGridLayout(fp)
        self.cg_fraction = self._spin(0.0, 1.0, 0.50, 3, 0.01)
        self.ea_fraction = self._spin(0.0, 1.0, 0.50, 3, 0.01)
        self.g_h = self._spin(0.0, 0.5, 0.005, 4, 0.001)
        self.g_alpha = self._spin(0.0, 0.5, 0.005, 4, 0.001)
        self.mach_gate = self._spin(1.0, 3.0, 1.01, 3, 0.01)
        self.freq_model = QComboBox()
        self.freq_model.addItems([
            "transfer", "simple", "rayleigh-ritz",
        ])
        self.freq_model.setToolTip(
            "transfer: variable-property transfer matrix; "
            "simple: uniform cantilever formulas; "
            "rayleigh-ritz: swept-plate bending + torsion with clamped root."
        )
        self.subsonic_corr = QComboBox()
        self.subsonic_corr.addItems(["none", "tr685", "mat1", "mat2", "kearns"])
        for i, (label, w) in enumerate([
            ("CG fraction (0=LE)", self.cg_fraction),
            ("Elastic axis fraction", self.ea_fraction),
            ("Plunge damping g_h", self.g_h),
            ("Pitch damping g_alpha", self.g_alpha),
            ("Mach gate", self.mach_gate),
            ("Frequency model", self.freq_model),
            ("Subsonic correction", self.subsonic_corr),
        ]):
            pg.addWidget(QLabel(label), i, 0)
            pg.addWidget(w, i, 1)
        lay.addWidget(fp)

        self.calc_btn = QPushButton("Calculate Flutter")
        self.calc_btn.clicked.connect(self.calculate)
        lay.addWidget(self.calc_btn)
        self.detail_calc_btn = self.calc_btn
        self.detailed_groups = [ork, air, flight, fp]
        lay.addStretch(1)

        for spin in panel.findChildren(QDoubleSpinBox):
            spin.editingFinished.connect(self._queue_auto_calculate)
            spin.valueChanged.connect(self._queue_auto_calculate)
        for spin in panel.findChildren(QSpinBox):
            spin.editingFinished.connect(self._queue_auto_calculate)
            spin.valueChanged.connect(self._queue_auto_calculate)

        scroll.setWidget(panel)
        return scroll

    # ----------------------------------------------------------------- output
    def _build_output_panel(self):
        panel = QWidget()
        lay = QVBoxLayout(panel)

        top_bar = QHBoxLayout()
        top_bar.addWidget(QLabel("Results overview"))
        top_bar.addStretch(1)
        top_bar.addWidget(QLabel("Units"))
        self.unit_toggle = QComboBox()
        self.unit_toggle.addItems([
            "Metric (m, m/s)",
            "Imperial (ft, ft/s)",
        ])
        self.unit_toggle.setCurrentIndex(1 if self.imperial else 0)
        self.unit_toggle.currentIndexChanged.connect(self._apply_unit_system)
        top_bar.addWidget(self.unit_toggle)
        self.dark_mode_toggle = QCheckBox("Dark mode")
        self.dark_mode_toggle.setChecked(self._system_dark)
        self.dark_mode_toggle.setToolTip(
            "Switch between the light and dark interface themes."
        )
        self.dark_mode_toggle.toggled.connect(self._apply_theme)
        top_bar.addWidget(self.dark_mode_toggle)
        self.simplified_toggle = QCheckBox("Simplified view")
        self.simplified_toggle.setChecked(True)
        self.simplified_toggle.setToolTip(
            "Show only the flutter verdict and the minimum factor of safety. "
            "Turn off to show the detailed margins, bulletin, and plots."
        )
        self.simplified_toggle.toggled.connect(self._apply_simplified_view)
        top_bar.addWidget(self.simplified_toggle)
        lay.addLayout(top_bar)

        verdict = QGroupBox("Flight verdict")
        self.verdict_group = verdict
        verdict.setSizePolicy(
            QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum
        )
        vg = QGridLayout(verdict)
        self.will_flutter_question = QLabel("Will it flutter?")
        self.will_flutter_question.setStyleSheet(
            "font-size: 22px; font-weight: 600;"
        )
        self.will_flutter_answer = QLabel("—")
        self.will_flutter_answer.setStyleSheet(
            "font-size: 40px; font-weight: 700;"
        )
        self.min_fos_label = QLabel("Min. FOS during flight: --")
        self.min_fos_label.setStyleSheet(
            "font-size: 22px; font-weight: 600;"
        )
        self.verdict_detail = QLabel("")
        self.verdict_detail.setWordWrap(True)
        vg.addWidget(self.will_flutter_question, 0, 0)
        vg.addWidget(self.will_flutter_answer, 0, 1)
        vg.addWidget(self.min_fos_label, 1, 0, 1, 2)
        vg.addWidget(self.verdict_detail, 2, 0, 1, 2)
        lay.addWidget(verdict)
        self.verdict_spacer = QWidget()
        self.verdict_spacer.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
        )
        lay.addWidget(self.verdict_spacer)

        results = QGroupBox("Results")
        self.results_group = results
        r = QGridLayout(results)
        self.result_labels = {}
        for i, (key, label) in enumerate([
            ("fs", "Min flutter factor of safety"),
            ("mach", "Critical Mach"),
            ("vf", "Flutter velocity"),
            ("mf", "Flutter Mach"),
        ]):
            r.addWidget(QLabel(label + ":"), i, 0)
            val = QLabel("--")
            r.addWidget(val, i, 1)
            self.result_labels[key] = val

        bulletin = QGroupBox("Bulletin")
        self.bulletin_group = bulletin
        b = QVBoxLayout(bulletin)
        self.bulletin_lbl = QLabel(self.BULLETIN_INITIAL)
        self.bulletin_lbl.setWordWrap(True)
        self.bulletin_lbl.setAlignment(Qt.AlignmentFlag.AlignTop)
        b.addWidget(self.bulletin_lbl)
        b.addStretch(1)

        top_row = QHBoxLayout()
        top_row.addWidget(results, 1)
        top_row.addWidget(bulletin, 1)
        lay.addLayout(top_row)

        self.canvas = FigureCanvas(Figure(figsize=(9, 6), dpi=100))
        self.detail_canvas = self.canvas
        lay.addWidget(self.canvas, 1)
        self._apply_simplified_view()
        self._apply_unit_system()
        self._apply_theme()
        return panel

    def _queue_auto_calculate(self, *_args):
        self._auto_calc_timer.start()

    def _apply_simplified_view(self, *_args):
        simplified = self.simplified_toggle.isChecked()
        self.simple_controls.setVisible(simplified)
        for group in self.detailed_groups:
            group.setVisible(not simplified)
        self.detail_calc_btn.setVisible(not simplified)
        self.verdict_group.setVisible(simplified)
        self.verdict_spacer.setVisible(simplified)
        self.results_group.setVisible(not simplified)
        self.bulletin_group.setVisible(not simplified)
        self.canvas.setVisible(not simplified)

    def _theme_palette(self, dark):
        palette = QPalette()
        if dark:
            colors = {
                "window": "#1e1e22",
                "window_text": "#e8e8ec",
                "base": "#25252a",
                "alternate": "#2d2d33",
                "tooltip_base": "#2d2d33",
                "tooltip_text": "#f0f0f3",
                "text": "#e8e8ec",
                "button": "#313138",
                "button_text": "#e8e8ec",
                "bright": "#ff6b6b",
                "highlight": "#3b82f6",
                "highlighted_text": "#ffffff",
                "placeholder": "#9a9aa3",
                "link": "#7cb8ff",
            }
        else:
            colors = {
                "window": "#f4f5f7",
                "window_text": "#202124",
                "base": "#ffffff",
                "alternate": "#eceef2",
                "tooltip_base": "#fffbe6",
                "tooltip_text": "#202124",
                "text": "#202124",
                "button": "#e7e9ee",
                "button_text": "#202124",
                "bright": "#b42318",
                "highlight": "#2563eb",
                "highlighted_text": "#ffffff",
                "placeholder": "#6b7280",
                "link": "#0b57d0",
            }
        roles = (
            (QPalette.ColorRole.Window, colors["window"]),
            (QPalette.ColorRole.WindowText, colors["window_text"]),
            (QPalette.ColorRole.Base, colors["base"]),
            (QPalette.ColorRole.AlternateBase, colors["alternate"]),
            (QPalette.ColorRole.ToolTipBase, colors["tooltip_base"]),
            (QPalette.ColorRole.ToolTipText, colors["tooltip_text"]),
            (QPalette.ColorRole.Text, colors["text"]),
            (QPalette.ColorRole.Button, colors["button"]),
            (QPalette.ColorRole.ButtonText, colors["button_text"]),
            (QPalette.ColorRole.BrightText, colors["bright"]),
            (QPalette.ColorRole.Highlight, colors["highlight"]),
            (QPalette.ColorRole.HighlightedText, colors["highlighted_text"]),
            (QPalette.ColorRole.PlaceholderText, colors["placeholder"]),
            (QPalette.ColorRole.Link, colors["link"]),
        )
        for role, color in roles:
            palette.setColor(
                QPalette.ColorGroup.Active, role, QColor(color)
            )
            palette.setColor(
                QPalette.ColorGroup.Inactive, role, QColor(color)
            )
        muted = QColor("#888890" if dark else "#8a8f98")
        for role in (
            QPalette.ColorRole.WindowText,
            QPalette.ColorRole.Text,
            QPalette.ColorRole.ButtonText,
        ):
            palette.setColor(QPalette.ColorGroup.Disabled, role, muted)
        return palette

    def _theme_stylesheet(self):
        if self.dark_mode:
            window = "#1e1e22"
            text = "#e8e8ec"
            base = "#25252a"
            border = "#3d3d46"
            button = "#313138"
            button_hover = "#3b3b44"
            disabled = "#888890"
        else:
            window = "#f4f5f7"
            text = "#202124"
            base = "#ffffff"
            border = "#b8bdc7"
            button = "#e7e9ee"
            button_hover = "#dce0e7"
            disabled = "#8a8f98"
        return f"""
        QMainWindow, QWidget {{
            background-color: {window};
            color: {text};
        }}
        QLabel, QGroupBox, QCheckBox {{
            color: {text};
        }}
        QGroupBox::title {{
            color: {text};
        }}
        QPushButton {{
            background-color: {button};
            color: {text};
            border: 1px solid {border};
            border-radius: 4px;
            padding: 4px 8px;
        }}
        QPushButton:hover {{
            background-color: {button_hover};
        }}
        QPushButton:disabled {{
            color: {disabled};
        }}
        QDoubleSpinBox, QSpinBox, QComboBox {{
            background-color: {base};
            color: {text};
            border: 1px solid {border};
            border-radius: 3px;
            padding: 2px 4px;
        }}
        QComboBox QAbstractItemView {{
            background-color: {base};
            color: {text};
            selection-background-color: #3b82f6;
            selection-color: #ffffff;
        }}
        """

    def _apply_plot_theme(self):
        if not hasattr(self, "ax_vf"):
            return
        if self.dark_mode:
            figure_bg = "#1e1e22"
            axes_bg = "#25252a"
            text = "#e8e8ec"
            grid = "#55555f"
            legend_bg = "#2d2d33"
        else:
            figure_bg = "#f4f5f7"
            axes_bg = "#ffffff"
            text = "#202124"
            grid = "#c7cbd3"
            legend_bg = "#ffffff"
        self.fig.patch.set_facecolor(figure_bg)
        for ax in (
            self.ax_vf, self.ax_fs, self.ax_vf_t, self.ax_fs_t
        ):
            ax.set_facecolor(axes_bg)
            ax.tick_params(axis="both", colors=text, labelcolor=text)
            ax.xaxis.label.set_color(text)
            ax.yaxis.label.set_color(text)
            ax.title.set_color(text)
            for spine in ax.spines.values():
                spine.set_color(grid)
            ax.grid(True, color=grid, alpha=0.35)
            legend = ax.get_legend()
            if legend is not None:
                legend.get_frame().set_facecolor(legend_bg)
                legend.get_frame().set_edgecolor(grid)
                for legend_text in legend.get_texts():
                    legend_text.set_color(text)
        self.canvas.draw_idle()

    def _apply_theme(self, *_args):
        dark = (
            self.dark_mode_toggle.isChecked()
            if hasattr(self, "dark_mode_toggle")
            else self.dark_mode
        )
        self.dark_mode = bool(dark)
        app = QApplication.instance()
        if app is not None:
            # Fusion honors the palette consistently on Linux and Windows.
            app.setStyle("Fusion")
            palette = self._theme_palette(self.dark_mode)
            app.setPalette(palette)
            self.setPalette(palette)
            app.setStyleSheet(self._theme_stylesheet())
        self._apply_plot_theme()
        if self.last_result is not None:
            fs = self.last_result.get("min_safety_factor")
            if np.isfinite(fs):
                self._update_verdict(
                    fs, self.last_result.get("critical_mach")
                )
                self._update_plot(self.last_result, self.last_time)

    def _alt_to_display(self, value_m):
        return float(value_m) / 0.3048 if self.imperial else float(value_m)

    def _alt_from_display(self, value):
        return float(value) * 0.3048 if self.imperial else float(value)

    def _vel_to_display(self, value_mps):
        return float(value_mps) / 0.3048 if self.imperial else float(value_mps)

    def _vel_from_display(self, value):
        return float(value) * 0.3048 if self.imperial else float(value)

    @property
    def _length_unit(self):
        return "ft" if self.imperial else "m"

    @property
    def _velocity_unit(self):
        return "ft/s" if self.imperial else "m/s"

    def _apply_unit_system(self, *_args):
        new_imperial = self.unit_toggle.currentIndex() == 1
        old_imperial = self.imperial
        changed = new_imperial != old_imperial

        flight_values = []
        geometry_values = []
        modulus_pa = None
        if changed:
            for widget in (
                self.simple_max_velocity,
                self.simple_burnout_alt,
                self.simple_elevation,
                self.alt_max,
            ):
                value = float(widget.value())
                flight_values.append(
                    (widget, value * 0.3048 if old_imperial else value)
                )
            for widget in (
                self.cr, self.ct, self.span, self.sweep, self.thickness,
            ):
                value = float(widget.value())
                geometry_values.append(
                    (widget, value * 0.0254 if old_imperial else value)
                )
            modulus_pa = (
                float(self.youngs_modulus.value()) * 6.894757e9
                if old_imperial
                else float(self.youngs_modulus.value()) * 1e9
            )

        self.imperial = new_imperial

        if self.imperial:
            self.simple_max_velocity.setRange(0.0, 23000.0)
            self.simple_max_velocity.setSuffix(" ft/s")
            self.simple_burnout_alt.setRange(0.0, 205000.0)
            self.simple_burnout_alt.setSuffix(" ft")
            self.simple_elevation.setRange(-1000.0, 33000.0)
            self.simple_elevation.setSuffix(" ft")
            self.alt_max.setRange(0.0, 205000.0)
            self.alt_max.setSuffix(" ft")
        else:
            self.simple_max_velocity.setRange(0.0, 7000.0)
            self.simple_max_velocity.setSuffix(" m/s")
            self.simple_burnout_alt.setRange(0.0, 62000.0)
            self.simple_burnout_alt.setSuffix(" m")
            self.simple_elevation.setRange(-300.0, 10000.0)
            self.simple_elevation.setSuffix(" m")
            self.alt_max.setRange(0.0, 62000.0)
            self.alt_max.setSuffix(" m")

        length_factor = 1.0 / 0.0254 if self.imperial else 1.0
        for widget, lo_m, hi_m, step_m in (
            (self.cr, 0.001, 5.0, 0.01),
            (self.ct, 0.0, 5.0, 0.01),
            (self.span, 0.001, 5.0, 0.01),
            (self.sweep, 0.0, 5.0, 0.01),
            (self.thickness, 0.0001, 0.1, 0.0005),
        ):
            widget.setRange(lo_m * length_factor, hi_m * length_factor)
            widget.setSingleStep(step_m * length_factor)
        for label, base in self.geometry_labels:
            label.setText(f"{base} ({self._fin_length_unit})")

        modulus_factor = (
            1e9 / 6.894757e9 if self.imperial else 1.0
        )
        self.youngs_modulus.setRange(
            0.01 * modulus_factor, 1000.0 * modulus_factor
        )
        self.youngs_modulus.setSingleStep(0.5 * modulus_factor)
        self.youngs_modulus.setSuffix(f" {self._modulus_unit}")

        if changed:
            for widget, value_si in flight_values:
                widget.setValue(
                    value_si / 0.3048 if self.imperial else value_si
                )
            for widget, value_m in geometry_values:
                widget.setValue(
                    value_m / 0.0254 if self.imperial else value_m
                )
            if modulus_pa is not None:
                self.youngs_modulus.setValue(
                    modulus_pa / 6.894757e9
                    if self.imperial
                    else modulus_pa / 1e9
                )

        self.simple_max_velocity_label.setText(
            f"Max velocity ({self._velocity_unit})"
        )
        self.simple_burnout_alt_label.setText(
            f"Burnout altitude AGL ({self._length_unit})"
        )
        self.simple_elevation_label.setText(
            f"Launch elevation ({self._length_unit} MSL)"
        )
        self.alt_max_label.setText(
            f"Max altitude ({self._length_unit})"
        )
        self._refresh_material_combo()
        self._update_material_summary()
        self._update_ork_info_text()
        self._update_ork_burnout_label()
        if self.last_result is not None and np.isfinite(
            self.last_result.get("min_flutter_velocity_mps", np.nan)
        ):
            vf = self._vel_to_display(
                self.last_result["min_flutter_velocity_mps"]
            )
            self.result_labels["vf"].setText(
                f"{vf:.1f} {self._velocity_unit}"
            )
            self._update_plot(self.last_result, self.last_time)

    def _update_ork_burnout_label(self):
        if self._ork_burnout_m is None:
            return
        altitude_display = self._alt_to_display(self._ork_burnout_m)
        source = "OpenRocket burnout"
        if self._ork_simulation_name:
            source += f" ({self._ork_simulation_name})"
        self.ork_burnout_info.setText(
            f"{source}: {altitude_display:,.0f} "
            f"{self._length_unit} AGL at t = "
            f"{self._ork_burnout_time_s:.2f} s; "
            f"max altitude set to burnout altitude."
        )

    def _update_verdict(self, fs, critical_mach):
        if fs is None or not np.isfinite(fs):
            self.will_flutter_answer.setText("UNKNOWN")
            unknown_color = "#b0b0b8" if self.dark_mode else "#666666"
            self.will_flutter_answer.setStyleSheet(
                f"font-size: 36px; font-weight: 700; color: {unknown_color};"
            )
            self.min_fos_label.setText("Min. FOS during flight: n/a")
            self.verdict_detail.setText(
                "No valid flutter solution found for the current inputs."
            )
            return
        fs = float(fs)
        will_flutter = fs <= 1.0
        self.will_flutter_answer.setText("YES" if will_flutter else "NO")
        if self.dark_mode:
            answer_color = "#ef5350" if will_flutter else "#66bb6a"
        else:
            answer_color = "#c62828" if will_flutter else "#2e7d32"
        self.will_flutter_answer.setStyleSheet(
            "font-size: 40px; font-weight: 700; color: "
            + answer_color
            + ";"
        )
        self.min_fos_label.setText(
            f"Min. FOS during flight: {fs:.2f}"
        )
        detail = f"Lowest margin at Mach {critical_mach:.2f}." if np.isfinite(critical_mach) else ""
        if not will_flutter:
            detail += " F.S. above 1.0 at the sampled flight conditions."
        self.verdict_detail.setText(detail.strip())

    def _build_figure(self):
        self.fig = self.canvas.figure
        self.ax_vf = self.fig.add_subplot(221)
        self.ax_fs = self.fig.add_subplot(222)
        self.ax_vf_t = self.fig.add_subplot(223)
        self.ax_fs_t = self.fig.add_subplot(224)
        self.fig.tight_layout(pad=2.5)

    # ----------------------------------------------------------------- compute
    def _fin_props(self):
        return {
            "fin_count": int(self.fin_count.value()),
            "cr": self._fin_length_from_display(self.cr.value()),
            "ct": self._fin_length_from_display(self.ct.value()),
            "span": self._fin_length_from_display(self.span.value()),
            "sweep": self._fin_length_from_display(self.sweep.value()),
            "thickness": self._fin_length_from_display(
                self.thickness.value()
            ),
        }

    def _refresh_material_combo(self):
        if not hasattr(self, "material"):
            return
        current = self.material.currentData()
        self.material.blockSignals(True)
        self.material.clear()
        for key, material in DEFAULT_MATERIALS.items():
            modulus = self._modulus_to_display(
                material.youngs_modulus_pa
            )
            self.material.addItem(
                f"{material.name} — E {modulus:.2f} "
                f"{self._modulus_unit}, ν {material.poisson_ratio:.2f}",
                key,
            )
        if current is None:
            current = "g10_fr4"
        index = self.material.findData(current)
        self.material.setCurrentIndex(index if index >= 0 else 0)
        self.material.blockSignals(False)

    def _apply_material_preset(self, *_args):
        """Load E and nu from the selected material preset."""
        material = DEFAULT_MATERIALS.get(self.material.currentData())
        if material is None:
            return
        for widget, value in (
            (
                self.youngs_modulus,
                self._modulus_to_display(material.youngs_modulus_pa),
            ),
            (self.poisson_ratio, material.poisson_ratio),
        ):
            widget.blockSignals(True)
            widget.setValue(float(value))
            widget.blockSignals(False)
        self._update_material_summary()

    def _update_material_summary(self, *_args):
        material = DEFAULT_MATERIALS.get(self.material.currentData())
        if material is None or not hasattr(self, "material_props"):
            return
        preset_e = self._modulus_to_display(
            material.youngs_modulus_pa
        )
        modulus_tolerance = max(1e-3, abs(preset_e) * 2e-4)
        custom = (
            abs(float(self.youngs_modulus.value()) - preset_e)
            > modulus_tolerance
            or abs(float(self.poisson_ratio.value())
                   - float(material.poisson_ratio)) > 1e-9
        )
        suffix = " (custom E/ν)" if custom else ""
        density = self._density_to_display(material.density_kg_m3)
        density_text = (
            f"{density:.4f}" if self.imperial else f"{density:.0f}"
        )
        self.material_props.setText(
            f"{material.name}: E = {self.youngs_modulus.value():.3f} "
            f"{self._modulus_unit}, "
            f"ν = {self.poisson_ratio.value():.3f}, "
            f"ρ = {density_text} {self._density_unit}{suffix}"
        )

    def _effective_material(self):
        material = DEFAULT_MATERIALS.get(self.material.currentData())
        if material is None:
            return None
        return replace(
            material,
            youngs_modulus_pa=self._modulus_from_display(
                self.youngs_modulus.value()
            ),
            poisson_ratio=float(self.poisson_ratio.value()),
            shear_modulus_pa=None,
        )

    def _simplified_flight(self):
        """Linear velocity ramp from 0 AGL to the burnout altitude."""
        n = 120
        max_velocity_mps = self._vel_from_display(
            self.simple_max_velocity.value()
        )
        burnout_alt_m = self._alt_from_display(
            self.simple_burnout_alt.value()
        )
        elevation_m = self._alt_from_display(
            self.simple_elevation.value()
        )
        agl = np.linspace(0.0, max(float(burnout_alt_m), 0.0), n)
        velocity_mps = np.linspace(
            0.0, max(float(max_velocity_mps), 0.0), n
        )
        altitude_m = elevation_m + agl
        _rho, _p, _t, a_ft_s, _mu = atmos(altitude_m / 0.3048)
        sound_speed = np.maximum(
            np.asarray(a_ft_s, dtype=float) * 0.3048, 1e-6
        )
        mach = velocity_mps / sound_speed
        if max_velocity_mps > 1e-9 and burnout_alt_m > 1e-9:
            burn_time = 2.0 * burnout_alt_m / max_velocity_mps
        else:
            burn_time = 1.0
        time = np.linspace(0.0, max(burn_time, 1e-3), n)
        return time, mach, velocity_mps, agl

    def _synthetic_flight(self):
        n = int(self.n_points.value())
        time = np.linspace(0.0, 40.0, n)
        mach = np.linspace(0.2, float(self.mach_max.value()), n)
        altitude_m = np.linspace(
            0.0, self._alt_from_display(self.alt_max.value()), n
        )
        _rho, _p, _t, a_ft_s, _mu = atmos(altitude_m / 0.3048)
        velocity_mps = mach * (np.asarray(a_ft_s) * 0.3048)
        return time, mach, velocity_mps, altitude_m

    def _update_ork_info_text(self):
        if not self._ork_filename:
            self.ork_info.setText("No OpenRocket file loaded")
            self.simple_ork_info.setText("No OpenRocket file loaded")
            return
        unit = self._fin_length_unit
        source = self._ork_filename
        if self._ork_fin_name:
            source += f" — {self._ork_fin_name}"
        shape_note = (
            " · freeform equivalent"
            if self._ork_fin_shape == "freeform" else ""
        )
        self.ork_info.setText(
            f"{source} — "
            f"cr {self.cr.value():.4f} {unit} · "
            f"span {self.span.value():.4f} {unit} · "
            f"t {self.thickness.value():.4f} {unit}"
            f"{shape_note}"
        )
        self.simple_ork_info.setText(
            f"{source} — "
            f"span {self.span.value():.4f} {unit} · "
            f"t {self.thickness.value():.4f} {unit}"
            f"{shape_note}"
        )

    def _select_ork_fin_set(self, fins):
        if len(fins) == 1:
            return fins[0]
        labels = []
        for i, fin in enumerate(fins):
            name = fin.get("name") or f"Fin set {i + 1}"
            span = self._fin_length_to_display(float(fin["span"]))
            shape = (
                ", freeform" if fin.get("shape") == "freeform" else ""
            )
            labels.append(
                f"{i + 1}: {name} — span {span:.3f} "
                f"{self._fin_length_unit}, "
                f"{int(fin['fin_count'])} fins{shape}"
            )
        selected, ok = QInputDialog.getItem(
            self,
            "Select fin set",
            "This OpenRocket file contains multiple fin sets.\n"
            "Select the fin set to analyse:",
            labels,
            0,
            False,
        )
        if not ok:
            return None
        return fins[labels.index(selected)]

    def _select_ork_simulation(self, simulations):
        if not simulations:
            return None, None
        if len(simulations) == 1:
            sim = simulations[0]
            return sim["index"], sim["name"]
        labels = []
        for sim in simulations:
            status = sim.get("status") or "unknown"
            detail = (
                "burnout data" if sim.get("has_burnout")
                else "no burnout event"
            )
            labels.append(
                f"{sim['index'] + 1}: {sim['name']} "
                f"({status}; {detail})"
            )
        selected, ok = QInputDialog.getItem(
            self,
            "Select simulation",
            "This OpenRocket file contains multiple simulation results.\n"
            "Select the simulation result to use:",
            labels,
            0,
            False,
        )
        if not ok:
            return None
        sim = simulations[labels.index(selected)]
        return sim["index"], sim["name"]

    def _load_ork(self):
        path, _filter = QFileDialog.getOpenFileName(
            self, "Load OpenRocket file", "",
            "OpenRocket (*.ork);;All files (*)",
        )
        if not path:
            return
        try:
            fins = load_fin_geometries(path)
            if not fins:
                raise ValueError(f"No fin sets found in {path}")
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "Import error", str(exc))
            return

        fin = self._select_ork_fin_set(fins)
        if fin is None:
            return

        try:
            simulations = list_openrocket_simulations(path)
        except Exception:
            simulations = []
        sim_choice = self._select_ork_simulation(simulations)
        if sim_choice is None:
            return
        simulation_index, simulation_name = sim_choice

        self.cr.setValue(self._fin_length_to_display(float(fin["cr"])))
        self.ct.setValue(self._fin_length_to_display(float(fin["ct"])))
        self.span.setValue(self._fin_length_to_display(float(fin["span"])))
        self.sweep.setValue(self._fin_length_to_display(float(fin["sweep"])))
        self.thickness.setValue(
            self._fin_length_to_display(float(fin["thickness"]))
        )
        self.fin_count.setValue(int(fin["fin_count"]))

        mkey = material_key_from_name(str(fin.get("material_name") or ""))
        if mkey and mkey in DEFAULT_MATERIALS:
            self.material.setCurrentIndex(list(DEFAULT_MATERIALS).index(mkey))

        self._ork_filename = os.path.basename(path)
        self._ork_fin_name = fin.get("name")
        self._ork_fin_shape = fin.get("shape")
        self._ork_simulation_name = simulation_name
        self._update_ork_info_text()
        self._ork_burnout_m = None
        self._ork_burnout_time_s = None
        try:
            burnout = load_openrocket_burnout(
                path, simulation_index=simulation_index
            )
        except Exception as exc:  # noqa: BLE001
            burnout = None
            self.ork_burnout_info.setText(
                f"OpenRocket burnout altitude: unavailable ({exc})"
            )
        if burnout is not None:
            self._ork_burnout_m = float(burnout["burnout_altitude_m"])
            self._ork_burnout_time_s = float(burnout["burnout_time_s"])
            altitude_display = self._alt_to_display(self._ork_burnout_m)
            self.alt_max.setValue(altitude_display)
            self.simple_burnout_alt.setValue(altitude_display)
            max_velocity_mps = burnout.get("max_velocity_mps")
            if max_velocity_mps is not None and np.isfinite(max_velocity_mps):
                self.simple_max_velocity.setValue(
                    self._vel_to_display(float(max_velocity_mps))
                )
            self._update_ork_burnout_label()
        elif not self.ork_burnout_info.text().startswith(
            "OpenRocket burnout altitude: unavailable"
        ):
            self.ork_burnout_info.setText(
                "OpenRocket burnout altitude: no packaged flight data."
            )
        self.calculate()

    def _toggle_flight_source(self):
        imported = self.flight_source.currentIndex() == 1
        for w in (self.mach_max, self.alt_max, self.n_points):
            w.setEnabled(not imported)
        self.load_csv_btn.setEnabled(imported)
        self._update_bulletin()

    def _load_flight_csv(self):
        path, _filter = QFileDialog.getOpenFileName(
            self, "Import flight simulation data", "",
            "Flight data (*.csv *.CSV);;All files (*)",
        )
        if not path:
            return
        try:
            time, mach, velocity_mps, altitude_m = load_rasaero_flight_csv(path)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "Import error", str(exc))
            self._csv_bad = True
            self._update_bulletin()
            return
        self._csv_bad = False
        self.imported_flight = (time, mach, velocity_mps, altitude_m)
        self.csv_info.setText(
            f"{os.path.basename(path)} — {len(mach)} points · "
            f"Mach {mach.min():.2f}–{mach.max():.2f} · "
            f"alt {altitude_m.min():.0f}–{altitude_m.max():.0f} m"
        )
        self.calculate()

    def _using_imported_csv(self):
        return (
            self.imported_flight is not None
            and self.flight_source.currentIndex() == 1
        )

    def _update_bulletin(self, fs=None):
        if not hasattr(self, "bulletin_lbl"):
            return
        if self._csv_bad:
            self.bulletin_lbl.setText(self.BULLETIN_BAD_FORMAT)
        elif self._using_imported_csv():
            if fs is not None and fs > 1.5:
                self.bulletin_lbl.setText("I'll be awright")
            else:
                self.bulletin_lbl.setText("We might be cooked.")
        else:
            self.bulletin_lbl.setText(self.BULLETIN_INITIAL)

    def _flight_condition(self):
        if self.simplified_toggle.isChecked():
            return self._simplified_flight()
        if self.imported_flight is not None and self.flight_source.currentIndex() == 1:
            return self.imported_flight
        return self._synthetic_flight()

    def calculate(self):
        if hasattr(self, "_auto_calc_timer"):
            self._auto_calc_timer.stop()
        # Commit any text still being edited in a spin box before reading it.
        # This also makes focus-out edits consistent on Windows.
        for spin in self.findChildren(QDoubleSpinBox):
            spin.interpretText()
        for spin in self.findChildren(QSpinBox):
            spin.interpretText()

        material = self._effective_material()
        if material is None:
            QMessageBox.critical(self, "Error", "Unknown material.")
            return

        time, mach, velocity_mps, altitude_m = self._flight_condition()
        try:
            result = compute_fin_flutter(
                self._fin_props(),
                material,
                mach,
                velocity_mps,
                altitude_m,
                airfoil=self.airfoil.currentText(),
                frequency_model=self.freq_model.currentText(),
                cg_fraction=float(self.cg_fraction.value()),
                elastic_axis_fraction=float(self.ea_fraction.value()),
                g_h=float(self.g_h.value()),
                g_alpha=float(self.g_alpha.value()),
                subsonic_correction=self.subsonic_corr.currentText(),
                mach_gate=float(self.mach_gate.value()),
            )
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "Calculation error", str(exc))
            return

        self.last_time = time
        self.last_result = result
        fs = result["min_safety_factor"]
        if np.isfinite(fs):
            self.result_labels["fs"].setText(f"{fs:.2f}")
            self.result_labels["mach"].setText(f"{result['critical_mach']:.2f}")
            self.result_labels["vf"].setText(
                f"{self._vel_to_display(result['min_flutter_velocity_mps']):.1f} "
                f"{self._velocity_unit}"
            )
            self.result_labels["mf"].setText(f"{result['min_flutter_mach']:.2f}")
        else:
            for key in self.result_labels:
                self.result_labels[key].setText("n/a")

        critical_mach = result.get("critical_mach")
        self._update_verdict(fs, critical_mach)
        self._update_bulletin(fs)
        self._update_plot(result, time)

    def _update_plot(self, r, time):
        self.ax_vf.clear()
        self.ax_fs.clear()
        self.ax_vf_t.clear()
        self.ax_fs_t.clear()
        factor = 1.0 / 0.3048 if self.imperial else 1.0
        vf = np.asarray(r["flutter_velocity_mps"], dtype=float) * factor
        flight_v = np.asarray(r["velocity_mps"], dtype=float) * factor
        vel_unit = self._velocity_unit

        self.ax_vf.plot(r["mach"], vf, label="Flutter velocity")
        self.ax_vf.plot(r["mach"], flight_v, "--", label="Flight velocity")
        self.ax_vf.set_ylabel(f"Velocity ({vel_unit})")
        self.ax_vf.set_title("Flutter velocity vs Mach")
        self.ax_vf.grid(True, alpha=0.3)
        self.ax_vf.legend()

        self.ax_fs.plot(r["mach"], r["safety_factor"], label="Flutter F.S.")
        self.ax_fs.axhline(1.0, color="red", linestyle="--", label="F.S. = 1.0")
        self.ax_fs.set_ylabel("Factor of safety")
        self.ax_fs.set_title("Flutter margin vs Mach")
        self.ax_fs.grid(True, alpha=0.3)
        self.ax_fs.legend()

        self.ax_vf_t.plot(time, vf, label="Flutter velocity")
        self.ax_vf_t.plot(time, flight_v, "--", label="Flight velocity")
        self.ax_vf_t.set_xlabel("Time (s)")
        self.ax_vf_t.set_ylabel(f"Velocity ({vel_unit})")
        self.ax_vf_t.set_title("Flutter velocity vs time")
        self.ax_vf_t.grid(True, alpha=0.3)
        self.ax_vf_t.legend()

        self.ax_fs_t.plot(time, r["safety_factor"], label="Flutter F.S.")
        self.ax_fs_t.axhline(1.0, color="red", linestyle="--", label="F.S. = 1.0")
        self.ax_fs_t.set_xlabel("Time (s)")
        self.ax_fs_t.set_ylabel("Factor of safety")
        self.ax_fs_t.set_title("Flutter margin vs time")
        self.ax_fs_t.grid(True, alpha=0.3)
        self.ax_fs_t.legend()

        self._apply_plot_theme()


def main():
    app = QApplication(sys.argv)
    win = FlutterShyGUI()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
