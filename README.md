# FlutterSlop


This code is based on the original FlutterShy MATLAB suite by Alexander Ketzle
([`AKetzle/FlutterShy`](https://github.com/AKetzle/FlutterShy)). It includes a
Python implementation of the subsonic and supersonic flutter methods, a
flight-condition adapter, an OpenRocket geometry/burnout importer, and a
desktop GUI.

## Features

- Subsonic Theodorsen / TR496 / TR685 and supersonic Kearns methods
- Fin bending and torsion frequency models, including a swept-plate
  Rayleigh-Ritz solver with a rigidly clamped root, automatically used only
  above 60° leading-edge sweep
- Simplified GUI with max velocity, burnout altitude, and launch elevation
- Linear velocity ramp from 0 AGL to burnout altitude
- OpenRocket `.ork` geometry, material, and packaged-flight burnout import
- Metric/imperial unit toggle for flight values, fin dimensions, and material
  properties
- Light/dark interface theme toggle
- Detailed plots for flutter velocity and factor of safety
- Portable PyInstaller build spec

## Layout

```text
core/
  fin_frequencies.py             fin bending/torsion frequency models
  flutter_adapter.py             SI/RamSTARS-facing flutter adapter
  fluttershy_python/             the Python port
    flutter_shy.py               core flutter solver
    flutter_shy_gui.py           PyQt6 desktop GUI
    calculate_fin_properties.py  fin geometry/property calculations
    atmos.py                     standard atmosphere
    kearns_supersonic.py         supersonic method
    tr496_tr685.py               subsonic correction methods
    ork_import.py                OpenRocket geometry/burnout importer
tests/
  test_fluttershy_gui.py         headless GUI smoke test
  test_ork_burnout.py            synthetic OpenRocket burnout test
FlutterShy.spec                  PyInstaller build specification
build_fluttershy.sh              Linux standalone-build helper
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run the GUI

```bash
python core/fluttershy_python/flutter_shy_gui.py
```

The GUI defaults to the simplified view. Toggle **Simplified view** off to
show the full flight-data, airfoil, and flutter-parameter controls.

## Run the solver as a library

```python
import sys

sys.path.insert(0, "core")

from fluttershy_python import flutter_shy

result = flutter_shy(parameters)
```

See `core/flutter_adapter.py` for the high-level input/output adapter.

## Tests

```bash
QT_QPA_PLATFORM=offscreen python tests/test_fluttershy_gui.py
python tests/test_ork_burnout.py
```

## Build a standalone executable

Linux:

```bash
./build_fluttershy.sh
```

Windows:

```bash
python -m PyInstaller --noconfirm --clean FlutterShy.spec
```

The executable is written to `dist/FlutterShy` or `dist/FlutterShy.exe`.

## Material data note

The material presets in `core/flutter_adapter.py` are representative
screening values, not certified allowables. Composite presets apply a
**0.7× knockdown** to the isotropic shear estimate
`G = E/[2(1 + ν)]` unless an explicit shear modulus is supplied. Printed
thermoplastics and composite laminates are anisotropic and depend on print
orientation, infill, layup, moisture, and temperature. For design-critical
fins, enter measured or datasheet properties for the actual material and load
direction.

## Attribution

FlutterShy was originally developed by Alexander Ketzle. This repository is a
Python port and GUI wrapper; retain the upstream project's attribution and
license terms when redistributing.
