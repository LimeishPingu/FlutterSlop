#!/usr/bin/env python3
"""Test OpenRocket packaged-flight burnout extraction."""

from __future__ import annotations

import os
import sys
import tempfile
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CORE = os.path.join(ROOT, "core")
if CORE not in sys.path:
    sys.path.insert(0, CORE)

from fluttershy_python.ork_import import (  # noqa: E402
    list_openrocket_simulations,
    load_fin_geometry,
    load_fin_geometries,
    load_openrocket_burnout,
)

XML = """<?xml version="1.0" encoding="UTF-8"?>
<rocket>
  <simulations>
    <simulation status="uptodate">
      <events>
        <event type="burnout" time="2.0"/>
      </events>
      <flightdata>
        <databranch name="Sustainer"
          types="Time,Altitude,Mach number,Total velocity">
          <datapoint>0,0,0,0</datapoint>
          <datapoint>1,500,0.8,250</datapoint>
          <datapoint>2,1000,1.2,300</datapoint>
          <datapoint>3,1500,1.0,280</datapoint>
        </databranch>
      </flightdata>
    </simulation>
  </simulations>
</rocket>
"""


MULTI_XML = """<?xml version="1.0" encoding="UTF-8"?>
<rocket>
  <finsets>
    <finset>
      <name>Main fins</name>
      <fincount>4</fincount>
      <rootchord>0.20</rootchord>
      <tipchord>0.05</tipchord>
      <height>0.10</height>
      <sweeplength>0.08</sweeplength>
      <thickness>0.004</thickness>
    </finset>
    <finset>
      <name>Canard fins</name>
      <fincount>3</fincount>
      <rootchord>0.08</rootchord>
      <tipchord>0.03</tipchord>
      <height>0.04</height>
      <sweeplength>0.03</sweeplength>
      <thickness>0.002</thickness>
    </finset>
  </finsets>
  <simulations>
    <simulation status="uptodate">
      <name>Flight A</name>
      <events><event type="burnout" time="2.0"/></events>
      <flightdata>
        <databranch name="Sustainer" types="Time,Altitude,Mach number,Total velocity">
          <datapoint>0,0,0,0</datapoint>
          <datapoint>2,1000,1.2,300</datapoint>
        </databranch>
      </flightdata>
    </simulation>
    <simulation status="uptodate">
      <name>Flight B</name>
      <events><event type="burnout" time="3.0"/></events>
      <flightdata>
        <databranch name="Sustainer" types="Time,Altitude,Mach number,Total velocity">
          <datapoint>0,0,0,0</datapoint>
          <datapoint>3,2000,1.5,450</datapoint>
        </databranch>
      </flightdata>
    </simulation>
  </simulations>
</rocket>
"""


FREEFORM_XML = """<?xml version="1.0" encoding="UTF-8"?>
<rocket>
  <finsets>
    <freeformfinset>
      <name>Freeform fins</name>
      <fincount>3</fincount>
      <finpoints>
        <point x="0.00" y="0.00"/>
        <point x="0.20" y="0.00"/>
        <point x="0.28" y="0.12"/>
        <point x="0.23" y="0.12"/>
      </finpoints>
      <thickness>0.004</thickness>
      <material>Carbon fiber</material>
    </freeformfinset>
  </finsets>
</rocket>
"""


def main():
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "test.ork")
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr("rocket.ork", XML)
        data = load_openrocket_burnout(path)
        assert data is not None
        assert abs(data["burnout_time_s"] - 2.0) < 1e-9
        assert abs(data["burnout_altitude_m"] - 1000.0) < 1e-9
        assert abs(data["apogee_m"] - 1500.0) < 1e-9
        assert abs(data["max_mach"] - 1.2) < 1e-9
        assert abs(data["max_velocity_mps"] - 300.0) < 1e-9

        multi_path = os.path.join(tmp, "multi.ork")
        with zipfile.ZipFile(multi_path, "w") as archive:
            archive.writestr("rocket.ork", MULTI_XML)
        fins = load_fin_geometries(multi_path)
        assert [f["name"] for f in fins] == ["Main fins", "Canard fins"]
        assert fins[0]["fin_count"] == 4
        assert fins[1]["fin_count"] == 3
        sims = list_openrocket_simulations(multi_path)
        assert [s["name"] for s in sims] == ["Flight A", "Flight B"]
        selected = load_openrocket_burnout(multi_path, simulation_index=1)
        assert selected is not None
        assert selected["simulation_index"] == 1
        assert selected["simulation_name"] == "Flight B"
        assert abs(selected["burnout_altitude_m"] - 2000.0) < 1e-9
        assert abs(selected["max_velocity_mps"] - 450.0) < 1e-9

        freeform_path = os.path.join(tmp, "freeform.ork")
        with zipfile.ZipFile(freeform_path, "w") as archive:
            archive.writestr("rocket.ork", FREEFORM_XML)
        freeform = load_fin_geometries(freeform_path)
        assert len(freeform) == 1
        fin = freeform[0]
        assert fin["name"] == "Freeform fins"
        assert fin["shape"] == "freeform"
        assert fin["fin_count"] == 3
        assert abs(fin["cr"] - 0.20) < 1e-9
        assert abs(fin["ct"] - 0.05) < 1e-9
        assert abs(fin["span"] - 0.12) < 1e-9
        assert abs(fin["sweep"] - 0.23) < 1e-9
        assert abs(fin["thickness"] - 0.004) < 1e-9
        assert len(fin["points"]) == 4
        assert fin["material_name"] == "Carbon fiber"
        assert load_fin_geometry(freeform_path)["shape"] == "freeform"
    print("OpenRocket burnout/simulation selection: OK")


if __name__ == "__main__":
    main()
