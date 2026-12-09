"""Minimal OpenRocket (.ork) importer for the FlutterShy GUI.

Extracts only the fin-set geometry and material name required for the flutter
analysis, so the GUI does not depend on the full RamSTARS ``ork_importer``
(which pulls in RocketPy and the rest of the RamSTARS stack).

An ``.ork`` file is a ZIP archive that contains an XML payload
(``rocket.ork`` or ``rocket.xml``).  OpenRocket stores lengths in SI metres,
so ``rootchord``, ``tipchord``, ``sweeplength``, ``height`` (the semispan) and
``thickness`` are read directly.

Freeform fin sets store their planform as ``finpoints``.  These are reduced
to an equivalent trapezoid (root chord, tip chord, semispan, and leading-edge
sweep) so the existing trapezoid-based flutter solver can analyse them.
"""

from __future__ import annotations

import zipfile
import xml.etree.ElementTree as ET


def _auto_float(value, default=0.0):
    """Parse OpenRocket numeric text, including ``auto 0.0508``."""
    if value is None:
        return default
    text = str(value).strip()
    if text.startswith("auto"):
        parts = text.split()
        return float(parts[1]) if len(parts) > 1 else default
    try:
        return float(text)
    except (TypeError, ValueError):
        return default


def _read_xml(path):
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path, "r") as archive:
            for name in archive.namelist():
                if name.endswith(("rocket.ork", "rocket.xml", ".xml")):
                    return archive.read(name)
        raise ValueError("No XML payload found inside the .ork archive")
    with open(path, "rb") as handle:
        return handle.read()


def _material_name(finset):
    for child in finset:
        if child.tag.lower() == "material":
            text = (child.text or "").strip()
            if text:
                return text
    return None


def _element_name(elem):
    """Best-effort display name for an OpenRocket component/simulation."""
    name = (elem.findtext("name") or elem.attrib.get("name") or "").strip()
    return name or None


def _freeform_points(finset):
    """Return the ``(x, y)`` planform points from a freeform fin set."""
    finpoints = None
    for child in finset:
        if child.tag.split("}")[-1].lower() == "finpoints":
            finpoints = child
            break
    if finpoints is None:
        return []
    points = []
    for point in finpoints.iter():
        if point.tag.split("}")[-1].lower() != "point":
            continue
        try:
            points.append((
                float(point.attrib["x"]),
                float(point.attrib["y"]),
            ))
        except (KeyError, ValueError):
            continue
    return points


def _freeform_equivalent(points):
    """Reduce a freeform fin polygon to an equivalent trapezoid.

    ``x`` runs along the chord and ``y`` is the semispan.  The root and tip
    stations are the extreme spanwise points; their chord extents give
    ``cr``/``ct`` and the leading-edge offset gives ``sweep``.
    """
    if len(points) < 3:
        return None
    ys = [point[1] for point in points]
    y_min, y_max = min(ys), max(ys)
    span = y_max - y_min
    if span <= 1e-9:
        return None
    tolerance = max(1e-9, 1e-6 * span)
    root_x = [
        point[0] for point in points
        if abs(point[1] - y_min) <= tolerance
    ]
    tip_x = [
        point[0] for point in points
        if abs(point[1] - y_max) <= tolerance
    ]
    if not root_x or not tip_x:
        return None
    return {
        "cr": max(root_x) - min(root_x),
        "ct": max(tip_x) - min(tip_x),
        "span": span,
        "sweep": min(tip_x) - min(root_x),
    }


def load_fin_geometries(ork_path):
    """Return one dict per fin set found in the OpenRocket design.

    Each dict contains ``name``, ``fin_count``, ``cr``, ``ct``, ``span``,
    ``sweep``, ``thickness`` (all in metres) and ``material_name`` (or
    ``None``).  ``span`` is OpenRocket's fin ``height`` (the semispan),
    matching the convention used by the RamSTARS fin flutter adapter.

    OpenRocket freeform fin sets are reduced to an equivalent trapezoid from
    their ``finpoints`` polygon.  The returned dict also carries
    ``shape="freeform"`` and the original ``points`` list.
    """
    root = ET.fromstring(_read_xml(ork_path))
    results = []
    for elem in root.iter():
        if not elem.tag.lower().endswith("finset"):
            continue
        fin = {
            "name": _element_name(elem),
            "fin_count": 4,
            "cr": 0.15,
            "ct": 0.05,
            "span": 0.08,
            "sweep": 0.06,
            "thickness": 0.003,
            "material_name": None,
        }
        if elem.findtext("fincount"):
            fin["fin_count"] = int(_auto_float(elem.findtext("fincount"), 4))
        if elem.findtext("rootchord"):
            fin["cr"] = _auto_float(elem.findtext("rootchord"), fin["cr"])
        if elem.findtext("tipchord"):
            fin["ct"] = _auto_float(elem.findtext("tipchord"), fin["ct"])
        if elem.findtext("height") or elem.findtext("span"):
            fin["span"] = _auto_float(
                elem.findtext("height") or elem.findtext("span"), fin["span"]
            )
        if elem.findtext("sweeplength") or elem.findtext("sweep"):
            fin["sweep"] = _auto_float(
                elem.findtext("sweeplength") or elem.findtext("sweep"),
                fin["sweep"],
            )
        if elem.findtext("thickness"):
            fin["thickness"] = _auto_float(elem.findtext("thickness"), fin["thickness"])

        finpoints = _freeform_points(elem)
        is_freeform = (
            "freeform" in elem.tag.lower()
            or (
                bool(finpoints)
                and not elem.findtext("rootchord")
                and not elem.findtext("tipchord")
            )
        )
        if is_freeform:
            equivalent = _freeform_equivalent(finpoints)
            if equivalent is None:
                # A freeform fin without a usable polygon cannot be reduced
                # to the trapezoid the flutter solver expects.
                continue
            fin.update(equivalent)
            fin["shape"] = "freeform"
            fin["points"] = finpoints
        else:
            fin["shape"] = "trapezoid"

        fin["material_name"] = _material_name(elem)
        results.append(fin)
    return results


def load_fin_geometry(ork_path):
    """Return the main fin set's geometry (largest semispan) from the design."""
    fins = load_fin_geometries(ork_path)
    if not fins:
        raise ValueError(f"No fin sets found in {ork_path}")
    return max(fins, key=lambda f: f["span"])


def _local_tag(elem):
    return elem.tag.split("}")[-1].lower()


def _parse_float(value, default=float("nan")):
    try:
        text = str(value).strip()
        if not text or text.lower() == "nan":
            return default
        return float(text)
    except (TypeError, ValueError):
        return default


def _all_simulations(root):
    return [
        elem for elem in root.iter() if _local_tag(elem) == "simulation"
    ]


def _simulation_data(sim):
    return next(
        (elem for elem in sim.iter() if _local_tag(elem) == "flightdata"),
        None,
    )


def _simulation_branch(sim):
    flightdata = _simulation_data(sim)
    if flightdata is None:
        return None
    return next(
        (elem for elem in flightdata.iter() if _local_tag(elem) == "databranch"),
        None,
    )


def _simulation_label(sim, index):
    return _element_name(sim) or f"Simulation {index + 1}"


def list_openrocket_simulations(ork_path):
    """Return simulations that contain packaged flight data.

    Each item has ``index`` (position in the OpenRocket simulation list),
    ``name``, ``status``, ``branch_name``, and ``has_burnout``.  The GUI uses
    the list to prompt when more than one result is available.
    """
    root = ET.fromstring(_read_xml(ork_path))
    results = []
    for index, sim in enumerate(_all_simulations(root)):
        branch = _simulation_branch(sim)
        if branch is None:
            continue
        has_burnout = any(
            _local_tag(event) == "event"
            and str(event.attrib.get("type", "")).lower() == "burnout"
            for event in sim.iter()
        )
        results.append({
            "index": index,
            "name": _simulation_label(sim, index),
            "status": sim.attrib.get("status", ""),
            "branch_name": branch.attrib.get("name", ""),
            "has_burnout": has_burnout,
        })
    return results


def load_openrocket_burnout(ork_path, simulation_index=None):
    """Read a packaged OpenRocket simulation's burnout condition.

    OpenRocket stores simulations in the ``.ork`` ZIP as
    ``<simulations><simulation>`` with ``<event type="burnout">`` and a
    ``<flightdata>`` table.  This returns the burnout time, AGL altitude,
    apogee, and max Mach when those are available.

    ``simulation_index`` selects the simulation by its position in the
    OpenRocket simulation list.  When omitted, the original behaviour is
    retained: the first up-to-date simulation with flight data is used.

    Returns ``None`` when the file has no packaged flight data.
    """
    root = ET.fromstring(_read_xml(ork_path))
    simulations = _all_simulations(root)
    if not simulations:
        return None

    if simulation_index is not None:
        if simulation_index < 0 or simulation_index >= len(simulations):
            return None
        selected = simulations[simulation_index]
        if _simulation_data(selected) is None:
            return None
        selected_index = simulation_index
    else:
        selected = next(
            (
                sim for sim in simulations
                if str(sim.attrib.get("status", "")).lower() == "uptodate"
                and _simulation_data(sim) is not None
            ),
            next(
                (sim for sim in simulations if _simulation_data(sim) is not None),
                None,
            ),
        )
        if selected is None:
            return None
        selected_index = simulations.index(selected)

    flightdata = _simulation_data(selected)
    branch = next(
        (elem for elem in flightdata.iter() if _local_tag(elem) == "databranch"),
        None,
    )
    if branch is None:
        return None

    types = [name.strip() for name in branch.attrib.get("types", "").split(",")]
    columns = {}
    for index, name in enumerate(types):
        columns[name] = index
    time_index = columns.get("Time")
    altitude_index = columns.get("Altitude")
    if altitude_index is None:
        altitude_index = columns.get("Altitude above sea level")
    if time_index is None or altitude_index is None:
        return None

    times = []
    altitudes = []
    machs = []
    velocities = []
    mach_index = columns.get("Mach number")
    velocity_index = columns.get("Total velocity")
    for point in branch:
        if _local_tag(point) != "datapoint":
            continue
        if not point.text:
            continue
        fields = point.text.split(",")
        if len(fields) <= max(time_index, altitude_index):
            continue
        time = _parse_float(fields[time_index])
        altitude = _parse_float(fields[altitude_index])
        if not (float("-inf") < time < float("inf")):
            continue
        if not (float("-inf") < altitude < float("inf")):
            continue
        times.append(time)
        altitudes.append(altitude)
        if mach_index is not None and mach_index < len(fields):
            machs.append(_parse_float(fields[mach_index]))
        if velocity_index is not None and velocity_index < len(fields):
            velocities.append(_parse_float(fields[velocity_index]))
    if not times:
        return None

    burnout_time = None
    for event in selected.iter():
        if _local_tag(event) != "event":
            continue
        if str(event.attrib.get("type", "")).lower() != "burnout":
            continue
        value = _parse_float(event.attrib.get("time"))
        if float("-inf") < value < float("inf"):
            burnout_time = value
            break
    if burnout_time is None:
        return None

    # Interpolate the AGL altitude at the packaged burnout event.
    order = sorted(range(len(times)), key=lambda i: times[i])
    t_sorted = [times[i] for i in order]
    alt_sorted = [altitudes[i] for i in order]
    if burnout_time <= t_sorted[0]:
        burnout_altitude = alt_sorted[0]
    elif burnout_time >= t_sorted[-1]:
        burnout_altitude = alt_sorted[-1]
    else:
        import bisect
        pos = bisect.bisect_left(t_sorted, burnout_time)
        t0, t1 = t_sorted[pos - 1], t_sorted[pos]
        a0, a1 = alt_sorted[pos - 1], alt_sorted[pos]
        frac = 0.0 if t1 == t0 else (burnout_time - t0) / (t1 - t0)
        burnout_altitude = a0 + frac * (a1 - a0)

    finite_machs = [v for v in machs if v == v]
    finite_velocities = [v for v in velocities if v == v]
    return {
        "burnout_time_s": float(burnout_time),
        "burnout_altitude_m": float(burnout_altitude),
        "apogee_m": float(max(altitudes)),
        "max_mach": float(max(finite_machs)) if finite_machs else None,
        "max_velocity_mps": (
            float(max(finite_velocities)) if finite_velocities else None
        ),
        "branch_name": branch.attrib.get("name", ""),
        "simulation_index": selected_index,
        "simulation_name": _simulation_label(selected, selected_index),
    }
