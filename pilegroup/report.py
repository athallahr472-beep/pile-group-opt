"""Project file input and written results."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from .cap import CapRules
from .design import Check, Problem, Result, Settings
from .group import LoadCase
from .soil import Layer, PileType, SoilProfile


def _tuples(d: dict) -> dict:
    return {k: tuple(tuple(x) if isinstance(x, list) else x for x in v) if isinstance(v, list) else v for k, v in d.items()}


def load_project(path: str | Path, **overrides) -> Problem:
    """Read a JSON project: soil, service, and optionally ultimate, pile, cap and settings."""
    path = Path(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    unknown = set(data) - {"name", "soil", "water_table", "service", "ultimate", "pile", "cap", "settings"}
    if unknown:
        raise ValueError(f"unknown entries in {path.name}: {', '.join(sorted(unknown))}")
    water = data.get("water_table", 1e9)
    soil = data["soil"]
    profile = (SoilProfile.from_csv(path.parent / soil, water) if isinstance(soil, str)
               else SoilProfile([Layer(**x) for x in soil], water))
    cases = {k: [LoadCase(**c) for c in data[k]] for k in ("service", "ultimate") if data.get(k)}
    settings = {**_tuples(data.get("settings", {})), **{k: v for k, v in overrides.items() if v is not None}}
    return Problem(cases.get("service", []), profile, PileType(**data.get("pile", {})),
                   CapRules(**_tuples(data.get("cap", {}))), cases.get("ultimate"), Settings(**settings))


def as_dict(c: Check) -> dict:
    v, path, peak = c.objectives
    return {
        "piles": c.n, "diameter_m": c.D, "lengths_m": [round(float(v), 3) for v in c.lengths], "cap_thickness_m": round(c.cap.h, 3),
        "cap_thickness_set_by": c.cap.governing,
        "concrete_volume_m3": round(v, 2), "load_path_m": round(path, 3), "peak_to_mean": round(peak, 3),
        "elastic_peak_to_allowable": round(c.elastic_peak, 3),
        "settlement_mm": round(1000 * c.settlement, 1), "allowable_compression_kN": [round(float(v), 1) for v in c.allow_compression],
        "coordinates_m": [[round(float(a), 3) for a in p] for p in c.layout.xy],
        "cap_outline_m": [[round(float(a), 3) for a in p] for p in c.cap.polygon],
        "cap_steel_mm2_per_m": [round(a) for a in c.cap.As],
        "checks": {k: round(r, 3) for k, r in c.ratios.items()},
    }


def write(result: Result, folder: str | Path) -> Path:
    """Write result.json, piles.csv and report.md."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    p, best = result.problem, result.recommended
    (folder / "result.json").write_text(json.dumps({
        "recommended": as_dict(best), "lightest": as_dict(result.lightest),
        "regular_grid": as_dict(result.grid) if result.grid else None,
        "front": [as_dict(c) for c in result.front]}, indent=1), encoding="utf-8")
    with open(folder / "piles.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["pile", "x_m", "y_m", "length_m", "allowable_kN", *(f"N_{c.name}_kN" for c in p.service)])
        for i, xy in enumerate(best.layout.xy):
            w.writerow([i + 1, *(f"{a:.2f}" for a in xy), f"{best.lengths[i]:g}", f"{best.allow_compression[i]:.0f}", *(f"{n:.0f}" for n in best.service[:, i])])

    rows = [("Recommended", best), ("Lightest", result.lightest)] + ([("Best regular grid", result.grid)] if result.grid else [])
    out = ["# Pile group design", "", "| | " + " | ".join(n for n, _ in rows) + " |", "|---|" + "---:|" * len(rows)]
    for label, get in (
            ("Piles", lambda c: f"{c.n}"), ("Diameter (m)", lambda c: f"{c.D:g}"), ("Length (m)", lambda c: c.length_text),
            ("Cap thickness (m)", lambda c: f"{c.cap.h:.2f}"), ("Concrete (m3)", lambda c: f"{c.objectives[0]:.1f}"),
            ("Load path length (m)", lambda c: f"{c.objectives[1]:.2f}"), ("Peak / mean pile utilization", lambda c: f"{c.objectives[2]:.2f}"),
            ("Peak load with interaction / allowable", lambda c: f"{c.elastic_peak:.2f}"),
            ("Settlement (mm)", lambda c: f"{1000 * c.settlement:.1f}"),
            ("Allowable load per pile (kN)", lambda c: " / ".join(f"{v:.0f}" for v in np.unique(c.allow_compression)))):
        out.append(f"| {label} | " + " | ".join(get(c) for _, c in rows) + " |")
    out += ["", "## Checks of the recommended design", "", "| Check | Demand / capacity |", "|---|---:|"]
    out += [f"| {k} | {v:.2f} |" for k, v in best.ratios.items()]
    out += ["", f"Cap thickness {best.cap.h:.2f} m is the smallest in 50 mm steps that passes every cap check. "
            f"It is set by {best.cap.governing}.", "", f"Bottom steel: {best.cap.As[0]:.0f} mm2/m along x, {best.cap.As[1]:.0f} mm2/m along y.", "",
            "## Pile positions and service loads", "", "| Pile | x (m) | y (m) | L (m) | Allowable (kN) | " + " | ".join(f"{c.name} (kN)" for c in p.service) + " |",
            "|---:|" + "---:|" * (4 + len(p.service))]
    out += [f"| {i + 1} | {x:.2f} | {y:.2f} | {best.lengths[i]:g} | {best.allow_compression[i]:.0f} | " + " | ".join(f"{n:.0f}" for n in best.service[:, i]) + " |"
            for i, (x, y) in enumerate(best.layout.xy)]
    out += ["", "The pile checks use the usual rigid cap on pile springs. Pile-soil-pile interaction moves load to the "
            "outer piles; the row \"Peak load with interaction\" shows that elastic upper estimate for information."]
    out += ["", "Preliminary design. Lateral load, downdrag, liquefaction and detailing are not checked.", ""]
    (folder / "report.md").write_text("\n".join(out), encoding="utf-8")
    return folder / "report.md"
