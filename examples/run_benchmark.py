"""Regenerate every figure and number of the README: python examples/run_benchmark.py"""
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pilegroup import nsga2, plotting as pl                       # noqa: E402
from pilegroup.design import Layout                               # noqa: E402
from pilegroup.report import as_dict, load_project, write         # noqa: E402
from pilegroup.view3d import animate_3d, plot_3d, write_html      # noqa: E402

ASSETS = ROOT / "assets"


def example(name: str) -> dict:
    r = load_project(ROOT / "examples" / f"{name}.json").solve()
    p = r.problem
    write(r, ROOT / "examples" / "results" / name)
    pl.plot_drawing(r.recommended, p, ASSETS / f"{name}_2d.png")
    plot_3d(r.recommended, p, ASSETS / f"{name}_3d.png")
    write_html(r.recommended, p, ROOT / "examples" / "results" / name / "foundation_3d.html")
    pl.plot_plans([("Best regular grid", r.grid), ("Recommended", r.recommended)], r, ASSETS / f"{name}_plan.png")
    pl.plot_plans([(f"Option {i + 1}", c) for i, c in enumerate(pl.alternatives(r))], r, ASSETS / f"{name}_options.png")
    if name == "building_column":
        pl.plot_soil(p.soil, p.diameters, p.lengths, p.pile, ASSETS / "soil.png")
        pl.plot_field(r, ASSETS / "field.png")
        pl.plot_pareto(r, ASSETS / "pareto.png")
    elif name == "blocked_area":
        pl.animate(r, ASSETS / "evolution.gif")
    if name != "building_column":
        animate_3d(r, ASSETS / f"{name}_3d.gif")
    return {"grid": as_dict(r.grid), "recommended": as_dict(r.recommended), "lightest": as_dict(r.lightest)}


def seeding(job: tuple[str, int]) -> tuple[str, list[list[float]]]:
    """Share of valid layouts per generation from topology-based or random first positions, without the grid seed."""
    kind, seed = job
    p = load_project(ROOT / "examples" / "building_column.json", population=60, length_types=1)
    rng = np.random.default_rng(seed)
    first, field, grid = p.first_population(rng)
    p.volume_cap = p.settings.volume_range * grid.objectives[0]
    first = first[1:]
    if kind == "random":
        half = 0.5 * abs(field.x[-1])                              # square of about the same area as the field
        first = [p.tidy(Layout(a.iD, a.iL, rng.uniform(-half, half, a.xy.shape)), rng) for a in first]
    log = []

    def record(g, pop):
        ok = pop.CV <= 0
        log.append([float(ok.mean()), float(pop.F[ok, 0].min()) if ok.any() else None])

    start = [p.evaluate(a)[1] <= 0 for a in first]
    nsga2.minimize(first, p.evaluate, p.vary, 40, rng, callback=record)
    return kind, [[float(np.mean(start)), None]] + log


if __name__ == "__main__":
    names = ["building_column", "blocked_area", "stepped_lengths"]
    with ProcessPoolExecutor(min(4, os.cpu_count() or 1)) as pool:
        runs = pool.map(example, names)
        seeds = pool.map(seeding, [(k, s) for k in ("topology", "random") for s in range(4)])
        out = dict(zip(names, runs))
        out["seeding"] = {"topology": [], "random": []}
        for kind, log in seeds:
            out["seeding"][kind].append(log)
    (ROOT / "examples" / "results" / "benchmark.json").write_text(json.dumps(out, indent=1))
    for n in names:
        for k in ("grid", "recommended", "lightest"):
            d = out[n][k]
            print(n, k, {q: d[q] for q in ("piles", "diameter_m", "lengths_m", "cap_thickness_m", "concrete_volume_m3", "load_path_m",
                                           "peak_to_mean", "elastic_peak_to_allowable", "settlement_mm")})
    for kind, logs in out["seeding"].items():
        for g in (0, 1, 5, 10, 20, 40):
            v = [log[g] for log in logs]
            print(kind, g, "valid", round(np.mean([a for a, _ in v]), 2), "lightest", [b and round(b, 1) for _, b in v])
