"""Command line: python -m pilegroup project.json, or --P --Mx --My --soil soil.csv."""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")       # the matrices are small; more threads only slow them down
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="pilegroup", description="Optimized pile group from column loads and soil data.")
    ap.add_argument("project", nargs="?", help="JSON project file")
    ap.add_argument("--P", type=float, help="service axial load, kN, positive downward")
    ap.add_argument("--Mx", type=float, default=0.0, help="service moment that loads the piles at +y, kN m")
    ap.add_argument("--My", type=float, default=0.0, help="service moment that loads the piles at +x, kN m")
    ap.add_argument("--reversible", action="store_true", help="also check -Mx and -My")
    ap.add_argument("--soil", help="CSV with the columns thickness, kind, gamma, N, cu, E")
    ap.add_argument("--water-table", type=float, default=1e9, help="depth, m")
    ap.add_argument("--column", type=float, nargs=2, default=(0.5, 0.5), metavar=("X", "Y"), help="column size, m")
    ap.add_argument("--method", choices=("bored", "driven"), default="bored")
    ap.add_argument("--symmetry", choices=("none", "x", "y", "xy"))
    ap.add_argument("--length-types", type=int, metavar="N", help="different pile lengths allowed in one group (default 3, 1 = all equal)")
    ap.add_argument("--vary-lengths", action="store_true", help="ask for at least two pile lengths, even when equal ones are lighter")
    ap.add_argument("--generations", type=int)
    ap.add_argument("--population", type=int)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--out", default="output")
    ap.add_argument("--gif", action="store_true", help="also save a 3D animation of the search")
    ap.add_argument("--no-plots", action="store_true")
    a = ap.parse_args(argv)

    from .cap import CapRules
    from .design import Problem, Settings
    from .group import LoadCase
    from .report import load_project, write
    from .soil import PileType, SoilProfile

    chosen = {k: getattr(a, k) for k in ("symmetry", "length_types", "generations", "population", "seed") if getattr(a, k) is not None}
    if a.vary_lengths:
        chosen["length_types_min"] = 2
    try:
        if a.project:
            problem = load_project(a.project, **chosen)
        elif a.P is not None and a.soil:
            cases = [LoadCase("service", a.P, a.Mx, a.My)]
            if a.reversible:
                cases.append(LoadCase("reversed", a.P, -a.Mx, -a.My))
            problem = Problem(cases, SoilProfile.from_csv(a.soil, a.water_table), PileType(a.method),
                              CapRules(column=tuple(a.column)), settings=Settings(**chosen))
        else:
            ap.error("give a project file, or --P and --soil")

        def progress(g, pop):
            if sys.stderr.isatty():
                print(f"\rgeneration {g}/{problem.settings.generations}", end="", file=sys.stderr)

        result = problem.solve(progress)
    except (ValueError, RuntimeError, OSError, KeyError, TypeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    report, out = write(result, a.out), Path(a.out)
    if not a.no_plots:
        from . import plotting as pl
        from .view3d import animate_3d, plot_3d, write_html
        pl.plot_drawing(result.recommended, problem, out / "drawing_2d.png")
        plot_3d(result.recommended, problem, out / "foundation_3d.png")
        write_html(result.recommended, problem, out / "foundation_3d.html")
        if a.gif:
            animate_3d(result, out / "search_3d.gif")
        pl.plot_soil(problem.soil, problem.diameters, problem.lengths, problem.pile, out / "soil.png")
        pl.plot_field(result, out / "field.png")
        pl.plot_pareto(result, out / "pareto.png")
        plans = ([("Best regular grid", result.grid)] if result.grid else []) + [("Recommended", result.recommended)]
        pl.plot_plans(plans, result, out / "plan.png")
        pl.plot_plans([(f"Option {i + 1}", c) for i, c in enumerate(pl.alternatives(result))], result, out / "options.png")
    print("\n" + report.read_text(encoding="utf-8").split("## Pile positions")[0])
    print(f"Files written to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
