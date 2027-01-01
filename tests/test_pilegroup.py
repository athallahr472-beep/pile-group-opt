import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from PIL import Image
from scipy.sparse.linalg import spsolve

from pilegroup import CapRules, Layer, LoadCase, PileType, Problem, Settings, SoilProfile
from pilegroup import nsga2
from pilegroup.cap import cap_polygon, chord, design_cap, polygon_area
from pilegroup.design import Layout
from pilegroup.group import group_response, load_matrix, pile_loads
from pilegroup.plotting import plot_drawing
from pilegroup.report import load_project, write
from pilegroup.soil import block_capacity, head_stiffness, pile_capacity
from pilegroup.topology import optimize_field, place_piles, plate_matrix
from pilegroup.view3d import animate_3d, geometry, plot_3d, volume, write_html

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
GRID9 = np.array([[x, y] for x in (-1.5, 0, 1.5) for y in (-1.5, 0, 1.5)])


class SoilTests(unittest.TestCase):
    def test_clay_capacity_by_hand(self):
        # cu = 50 kPa, buoyant weight 8 kN/m3, L = 10 m, D = 0.5 m, water at the surface
        soil = SoilProfile([Layer(20, "clay", gamma=17.81, cu=50)], water_table=0.0, dz=0.02)
        z = np.linspace(0, 10, 20001)[1:]
        psi = 50 / (8.0 * z)
        alpha = np.minimum(np.where(psi <= 1, 0.5 * psi**-0.5, 0.5 * psi**-0.25), 1.0)
        shaft = np.pi * 0.5 * 10 * (alpha * 50).mean()
        base = 9 * 50 * np.pi * 0.25 / 4
        c = pile_capacity(soil, 0.5, 10.0)
        self.assertAlmostEqual(c.shaft / shaft, 1.0, delta=0.005)
        self.assertAlmostEqual(c.base / base, 1.0, delta=0.005)
        self.assertAlmostEqual(c.allow_compression, (c.shaft + c.base) / 2.5, delta=0.1)

    def test_rigid_pile_stiffness(self):
        # Randolph & Wroth (1978) for a rigid pile in uniform soil: shaft 2 pi L G / ln(rm/r0) + base 4 r0 G / (1 - nu)
        layer = Layer(40, "clay", cu=50, E=30000)
        k, _ = head_stiffness(SoilProfile([layer], dz=0.02), 0.6, 15.0, Ep=1e13)
        nu = 0.5
        G, r0, L = 30000 / (2 * (1 + nu)), 0.3, 15.0
        rm = 2.5 * L * (1 - nu)
        self.assertAlmostEqual(k / (2 * np.pi * L * G / np.log(rm / r0) + 4 * r0 * G / (1 - nu)), 1.0, delta=0.02)

    def test_block_in_clay(self):
        soil = SoilProfile([Layer(40, "clay", cu=40)])
        q = block_capacity(soil, 4.0, 4.0, 20.0)
        self.assertGreater(q, 2 * 8 * 20 * 40)
        self.assertLess(q, 2 * 8 * 20 * 40 + 9 * 40 * 16 * 1.01)


class GroupTests(unittest.TestCase):
    def test_rigid_cap_formula(self):
        N = pile_loads(GRID9, load_matrix([LoadCase("a", 9000, Mx=900, My=1800)]))[0]
        x2 = 6 * 1.5**2
        np.testing.assert_allclose(N, 1000 + 1800 * GRID9[:, 0] / x2 + 900 * GRID9[:, 1] / x2, rtol=1e-10)

    def test_interaction_keeps_equilibrium_and_loads_corners(self):
        soil = SoilProfile([Layer(40, "clay", cu=60)])
        W = load_matrix([LoadCase("a", 9000, 500, -700)])
        pile = pile_capacity(soil, 0.5, 20.0)
        R, move = group_response(GRID9, W, [pile] * 9)
        np.testing.assert_allclose(R @ np.column_stack([np.ones(9), GRID9]), W, rtol=1e-8, atol=1e-6)
        R, move = group_response(GRID9, load_matrix([LoadCase("a", 9000)]), [pile] * 9)
        self.assertGreater(R[0, 0], R[0, 1])                 # corner > edge > centre
        self.assertGreater(R[0, 1], R[0, 4])
        self.assertGreater(move[0, 0], 1000 / pile.stiffness)


    def test_different_lengths(self):
        soil = SoilProfile([Layer(40, "clay", cu=60)])
        long, short = pile_capacity(soil, 0.5, 24.0), pile_capacity(soil, 0.5, 16.0)
        self.assertGreater(long.stiffness, short.stiffness)
        # two long piles at +x, two short ones at -x: statics alone fixes the load of each row
        xy = np.array([[1.5, 1.0], [1.5, -1.0], [-1.5, 1.0], [-1.5, -1.0]])
        N = pile_loads(xy, load_matrix([LoadCase("a", 4000, My=900)]), [long.stiffness] * 2 + [short.stiffness] * 2)[0]
        np.testing.assert_allclose(N, [1150, 1150, 850, 850])
        # a symmetric group under pure axial load settles evenly, so the loads follow the stiffness
        piles = [long if abs(x) + abs(y) == 0 else short for x, y in GRID9]
        k = np.array([p.stiffness for p in piles])
        np.testing.assert_allclose(pile_loads(GRID9, load_matrix([LoadCase("a", 9000)]), k)[0], 9000 * k / k.sum())
        W = load_matrix([LoadCase("a", 9000, 500, -700)])
        R, _ = group_response(GRID9, W, piles)
        np.testing.assert_allclose(R @ np.column_stack([np.ones(9), GRID9]), W, rtol=1e-8, atol=1e-6)


class CapTests(unittest.TestCase):
    def test_geometry(self):
        p = cap_polygon(np.array([[-1.0, -1], [1, -1], [1, 1], [-1, 1]]), 0.5, CapRules(edge=0.15))
        self.assertAlmostEqual(polygon_area(p), 2.8**2, places=9)
        np.testing.assert_allclose(chord(p, 0, np.array([0.3, 2.0])), [2.8, 0.0])

    def test_column_punching_by_hand(self):
        # four piles fully outside the critical section, axial load only
        rules = CapRules(fc=30, column=(0.5, 0.5), cover=0.15)
        xy = np.array([[-2.0, -2], [2, -2], [2, 2], [-2, 2]])
        c = design_cap(xy, 0.5, np.full((1, 4), 1000.0), rules)
        d = c.h - 0.15
        b = 0.5 + d
        vc = min(0.33, 0.17 * 3, 0.083 * (2 + 40 * d / (4 * b))) * np.sqrt(30) * 1000
        self.assertAlmostEqual(c.ratios["column punching"], 4000 / (0.75 * vc * 4 * b * d), places=9)
        self.assertTrue(c.ok)
        thinner = design_cap(xy, 0.5, np.full((1, 4), 1000.0), CapRules(h_min=c.h - 0.05, h_max=c.h - 0.05))
        self.assertFalse(thinner.ok)                          # the chosen thickness is the smallest one
        self.assertGreater(thinner.ratios[c.governing], 1.0)

    def test_bending_by_hand(self):
        xy = np.array([[-1.5, -1.5], [1.5, -1.5], [1.5, 1.5], [-1.5, 1.5]])
        c = design_cap(xy, 0.5, np.full((1, 4), 1200.0), CapRules())
        d, width = c.h - 0.15, 3.8
        M = 2 * 1200 * (1.5 - 0.25)
        a = c.As[0] * width * 420 / (0.85 * 30 * width * 1e3)             # mm
        if c.As[0] > 0.0018 * c.h * 1e6 + 1:
            self.assertAlmostEqual(0.9 * c.As[0] * width * 420 * (d * 1e3 - a / 2) * 1e-6, M, delta=0.01 * M)
        else:
            self.assertGreater(0.9 * c.As[0] * width * 420 * (d * 1e3 - a / 2) * 1e-6, M)


class TopologyTests(unittest.TestCase):
    def test_simply_supported_plate(self):
        # thin square plate under uniform pressure: w = 0.00406 q a^4 / D (Timoshenko)
        m, side, t, E, nu = 24, 10.0, 0.1, 2e8, 0.3
        a = side / m
        n1 = (np.arange(m)[:, None] * (m + 1) + np.arange(m)).ravel()
        el = np.stack([n1, n1 + 1, n1 + m + 2, n1 + m + 1], axis=1)
        dof = (3 * el[:, :, None] + np.arange(3)).reshape(-1, 12)
        K = sp.coo_matrix((np.tile(plate_matrix(E, nu, t, a).ravel(), len(el)),
                           (np.repeat(dof, 12, 1).ravel(), np.tile(dof, (1, 12)).ravel()))).tocsc()
        F = np.zeros(K.shape[0])
        np.add.at(F, 3 * el.ravel(), a * a / 4)
        g = np.linspace(0, side, m + 1)
        X, Y = (v.ravel() for v in np.meshgrid(g, g))
        ex, ey = (X == 0) | (X == side), (Y == 0) | (Y == side)
        fixed = np.concatenate([3 * np.nonzero(ex | ey)[0], 3 * np.nonzero(ey)[0] + 1, 3 * np.nonzero(ex)[0] + 2])
        free = np.setdiff1d(np.arange(F.size), fixed)
        w = np.zeros(F.size)
        w[free] = spsolve(K[free][:, free], F[free])
        self.assertAlmostEqual(w[0::3].max() / (0.00406 * side**4 * 12 * (1 - nu**2) / (E * t**3)), 1.0, delta=0.01)

    def test_field_follows_the_load(self):
        f = optimize_field(np.array([[6000.0, 2400.0, 0.0]]), 9, 1.5, 2e5, 3.5, (0.6, 0.6))
        X, Y = np.meshgrid(f.x, f.x)
        self.assertLess(f.history[-1], 0.5 * f.history[0])
        self.assertAlmostEqual((f.rho * X).sum() / f.rho.sum(), 0.4, delta=0.2)      # eccentricity My / P = 0.4 m
        self.assertAlmostEqual((f.rho * Y).sum() / f.rho.sum(), 0.0, delta=0.02)
        xy = place_piles(f, 9, np.random.default_rng(0))
        self.assertEqual(xy.shape, (9, 2))
        self.assertGreater(xy[:, 0].mean(), 0.1)


class NSGA2Tests(unittest.TestCase):
    def test_ranking(self):
        F = np.array([[0, 3.0], [1, 1], [3, 0], [2, 2], [0, 0]])
        np.testing.assert_array_equal(nsga2.non_dominated_rank(F, np.array([0, 0, 0, 0, 1.0])), [0, 0, 0, 1, 2])

    def test_zdt1(self):
        def evaluate(x):
            g = 1 + 9 * x[1:].mean()
            return (x[0], g * (1 - np.sqrt(x[0] / g))), 0.0

        def vary(a, b, r):
            u = r.random(a.size)
            beta = np.where(u < 0.5, (2 * u) ** (1 / 16), (1 / (2 - 2 * u)) ** (1 / 16))
            u = r.random(a.size)
            d = np.where(u < 0.5, (2 * u) ** (1 / 21) - 1, 1 - (2 - 2 * u) ** (1 / 21))
            return np.clip(0.5 * ((1 + beta) * a + (1 - beta) * b) + (r.random(a.size) < 1 / a.size) * d, 0, 1)

        r = np.random.default_rng(1)
        p = nsga2.minimize(list(r.random((80, 8))), evaluate, vary, 150, r)
        self.assertLess(np.abs(p.F[:, 1] - (1 - np.sqrt(p.F[:, 0]))).max(), 0.05)
        self.assertGreater(np.ptp(p.F[:, 0]), 0.95)


class DesignTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.problem = load_project(EXAMPLES / "blocked_area.json", generations=15, population=40)
        cls.result = cls.problem.solve()

    def test_every_design_on_the_front_passes(self):
        s = self.problem.settings
        for c in self.result.front:
            self.assertTrue(c.feasible)
            d = np.hypot(*(c.layout.xy[:, None] - c.layout.xy[None]).transpose(2, 0, 1)) + 1e9 * np.eye(c.n)
            self.assertGreaterEqual(d.min(), s.spacing * c.D - 1e-5)
            self.assertLessEqual((c.service / c.allow_compression).max(), 1 + 1e-5)
            np.testing.assert_allclose(c.layout.xy / s.grid, np.round(c.layout.xy / s.grid), atol=1e-6)
            for x0, y0, x1, y1 in s.keepout:                  # closest point of the blocked rectangle
                q = np.clip(c.layout.xy, [x0, y0], [x1, y1])
                self.assertGreaterEqual(np.linalg.norm(c.layout.xy - q, axis=1).min(), c.D / 2 - 1e-6)

    def test_not_heavier_than_the_regular_grid(self):
        self.assertTrue(self.result.grid.feasible)
        self.assertLessEqual(self.result.lightest.objectives[0], self.result.grid.objectives[0] + 1e-9)

    def test_repeatable(self):
        again = load_project(EXAMPLES / "blocked_area.json", generations=15, population=40).solve()
        np.testing.assert_array_equal(again.recommended.layout.xy, self.result.recommended.layout.xy)

    def test_written_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            write(self.result, tmp)
            data = json.loads((Path(tmp) / "result.json").read_text())
            self.assertEqual(len(data["recommended"]["coordinates_m"]), self.result.recommended.n)
            self.assertEqual(len((Path(tmp) / "piles.csv").read_text().split()), self.result.recommended.n + 1)

    def test_3d_model_has_the_design_volume(self):
        c = self.result.recommended
        parts = geometry(c, self.problem, sides=200)
        self.assertAlmostEqual((volume(parts["pile"]) + volume(parts["cap"])) / c.objectives[0], 1.0, delta=0.001)
        z = np.concatenate([p[:, 2] for p, _ in parts["pile"] + parts["cap"]])
        self.assertAlmostEqual(z.min(), -c.L)
        self.assertAlmostEqual(z.max(), c.cap.h)
        with tempfile.TemporaryDirectory() as tmp:
            self.assertGreater(plot_drawing(c, self.problem, Path(tmp) / "b.png").stat().st_size, 10000)
            self.assertGreater(plot_3d(c, self.problem, Path(tmp) / "a.png").stat().st_size, 10000)
            with Image.open(animate_3d(self.result, Path(tmp) / "a.gif", frames=3, hold=2)) as gif:
                self.assertGreaterEqual(gif.n_frames, 3)
            page = write_html(c, self.problem, Path(tmp) / "a.html").read_text(encoding="utf-8")
            self.assertIn(f'"h":{round(c.cap.h, 2)}', page)
            self.assertNotIn("__DATA__", page)

    def test_stepped_lengths(self):
        r = load_project(EXAMPLES / "stepped_lengths.json", generations=12, population=40).solve()
        for c in r.front:
            self.assertIn(len(np.unique(c.lengths)), (2, 3))
            self.assertTrue(set(c.lengths) <= set(r.problem.lengths))
            self.assertLessEqual((c.service / c.allow_compression).max(), 1 + 1e-5)
            pile = np.pi * c.D**2 / 4 * c.lengths.sum()
            self.assertAlmostEqual(c.objectives[0], pile + c.cap.area * c.cap.h)
        equal = load_project(EXAMPLES / "building_column.json", generations=3, population=40, length_types=1).solve()
        self.assertTrue(all(len(np.unique(c.lengths)) == 1 for c in equal.front))

    def test_symmetry_and_collinear_rejection(self):
        soil = SoilProfile.from_csv(EXAMPLES / "soil.csv")
        p = Problem([LoadCase("a", 3000, 0, 500)], soil, settings=Settings(symmetry="y"))
        xy = p.tidy(Layout(0, 5, np.random.default_rng(3).normal(0, 1.5, (7, 2))), np.random.default_rng(0)).xy
        for x, y in xy:
            self.assertLess(np.hypot(xy[:, 0] - x, xy[:, 1] + y).min(), 1e-6)
        line = Layout(0, 20, np.array([[-1.5, 0], [0, 0], [1.5, 0.0]]))
        self.assertFalse(p.check(line).feasible)

    def test_clear_errors(self):
        soil = SoilProfile.from_csv(EXAMPLES / "soil.csv")
        with self.assertRaises(ValueError):
            Problem([LoadCase("a", -100)], soil)
        with self.assertRaises(ValueError):
            Problem([LoadCase("a", 100)], soil, settings=Settings(lengths=(80.0,)))
        with self.assertRaises(ValueError):
            Problem([LoadCase("a", 9e5)], soil, PileType(), settings=Settings(generations=1)).solve()


if __name__ == "__main__":
    unittest.main()
