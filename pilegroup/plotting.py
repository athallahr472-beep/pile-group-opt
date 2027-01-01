"""Figures and animation."""
from __future__ import annotations

import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import font_manager as fm
from matplotlib.patches import Circle, Polygon, Rectangle
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


def _configure_fonts() -> str:
    """Register and activate Latin Modern Math (with LaTeX-style fallbacks)."""
    candidates: list[Path] = []
    local_appdata = os.environ.get("LOCALAPPDATA")
    if local_appdata:
        candidates.append(Path(local_appdata) / "Microsoft" / "Windows" / "Fonts" / "latinmodern-math.otf")
    candidates.extend([
        Path(r"C:\Windows\Fonts\latinmodern-math.otf"),
        Path("/usr/share/fonts/opentype/lm/latinmodern-math.otf"),
        Path("/usr/local/share/fonts/latinmodern-math.otf"),
        Path.home() / "Library" / "Fonts" / "latinmodern-math.otf",
    ])

    selected_name: str | None = None
    for path in candidates:
        if path.is_file():
            try:
                fm.fontManager.addfont(str(path))
                selected_name = fm.FontProperties(fname=str(path)).get_name()
                break
            except Exception:
                pass

    installed = {f.name for f in fm.fontManager.ttflist}
    order = ["Latin Modern Math", "Latin Modern Roman", "cmr10", "DejaVu Serif"]
    if selected_name and selected_name not in order:
        order.insert(0, selected_name)
    family = [name for name in order if name in installed] or ["DejaVu Serif"]

    plt.rcParams.update({
        "font.family": family,
        "mathtext.fontset": "cm",
        "axes.unicode_minus": False,
        "axes.formatter.use_mathtext": True,
        "font.size": 10,
    })
    return family[0]


ACTIVE_FONT = _configure_fonts()

from .design import Check, Result  # noqa: E402
from .soil import PileType, SoilProfile, pile_capacity  # noqa: E402

BLUE, ORANGE, GREY, INK = "#2a78d6", "#eb6834", "#8a8984", "#2b2b29"
LOAD = matplotlib.colormaps["Blues"]


def _save(fig, path: str | Path, dpi: int = 170) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def _clean(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(color="#e4e3df", lw=0.6)
    ax.set_axisbelow(True)


def draw_plan(ax, xy, D, polygon, column, values=None, limit=1.0, keepout=(), half=None, colors=None):
    """Cap outline, column and piles; ``values`` (share of capacity) set the pile colour and label."""
    ax.add_patch(Polygon(polygon, fc="#f3f2ee", ec=INK, lw=1.2))
    for b in keepout:
        ax.add_patch(Rectangle(b[:2], b[2] - b[0], b[3] - b[1], fc="none", ec=ORANGE, hatch="///", lw=1.0))
    ax.add_patch(Rectangle((-column[0] / 2, -column[1] / 2), *column, fc="none", ec=INK, lw=1.2, ls="--", zorder=4))
    for i, (x, y) in enumerate(xy):
        v = None if values is None else values[i]
        ax.add_patch(Circle((x, y), D / 2, fc=(colors[i] if colors else BLUE) if v is None else LOAD(0.08 + 0.85 * min(max(v, 0), limit)), ec=INK, lw=0.8))
        if v is not None:
            ax.text(x, y, f"{100 * v:.0f}", ha="center", va="center", fontsize=7.5, zorder=5,
                    color="white" if v > 0.55 else INK)
    half = half or np.abs(polygon).max() * 1.08
    ax.set(xlim=(-half, half), ylim=(-half, half), aspect="equal", xlabel="$x$ (m)", ylabel="$y$ (m)")
    ax.spines[["top", "right"]].set_visible(False)


def plot_soil(soil: SoilProfile, diameters, lengths, pile: PileType, path) -> Path:
    fig, ax = plt.subplots(1, 3, figsize=(10, 4.6), sharey=True, gridspec_kw={"width_ratios": [0.7, 1, 1.5], "wspace": 0.12})
    top = 0.0
    for layer in soil.layers:
        base = top + layer.thickness
        ax[0].add_patch(Rectangle((0, top), 1, layer.thickness, fc="#d9c9a8" if layer.kind == "sand" else "#b9c4cf", ec=INK, lw=0.8))
        ax[0].text(0.5, (top + base) / 2, layer.kind, ha="center", va="center")
        ax[1].plot([layer.N, layer.N], [top, base], color=BLUE, lw=2)
        top = base
    if soil.water_table < soil.depth:
        ax[0].axhline(soil.water_table, color=BLUE, lw=1.5, ls="--")
        ax[0].text(0.03, soil.water_table - 0.2, "water", color=BLUE, fontsize=8)
    ax[0].set(xlim=(0, 1), xticks=[], ylim=(soil.depth, 0), ylabel="depth (m)", title="Soil")
    ax[1].set(xlabel="$N$ (blows / 300 mm)", title="SPT", xlim=(0, None))
    shades = matplotlib.colormaps["Blues"](np.linspace(0.35, 0.95, len(diameters)))
    for D, c in zip(diameters, shades):
        q = [pile_capacity(soil, D, L, pile).allow_compression for L in lengths]
        ax[2].plot(q, lengths, color=c, lw=2)
        ax[2].annotate(f"{D:g} m", (q[-1], lengths[-1]), xytext=(0, -10), textcoords="offset points", ha="center", fontsize=8)
    ax[2].set(xlabel="allowable load per pile (kN)", title="Capacity by toe depth and diameter", xlim=(0, None))
    for a in ax[1:]:
        _clean(a)
    return _save(fig, path)


def plot_field(result: Result, path) -> Path:
    f, p = result.field, result.problem
    from .topology import place_piles
    n = result.recommended.n
    xy = place_piles(f, n, np.random.default_rng(0))
    fig, ax = plt.subplots(1, 2, figsize=(9.2, 3.9), gridspec_kw={"wspace": 0.3})
    e = [f.x[0], f.x[-1]] * 2
    im = ax[0].imshow(f.rho, origin="lower", extent=e, cmap="Blues", vmin=0, vmax=1, interpolation="bilinear")
    ax[0].plot(*xy.T, "o", ms=7, mfc="none", mec=ORANGE, mew=1.6)
    fig.colorbar(im, ax=ax[0], label="pile density", shrink=0.9)
    b = np.array(p.cap.column) / 2
    ax[0].add_patch(Rectangle(-b, *(2 * b), fc="none", ec="white", lw=1.2, ls="--"))
    ax[0].set(xlabel="$x$ (m)", ylabel="$y$ (m)", title="Density and first positions")
    ax[1].plot(f.history, color=BLUE, lw=2)
    ax[1].set(xlabel="iteration", ylabel="compliance / start", title="Convergence", ylim=(0, None))
    _clean(ax[1])
    return _save(fig, path)


def plot_pareto(result: Result, path) -> Path:
    F = np.array([c.objectives for c in result.front])
    fig, ax = plt.subplots(1, 2, figsize=(10, 4), gridspec_kw={"wspace": 0.28})
    for a, k, name in ((ax[0], 2, "peak / mean pile utilization"), (ax[1], 1, "load path length (m)")):
        a.scatter(F[:, 0], F[:, k], s=26, color=BLUE, alpha=0.55, lw=0, label="optimized layouts")
        if result.grid:
            a.plot(result.grid.objectives[0], result.grid.objectives[k], "s", ms=9, color=GREY, mec="white", label="best regular grid")
        r = result.recommended.objectives
        a.plot(r[0], r[k], "*", ms=17, color=ORANGE, mec="white", label="recommended")
        a.set(xlabel="concrete volume (m$^3$)", ylabel=name)
        _clean(a)
    ax[0].legend(frameon=False, fontsize=8.5)
    return _save(fig, path)


def length_colors(*checks: Check) -> dict[float, str]:
    """One blue for each pile length in the given designs, darker for longer piles."""
    values = np.unique(np.concatenate([c.lengths for c in checks]))
    steps = [0.72] if len(values) == 1 else np.linspace(0.52, 0.95, len(values))
    return {float(v): matplotlib.colors.to_hex(LOAD(s)) for v, s in zip(values, steps)}


def _title(c: Check) -> str:
    v, path, peak = c.objectives
    return f"{c.n} piles, D = {c.D:g} m, L = {c.length_text} m\n{v:.1f} m$^3$, peak/mean {peak:.2f}"


def plot_plans(checks: list[tuple[str, Check]], result: Result, path) -> Path:
    """Plans side by side; numbers are the largest share of the allowable load (%)."""
    p = result.problem
    half = max(np.abs(c.cap.polygon).max() for _, c in checks) * 1.08
    fig, axes = plt.subplots(1, len(checks), figsize=(4.1 * len(checks), 4.3), squeeze=False, sharey=True)
    for a, (name, c) in zip(axes[0], checks):
        draw_plan(a, c.layout.xy, c.D, c.cap.polygon, p.cap.column, c.utilization, keepout=p.settings.keepout, half=half)
        a.set_title(f"{name}\n{_title(c)}", fontsize=9.5, linespacing=1.35)
    for a in axes[0][1:]:
        a.set_ylabel("")
    return _save(fig, path)


def alternatives(result: Result, k: int = 4) -> list[Check]:
    """k designs spread over the front, the lightest first (farthest-point selection)."""
    F = np.array([c.objectives for c in result.front])
    G = (F - F.min(axis=0)) / np.maximum(np.ptp(F, axis=0), 1e-12)
    pick = [int(F[:, 0].argmin())]
    while len(pick) < min(k, len(F)):
        pick.append(int(np.linalg.norm(G[:, None] - G[pick], axis=2).min(axis=1).argmax()))
    return [result.front[i] for i in sorted(pick, key=lambda i: F[i, 0])]


def snapshots(result: Result, frames: int = 45) -> list[tuple[int, np.ndarray, Check]]:
    """Generation, front and recommended design at selected moments of the search, dense at the start."""
    H = result.history
    idx = np.unique(np.concatenate([[0], np.geomspace(1, len(H), frames).astype(int) - 1]))
    return [(H[i][0], H[i][1], result.problem.check(H[i][2])) for i in idx]


def front_panel(ax, result: Result, shots):
    """Return a function that draws the front of one snapshot with axes fixed for all of them."""
    F = np.concatenate([f for _, f, _ in shots])[:, [0, 2]]
    marks = [c.objectives[::2] for *_, c in shots] + ([result.grid.objectives[::2]] if result.grid else [])
    lo = np.minimum(F.min(axis=0), np.min(marks, axis=0))
    hi = np.maximum(np.percentile(F, 98, axis=0), np.max(marks, axis=0))
    pad = 0.06 * (hi - lo)

    def draw(g, F, c):
        ax.clear()
        if result.grid:
            ax.plot(result.grid.objectives[0], result.grid.objectives[2], "s", ms=9, color=GREY, mec="white", label="best regular grid")
        ax.scatter(F[:, 0], F[:, 2], s=24, color=BLUE, alpha=0.55, lw=0, label="optimized layouts")
        ax.plot(c.objectives[0], c.objectives[2], "*", ms=16, color=ORANGE, mec="white", label="recommended")
        ax.set(xlabel="concrete volume (m$^3$)", ylabel="peak / mean pile utilization", title=f"generation {g}",
               xlim=(lo[0] - pad[0], hi[0] + pad[0]), ylim=(lo[1] - pad[1], hi[1] + pad[1]))
        ax.legend(frameon=False, fontsize=8, loc="upper right")
        _clean(ax)

    return draw


def save_gif(fig, draw, frames: int, path, fps: int = 7, dpi: int = 85) -> Path:
    """Render the frames and save them with one shared palette, so colours do not flicker."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.set_dpi(dpi)
    images = []
    for i in range(frames):
        draw(i)
        fig.canvas.draw()
        images.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()))
    plt.close(fig)
    w, h = images[0].size
    sample = Image.new("RGB", (w, 4 * h + 40))
    for k in range(4):
        sample.paste(images[k * (frames - 1) // 3], (0, k * h))
    sample.paste(ORANGE, (0, 4 * h, w, 4 * h + 40))           # small marks keep their own colour
    palette = sample.quantize(255, method=Image.Quantize.MEDIANCUT)
    images = [im.quantize(palette=palette, dither=Image.Dither.NONE) for im in images]
    images[0].save(path, save_all=True, append_images=images[1:], duration=round(1000 / fps), loop=0, optimize=False)
    return path


def animate(result: Result, path, frames: int = 45) -> Path:
    """Recommended layout in plan and the front during the search."""
    p, shots = result.problem, snapshots(result, frames)
    half = max(np.abs(c.cap.polygon).max() for *_, c in shots) * 1.08
    fig, ax = plt.subplots(1, 2, figsize=(9, 4.3), gridspec_kw={"wspace": 0.28})
    front = front_panel(ax[1], result, shots)

    def draw(i):
        g, F, c = shots[min(i, len(shots) - 1)]
        ax[0].clear()
        draw_plan(ax[0], c.layout.xy, c.D, c.cap.polygon, p.cap.column, c.utilization, keepout=p.settings.keepout, half=half)
        ax[0].set_title(_title(c), fontsize=10)
        front(g, F, c)

    return save_gif(fig, draw, len(shots) + 12, path)


def plot_drawing(c: Check, problem, path) -> Path:
    """Dimensioned 2D drawing: plan with pile coordinates, and elevation with pile length and cap thickness."""
    p, D, h, L, shade = c.cap.polygon, c.D, c.cap.h, c.L, length_colors(c)
    varied = len(shade) > 1
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.5, 7), gridspec_kw={"width_ratios": [1.25, 1], "wspace": 0.3})

    def dim(ax, p0, p1, text, xytext, **kw):
        ax.annotate("", p0, p1, arrowprops={"arrowstyle": "<->", "color": INK, "lw": 1, "shrinkA": 0, "shrinkB": 0})
        ax.text(*xytext, text, color=INK, fontsize=9.5, **kw)

    draw_plan(a, c.layout.xy, D, p, problem.cap.column, keepout=problem.settings.keepout,
              colors=[shade[float(v)] for v in c.lengths])
    lo, hi = p.min(axis=0), p.max(axis=0)
    size, half = hi - lo, np.abs(p).max()
    off = 0.14 * half
    for i, (x, y) in enumerate(c.layout.xy):
        a.text(x, y, str(i + 1), ha="center", va="center", color="white", fontsize=9, zorder=6)
        a.text(x, y - D / 2 - 0.03 * half, f"({x:.2f}, {y:.2f})" + (f"\nL = {c.lengths[i]:g} m" if varied else ""), ha="center", va="top", fontsize=7.5, zorder=6,
               bbox={"fc": "white", "ec": "none", "alpha": 0.8, "pad": 0.6})
    dim(a, (lo[0], hi[1] + off), (hi[0], hi[1] + off), f"{size[0]:.2f} m", (lo[0] + size[0] / 2, hi[1] + 1.2 * off), ha="center", va="bottom")
    dim(a, (hi[0] + off, lo[1]), (hi[0] + off, hi[1]), f"{size[1]:.2f} m", (hi[0] + 1.25 * off, lo[1] + size[1] / 2), va="center", rotation=90)
    a.set(xlim=(-1.1 * half, 1.5 * half), ylim=(-1.1 * half, 1.5 * half), title=f"Plan: {c.n} piles, D = {D:g} m")

    w, bottom, top = 1.9 * half, -min(problem.soil.depth, L + 4 * D), 0.0
    for layer in problem.soil.layers:
        base = max(-(top + layer.thickness), bottom)
        if -top <= bottom:
            break
        b.axhspan(base, -top, color="#d9c9a8" if layer.kind == "sand" else "#b9c4cf", alpha=0.55, lw=0)
        b.text(-w * 0.97, (base - top) / 2, f"{layer.kind}\nN = {layer.N:g}", fontsize=8.5, va="center")
        top += layer.thickness
    if problem.soil.water_table < -bottom:
        b.axhline(-problem.soil.water_table, xmin=0.16, color=BLUE, lw=1.1, ls="--")
    for i in np.argsort(-c.layout.xy[:, 1]):                  # far piles first
        x, v = c.layout.xy[i, 0], float(c.lengths[i])
        b.add_patch(Rectangle((x - D / 2, -v), D, v, fc=shade[v], ec="white", lw=0.7))
    if varied:
        for v, color in shade.items():
            b.plot([], [], "s", ms=9, color=color, label=f"L = {v:g} m, {np.sum(c.lengths == v)} piles")
        b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=len(shade), frameon=False, fontsize=9, handletextpad=0.2)
    b.add_patch(Rectangle((lo[0], 0), size[0], h, fc="#c9c7c0", ec=INK, lw=1.1))
    b.add_patch(Rectangle((-problem.cap.column[0] / 2, h), problem.cap.column[0], 1.2, fc=GREY, ec=INK, lw=0.8))
    x = hi[0] + 0.25 * half
    dim(b, (x, -L), (x, 0), (f"longest L = {L:g} m" if varied else f"L = {L:g} m"), (x + 0.07 * half, -L / 2), va="center", rotation=90)
    b.plot([hi[0], x], [h, h], color=INK, lw=0.7)
    b.plot([hi[0], x], [0, 0], color=INK, lw=0.7)
    b.text(x + 0.07 * half, h / 2, f"h = {h:.2f} m", fontsize=9.5, va="center")
    b.set(xlim=(-w, w), ylim=(bottom, h + 1.8), xlabel="$x$ (m)", ylabel="level (m)", title="Elevation seen along $y$ (width not to scale)")
    b.spines[["top", "right"]].set_visible(False)
    return _save(fig, path)
