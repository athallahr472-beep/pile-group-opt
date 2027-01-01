"""3D drawings of a finished design: a dimensioned figure and an interactive HTML page.

Levels follow the calculation: the underside of the cap is at ground level (z = 0), the piles
reach down to z = -L and the cap rises to z = +h.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .design import Check, Problem, Result

COLORS = {"clay": "#b9c4cf", "sand": "#d9c9a8", "cap": "#c9c7c0", "column": "#8a8984"}
Face = tuple[np.ndarray, str]


def prism(outline: np.ndarray, z0: float, z1: float, part: str, cuts: int = 1) -> list[Face]:
    """Closed prism over a counter-clockwise outline; the side faces are cut into ``cuts`` levels."""
    z = np.linspace(z0, z1, cuts + 1)
    ring = [np.column_stack([outline, np.full(len(outline), v)]) for v in z]
    faces = [(ring[0][::-1], part), (ring[-1], part)]
    for lo, hi in zip(ring[:-1], ring[1:]):
        for i in range(len(outline)):
            j = (i + 1) % len(outline)
            faces.append((np.array([lo[i], lo[j], hi[j], hi[i]]), part))
    return faces


def geometry(c: Check, problem: Problem, sides: int = 20) -> dict[str, list[Face]]:
    """Faces of the cap, the column stub and every pile."""
    t = np.linspace(0, 2 * np.pi, sides, endpoint=False)
    circle = c.D / 2 * np.column_stack([np.cos(t), np.sin(t)])
    b = np.array(problem.cap.column) / 2
    column = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * b
    return {
        "pile": [f for xy, v in zip(c.layout.xy, c.lengths)
                 for f in prism(xy + circle, -v, 0.0, f"L{v:g}", max(1, round(v / 2)))],
        "cap": prism(c.cap.polygon, 0.0, c.cap.h, "cap"),
        "column": prism(column, c.cap.h, c.cap.h + 1.2, "column"),
    }


def volume(faces: list[Face]) -> float:
    """Volume enclosed by outward-facing planar faces (divergence theorem)."""
    return sum(float(np.linalg.det(np.array([p[0], p[i], p[i + 1]]))) / 6 for p, _ in faces for i in range(1, len(p) - 1))


def _shade(points: np.ndarray, color: str, light=np.array([0.45, -0.75, 0.5])) -> tuple[float, float, float]:
    from matplotlib.colors import to_rgb
    n = np.cross(points[1] - points[0], points[2] - points[1])
    k = 0.72 + 0.28 * max(float(n @ light) / (np.linalg.norm(n) * np.linalg.norm(light) + 1e-12), -0.4)
    return tuple(np.clip(np.array(to_rgb(color)) * k, 0, 1))


def _scene(ax, c: Check, problem: Problem, shade: dict[float, str], near: bool, w: float, z0: float, z1: float,
           azim: float = -58.0, label: str = "L") -> None:
    """Draw the foundation in a box of half-width ``w`` between levels ``z0`` and ``z1``.

    The soil stands on the two back walls, so ``azim`` must stay between -90 and 0 degrees.
    """
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    from .plotting import BLUE, INK, ORANGE

    colors = {**COLORS, **{f"L{v:g}": color for v, color in shade.items()}}
    parts = geometry(c, problem)

    def add(faces, **kw):
        ax.add_collection3d(Poly3DCollection([p for p, _ in faces], facecolors=[_shade(p, colors[k]) for p, k in faces], **kw))

    def dimension(at, z, text, color):
        ax.plot([at[0]] * 2, [at[1]] * 2, z, color=color, lw=1.6, marker="_", ms=9, mew=1.6, zorder=20, clip_on=False)
        ax.text(at[0], at[1], sum(z) / 2, f"  {text}", color=color, fontsize=11, ha="left", va="center", zorder=21)

    top = 0.0
    for layer in problem.soil.layers:
        lo, hi = max(-(top + layer.thickness), z0), -top
        top += layer.thickness
        if hi <= z0:
            break
        walls = [np.array([[-w, w, lo], [w, w, lo], [w, w, hi], [-w, w, hi]]),
                 np.array([[-w, -w, lo], [-w, w, lo], [-w, w, hi], [-w, -w, hi]])]
        ax.add_collection3d(Poly3DCollection(walls, facecolors=COLORS[layer.kind], edgecolors="white", lw=0.8, alpha=0.5, zorder=0))
        if not near and hi - lo > 1.5:
            ax.text(-w, -w, (lo + hi) / 2, f"{layer.kind}, N = {layer.N:g} ", fontsize=8.5, ha="right", va="center", color=INK)
    for box in problem.settings.keepout:                      # no piles here at any depth
        x0, y0, x1, y1 = np.clip(box, -w, w)
        if x1 > x0 and y1 > y0:
            outline = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
            faces = [p for p, _ in prism(outline, z0, 0.0, "cap")]
            ax.add_collection3d(Poly3DCollection(faces, facecolors=ORANGE, edgecolors=ORANGE, lw=0.8, alpha=0.16, zorder=1))
    if near:                                                  # short pile heads only
        t = np.linspace(0, 2 * np.pi, 28, endpoint=False)
        circle = c.D / 2 * np.column_stack([np.cos(t), np.sin(t)])
        parts["pile"] = [f for xy, v in zip(c.layout.xy, c.lengths) for f in prism(xy + circle, max(z0, -v), 0.0, f"L{v:g}")]
    add(parts["pile"], zorder=2)
    add(parts["cap"], edgecolors=INK, lw=0.9, alpha=0.62 if near else 0.9, zorder=5)
    add(parts["column"], edgecolors=INK, lw=0.7, zorder=8)
    a = np.radians(azim)
    right = np.array([-np.sin(a), np.cos(a)])                 # on the screen
    at = c.cap.polygon[np.argmax(c.cap.polygon @ right)] + (0.15 if near else 0.5) * right
    dimension(at, [0, c.cap.h], f"h = {c.cap.h:.2f} m", INK)
    if not near:
        dimension(at, [0, -c.L], f"{label} = {c.L:g} m", BLUE)
    ax.computed_zorder = False                                # soil behind, then piles, cap and column
    ax.patch.set_visible(False)
    ax.view_init(elev=20 if near else 16, azim=azim)
    ax.set_proj_type("ortho")
    ax.set(xlim=(-w, w), ylim=(-w, w), zlim=(z0, z1))
    ax.set_box_aspect((2 * w, 2 * w, z1 - z0), zoom=1.2)
    ax.set_axis_off()
    for artist in ax.collections:
        artist.set_clip_on(False)


def _boxes(checks: list[Check], problem: Problem) -> list[tuple[bool, float, float, float]]:
    """Arguments near, w, z0, z1 of the whole view and the close view that fit every given design."""
    half = max(np.abs(c.cap.polygon).max() for c in checks)
    L, D, h = (max(f(c) for c in checks) for f in (lambda c: c.L, lambda c: c.D, lambda c: c.cap.h))
    return [(False, max(1.5 * half, 0.16 * L), -min(problem.soil.depth, L + 4 * D), h + 1.2),
            (True, 1.25 * half, -max(2.5, 4 * D), h + 1.2)]


def plot_3d(c: Check, problem: Problem, path: str | Path) -> Path:
    """True-scale view of the whole foundation beside a close view of the cap, with dimensions."""
    from .plotting import _save, length_colors, plt

    shade = length_colors(c)
    fig = plt.figure(figsize=(11, 7.2))
    views = [fig.add_axes([0.0, 0.0, 0.46, 0.92], projection="3d"), fig.add_axes([0.45, 0.04, 0.55, 0.84], projection="3d")]
    for ax, box in zip(views, _boxes([c], problem)):
        _scene(ax, c, problem, shade, *box, label="max L" if len(shade) > 1 else "L")
    fig.text(0.23, 0.95, "Whole foundation, true scale", ha="center", fontsize=12)
    fig.text(0.72, 0.95, f"Pile cap: {c.n} piles, D = {c.D:g} m", ha="center", fontsize=12)
    fig.text(0.72, 0.905, f"thickness set by {c.cap.governing}", ha="center", fontsize=9.5, color="#5c5b57")
    if len(shade) > 1:
        for i, (v, color) in enumerate(shade.items()):
            fig.text(0.72, 0.075 - 0.028 * i, f"L = {v:g} m, {np.sum(c.lengths == v)} piles", color=color, ha="center", fontsize=11)
    return _save(fig, path)


def animate_3d(result: Result, path: str | Path, frames: int = 42, hold: int = 20) -> Path:
    """GIF of the search in 3D: whole foundation, cap and front, with a slowly swinging view."""
    from .plotting import front_panel, length_colors, plt, save_gif, snapshots

    p, shots = result.problem, snapshots(result, frames)
    checks = [c for *_, c in shots]
    shade, boxes, total = length_colors(*checks), _boxes(checks, p), len(shots) + hold
    fig = plt.figure(figsize=(12, 5.2))
    views = [fig.add_axes([0.03, 0.0, 0.27, 0.9], projection="3d"), fig.add_axes([0.28, 0.0, 0.37, 0.84], projection="3d")]
    front = front_panel(fig.add_axes([0.71, 0.14, 0.27, 0.72]), result, shots)
    title = [fig.text(0.47, 0.935, "", ha="center", fontsize=12), fig.text(0.47, 0.885, "", ha="center", fontsize=10.5)]

    def draw(i):
        g, F, c = shots[min(i, len(shots) - 1)]
        azim = -50 - 25 * np.cos(2 * np.pi * i / total)        # starts and ends at the same angle, so the GIF loops
        for ax, box in zip(views, boxes):
            ax.clear()
            _scene(ax, c, p, shade, *box, azim=azim, label="max L" if np.ptp(c.lengths) else "L")
        title[0].set_text(f"{c.n} piles, D = {c.D:g} m, L = {c.length_text} m")
        title[1].set_text(f"cap {c.cap.h:.2f} m thick, concrete {c.objectives[0]:.1f} m$^3$")
        front(g, F, c)

    return save_gif(fig, draw, total, path, dpi=80)


_PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Pile foundation in 3D</title>
<style>
html,body{margin:0;height:100%;background:#fafaf8;color:#2b2b29;font:14px system-ui,sans-serif;overflow:hidden}
canvas{display:block;width:100vw;height:100vh;cursor:grab;touch-action:none}
#i,#b{position:fixed;background:#fffffff0;border:1px solid #dddcd6;border-radius:8px;padding:10px 14px}
#i{left:12px;top:12px;line-height:1.55}#b{left:12px;bottom:12px;display:flex;gap:14px;flex-wrap:wrap;align-items:center}
button{font:inherit;padding:4px 10px;border:1px solid #c5c4bd;border-radius:6px;background:#fff;cursor:pointer}
</style></head><body><canvas id="c"></canvas><div id="i"></div>
<div id="b"><button id="all">Whole foundation</button><button id="cap">Pile cap</button>
<label><input type="checkbox" id="soil" checked> soil</label><label><input type="checkbox" id="see" checked> see-through cap</label>
<span>drag to turn, scroll to zoom</span></div>
<script>
const M=__DATA__;
const cv=document.getElementById('c'),g=cv.getContext('2d'),$=i=>document.getElementById(i);
$('i').textContent='';M.info.forEach(t=>{const d=document.createElement('div');d.textContent=t;$('i').append(d)});
let az=-1.0,el=.3,zoom=1,mid=0,W,H;
function view(k){if(k){zoom=.72*Math.min(innerWidth,innerHeight)/(3*M.half);mid=M.h/2-.3}
 else{zoom=.74*innerHeight/(M.L+M.h+1.2);mid=(M.h+1.2-M.L)/2-.05*M.L}draw()}
function pt(p){const c=Math.cos(az),s=Math.sin(az),x=-p[0]*s+p[1]*c,d=p[0]*c+p[1]*s,z=p[2]-mid;
 return[W/2+zoom*x,H/2-zoom*(z*Math.cos(el)-d*Math.sin(el)),d*Math.cos(el)+z*Math.sin(el)]}
function poly(q,f,s,a){g.globalAlpha=a;g.beginPath();q.forEach((p,i)=>i?g.lineTo(p[0],p[1]):g.moveTo(p[0],p[1]));g.closePath();g.fillStyle=f;g.fill();
 g.strokeStyle=s||f;g.lineWidth=s?1:.6;g.stroke();g.globalAlpha=1}
function shade(h,k){const n=parseInt(h.slice(1),16);return'rgb('+[n>>16,n>>8&255,n&255].map(v=>Math.round(Math.min(255,v*k))).join()+')'}
function solid(list,a,edge){const o=[];for(const[f,k]of list){const q=f.map(pt);let A=0;for(let i=0;i<q.length;i++){const r=q[(i+1)%q.length];A+=q[i][0]*r[1]-r[0]*q[i][1]}
  if(A>=0)continue;const u=[0,1,2].map(i=>f[1][i]-f[0][i]),v=[0,1,2].map(i=>f[2][i]-f[1][i]);
  const n=[u[1]*v[2]-u[2]*v[1],u[2]*v[0]-u[0]*v[2],u[0]*v[1]-u[1]*v[0]],l=Math.hypot(...n)||1;
  const t=az+.6,b=(n[0]*Math.cos(t)*.8+n[1]*Math.sin(t)*.8+n[2]*.6)/l;
  o.push([q.reduce((s,p)=>s+p[2],0)/q.length,q,shade(M.colors[k],.7+.35*Math.max(b,-.4))])}
 o.sort((x,y)=>x[0]-y[0]);for(const[,q,c]of o)poly(q,c,edge,a)}
function dim(a,b,t,c){const p=pt(a),q=pt(b);g.strokeStyle=g.fillStyle=c;g.lineWidth=2;g.beginPath();g.moveTo(p[0],p[1]);g.lineTo(q[0],q[1]);
 for(const r of[p,q]){g.moveTo(r[0]-6,r[1]);g.lineTo(r[0]+6,r[1])}g.stroke();g.font='600 15px system-ui,sans-serif';g.fillText(t,(p[0]+q[0])/2+12,(p[1]+q[1])/2+5)}
function draw(){const r=devicePixelRatio||1;W=innerWidth;H=innerHeight;cv.width=W*r;cv.height=H*r;g.setTransform(r,0,0,r,0,0);
 if($('soil').checked){const w=M.wall,sx=Math.cos(az)>0?-w:w,sy=Math.sin(az)>0?-w:w;
  for(const[k,a,b,t]of M.soil){poly([[sx,-w,a],[sx,w,a],[sx,w,b],[sx,-w,b]].map(pt),M.colors[k],'#fff',.55);poly([[-w,sy,a],[w,sy,a],[w,sy,b],[-w,sy,b]].map(pt),M.colors[k],'#fff',.55);
   const e=[[sx,-sy],[-sx,sy]].map(p=>pt([p[0],p[1],(a+b)/2])).sort((m,n)=>m[0]-n[0])[0];g.fillStyle='#2b2b29';g.font='12px system-ui,sans-serif';g.textAlign='right';g.fillText(t,e[0]-8,e[1]+4);g.textAlign='left'}}
 const cap=()=>{solid(M.cap,$('see').checked?.6:1,'#2b2b29')},pile=()=>solid(M.pile,1);
 if(el<0){solid(M.column,1,'#2b2b29');cap();pile()}else{pile();cap();solid(M.column,1,'#2b2b29')}
 const rx=-Math.sin(az),ry=Math.cos(az),m=Math.max(...M.outline.map(p=>p[0]*rx+p[1]*ry))+.4,x=m*rx,y=m*ry;
 dim([x,y,0],[x,y,-M.L],(M.toes.length?'longest ':'')+'L = '+M.L+' m','#2a78d6');
 g.font='600 12px system-ui,sans-serif';g.textAlign='center';for(const[a,b,v,c]of M.toes){const q=pt([a,b,-v]);g.fillStyle=c;g.fillText(v+' m',q[0],q[1]+20)}g.textAlign='left';dim([x,y,0],[x,y,M.h],'h = '+M.h.toFixed(2)+' m','#2b2b29')}
let last=null;cv.onpointerdown=e=>{last=[e.clientX,e.clientY];cv.setPointerCapture(e.pointerId)};cv.onpointerup=()=>last=null;
cv.onpointermove=e=>{if(!last)return;az-=(e.clientX-last[0])*.008;el=Math.max(-1.5,Math.min(1.5,el+(e.clientY-last[1])*.008));last=[e.clientX,e.clientY];draw()};
cv.addEventListener('wheel',e=>{e.preventDefault();zoom*=Math.exp(-e.deltaY*.001);draw()},{passive:false});
$('all').onclick=()=>view(0);$('cap').onclick=()=>view(1);$('soil').onchange=$('see').onchange=draw;onresize=draw;view(0);
</script></body></html>
"""


def write_html(c: Check, problem: Problem, path: str | Path) -> Path:
    """Self-contained page (no internet needed) that shows the foundation and can be turned."""
    parts = geometry(c, problem, sides=16)
    from .plotting import length_colors
    shade = length_colors(c)
    half = float(np.abs(c.cap.polygon).max())
    soil, top = [], 0.0
    for layer in problem.soil.layers:
        soil.append([layer.kind, -(top + layer.thickness), -top, f"{layer.kind}, N = {layer.N:g}"])
        top += layer.thickness
    data = {
        **{k: [[np.round(p, 3).tolist(), part] for p, part in faces] for k, faces in parts.items()},
        "outline": c.cap.polygon.round(3).tolist(), "colors": {**COLORS, **{f"L{v:g}": color for v, color in shade.items()}},
        "toes": [[*xy.round(3).tolist(), v, shade[v]] for v in shade
                 for xy in [c.layout.xy[c.lengths == v][0]]] if len(shade) > 1 else [],
        "soil": soil,
        "L": round(float(c.L), 2), "h": round(c.cap.h, 2), "half": half, "wall": max(1.5 * half, 0.16 * float(c.L)),
        "info": [f"{c.n} piles, D = {c.D:g} m, L = {c.length_text} m", f"Cap thickness {c.cap.h:.2f} m, set by {c.cap.governing}",
                 f"Concrete {c.objectives[0]:.1f} m³, settlement {1000 * c.settlement:.0f} mm"],
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_PAGE.replace("__DATA__", json.dumps(data, separators=(",", ":")).replace("</", "<\\/")), encoding="utf-8")
    return path
