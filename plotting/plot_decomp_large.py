"""Large-N comparison of slab / pencil / cube (N = 400, 600). Plain Python, writes SVG.

    python3 plotting/plot_decomp_large.py

Reads  results/mpi_large_node.csv, mpi_large_2n.csv, mpi_large_2n_ranks_*.csv
Writes plots/decomp_large_node.svg  (one node, P = 8, 12, 24)
       plots/decomp_large_2n.svg    (two nodes, P = 24, 48: Mlup/s and communication share)
Bars: mean of the repetitions, thin line = min..max.
"""
import csv
import glob
import os
import re
from collections import defaultdict

from plot_decomp_scaling import COLOR, RESULTS, panel, series, svg, text, write


def perf(name):
    d = defaultdict(list)
    with open(os.path.join(RESULTS, name)) as fh:
        for row in csv.DictReader(fh):
            d[(int(row["N"]), int(row["ranks"]), row["impl"].split("-")[1])].append(float(row["mlups"]))
    return d


def comm_share():
    """{(N, P, kind): comm / (compute + comm)} from the per-rank files (first repetition)."""
    out = {}
    for f in glob.glob(os.path.join(RESULTS, "mpi_large_2n_ranks_*.csv")):
        kind, P, N = re.search(r"ranks_(\w+?)_P(\d+)_N(\d+)", f).groups()
        rows = list(csv.DictReader(open(f)))
        c = sum(float(r["compute_s"]) for r in rows) / len(rows)
        m = sum(float(r["comm_s"]) for r in rows) / len(rows)
        out[(int(N), int(P), kind)] = 100 * m / (c + m)
    return out


DIMS = {8: ("8×1×1", "4×2×1", "2×2×2"), 12: ("12×1×1", "4×3×1", "3×2×2"),
        24: ("24×1×1", "6×4×1", "4×3×2"), 48: ("48×1×1", "8×6×1", "4×4×3")}


def bars(s, x0, y0, w, h, groups, value, top, step, ylabel, title, fmt="{:.0f}"):
    """Grouped bar panel. groups = [(label, (N, P))], one bar per layout; the process grid is written under each bar."""
    s.append(f"<rect x='{x0}' y='{y0}' width='{w}' height='{h}' fill='none' stroke='#888'/>")
    v = 0.0
    while v <= top + 1e-9:
        yy = y0 + h - v / top * h
        s.append(f"<line x1='{x0}' y1='{yy:.1f}' x2='{x0 + w}' y2='{yy:.1f}' stroke='#e5e5e5'/>")
        s.append(text(x0 - 8, yy + 4, f"{v:g}", 11, anchor="end", fill="#555"))
        v += step
    s.append(text(0, 0, ylabel, 12, extra=f"transform='translate({x0 - 56},{y0 + h / 2}) rotate(-90)'"))
    s.append(text(x0 + w / 2, y0 - 14, title, 14, weight="bold"))
    gw = w / len(groups)
    for g, (label, key) in enumerate(groups):
        s.append(text(x0 + gw * (g + 0.5), y0 + h + 22, label, 12))
        for j, kind in enumerate(COLOR):          # process grid of each layout, one line each
            s.append(text(x0 + gw * (g + 0.5), y0 + h + 38 + 13 * j, f"{kind} {DIMS[key[1]][j]}", 10, fill=COLOR[kind]))
        for j, kind in enumerate(COLOR):
            bw = gw * 0.22
            bx = x0 + gw * g + gw * 0.12 + j * gw * 0.26
            val = value(key + (kind,))
            if val is None:
                continue
            m, lo, hi = val
            bh = m / top * h
            s.append(f"<rect x='{bx:.1f}' y='{y0 + h - bh:.1f}' width='{bw:.1f}' height='{bh:.1f}' fill='{COLOR[kind]}'/>")
            if hi > lo:
                s.append(f"<line x1='{bx + bw / 2:.1f}' y1='{y0 + h - lo / top * h:.1f}' x2='{bx + bw / 2:.1f}' "
                         f"y2='{y0 + h - hi / top * h:.1f}' stroke='#222' stroke-width='1.5'/>")
            s.append(text(bx + bw / 2, y0 + h - bh - 8, fmt.format(m), 11))
    for j, kind in enumerate(COLOR):
        s.append(f"<rect x='{x0 + 14 + j * 90}' y='{y0 + 10}' width='14' height='14' fill='{COLOR[kind]}'/>")
        s.append(text(x0 + 34 + j * 90, y0 + 22, kind, 12, anchor="start"))


def stats(d):
    def f(key):
        v = d.get(key)
        return (sum(v) / len(v), min(v), max(v)) if v else None
    return f


def fig_node():
    d = stats(perf("mpi_large_node.csv"))
    groups = [(f"N = {N} · {P} ranks", (N, P)) for N in (400, 600) for P in (8, 12, 24)]
    s = []
    bars(s, 90, 80, 1000, 320, groups, d, 700, 100, "performance [Mlup/s]", "Performance, mean of 3 runs (line = min..max)")
    write("decomp_large_node.svg", svg(1160, 490, "Slab vs pencil vs cube, NumPy MPI\nN = 400, 600 · 1 node · 8–24 ranks · ranks spread over both sockets · 30 iterations", s))


def fig_2n():
    d = stats(perf("mpi_large_2n.csv"))
    share = comm_share()
    groups = [(f"N = {N} · {P} ranks", (N, P)) for N in (400, 600) for P in (24, 48)]
    s = []
    bars(s, 90, 80, 450, 320, groups, d, 1400, 200, "performance [Mlup/s]", "Performance, mean of 3 runs (line = min..max)")
    bars(s, 640, 80, 450, 320, groups,
         lambda k: (share[k], share[k], share[k]) if k in share else None,
         20, 5, "communication share of time [%]", "Share of time spent communicating", fmt="{:.0f}%")
    write("decomp_large_2n.svg", svg(1160, 490, "Slab vs pencil vs cube, NumPy MPI\nN = 400, 600 · 2 nodes · 24, 48 ranks · ranks spread over the four sockets · 30 iterations", s))


def load_n(name, n):
    """{(kind, ranks): [mlups]} for one problem size."""
    d = defaultdict(list)
    with open(os.path.join(RESULTS, name)) as fh:
        for row in csv.DictReader(fh):
            if int(row["N"]) == n:
                d[(row["impl"].split("-")[1], int(row["ranks"]))].append(float(row["mlups"]))
    return d


def fig_placement_large():
    """One panel per N: solid = map-by core, dashed = map-by socket, per layout."""
    core, sock = "mpi_placement_large_core.csv", "mpi_placement_large_socket.csv"
    body, top = [], 0
    for k, n in enumerate((400, 600)):
        curves = []
        for kind in COLOR:
            for label, name, dash in (("map-by core", core, ""), ("map-by socket", sock, "7 4")):
                pts = series(load_n(name, n), kind)
                if pts:
                    curves.append((f"{kind}, {label}", COLOR[kind], dash, pts))
        top = max(top, max(m for *_, pts in curves for _, _, _, m in pts) * 1.1)
        body.append((n, curves))
    out = []
    for k, (n, curves) in enumerate(body):
        out += panel(90 + k * 560, 80, 450, 340, [4, 8, 12, 16], top, "number of ranks P",
                     "performance [Mlup/s]", curves, f"N = {n}")
    write("decomp_placement_large.svg", svg(1160, 480,
          "Rank placement, NumPy MPI: map-by core vs map-by socket\n"
          "N = 400, 600 · 1 node · 4–16 ranks · solid = core, dashed = socket · slab P×1×1, pencil 2×2×1…4×4×1, cube 2×2×2…4×2×2 · 30 iterations", out))


if __name__ == "__main__":
    if os.path.exists(os.path.join(RESULTS, "mpi_placement_large_socket.csv")):
        fig_placement_large()
    if os.path.exists(os.path.join(RESULTS, "mpi_large_node.csv")):
        fig_node()
    if os.path.exists(os.path.join(RESULTS, "mpi_large_2n.csv")):
        fig_2n()
