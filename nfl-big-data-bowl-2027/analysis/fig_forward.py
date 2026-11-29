"""Figure: forward check (fit on 2023-24 draft classes, predict 2025). Reads forward_out.txt (written by forward.py).
Per primary position: rho of the full model F (drill + stopwatch + weight, 90% player-bootstrap interval) and of the
stopwatch + weight model S, on 2025 players the fit never saw; the pooled row at the bottom."""
import os, re
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt      # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
INK, INK2, MUTED, GRID, SURF = "#0b0b0b", "#52514e", "#8a8984", "#e6e5e1", "#fcfcfb"
BLUE, ORANGE = "#2a78d6", "#eb6834"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12, "axes.edgecolor": MUTED, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "figure.facecolor": SURF, "axes.facecolor": SURF})
txt = open(os.path.join(HERE, "forward_out.txt")).read()
rows = []
for m in re.finditer(r"^\* (\w+)\s+(\S+)\s+->\s+(\S+)\s+train\s+\d+ 2025\s+(\d+)\s+rho S ([+-][\d.]+)\s+D [+-][\d.]+\s+F ([+-][\d.]+) \[([+-][\d.]+),([+-][\d.]+)\]", txt, re.M):
    pos, d, g, n, s, f, lo, hi = m.groups()
    rows.append((f"{pos}  ({d[2:]} -> {g[2:]}, n={n})", float(s), float(f), float(lo), float(hi)))
p = re.search(r"n (\d+) 2025 players\s+rho F ([+-][\d.]+) \[([+-][\d.]+),([+-][\d.]+)\]\s+rho S ([+-][\d.]+)", txt)
rows.append((f"Pooled  (7 positions, n={p.group(1)})", float(p.group(5)), float(p.group(2)), float(p.group(3)), float(p.group(4))))
assert len(rows) == 8, rows
fig, ax = plt.subplots(figsize=(9, 5.2))
ys = list(range(len(rows)))[::-1]
for y, (lab, s, f, lo, hi) in zip(ys, rows):
    ax.plot([lo, hi], [y, y], color=BLUE, lw=2, solid_capstyle="round")
    ax.plot(f, y, "o", ms=9, color=BLUE, mec=SURF, mew=2, zorder=3)
    ax.plot(s, y + 0.22, "D", ms=7, mfc=SURF, mec=ORANGE, mew=2, zorder=3)
ax.axvline(0, color=MUTED, lw=1)
ax.axhline(0.55, color=GRID, lw=1)
ax.set_yticks(ys); ax.set_yticklabels([r[0] for r in rows])
ax.set_xlim(-1, 1); ax.set_xlabel("Spearman rho on 2025 rookies (fit on 2023-24 only)")
ax.grid(axis="x", color=GRID, lw=1); ax.set_axisbelow(True)
for sp in ("top", "right", "left"):
    ax.spines[sp].set_visible(False)
ax.tick_params(axis="y", length=0)
ax.plot([], [], "o", color=BLUE, ms=9, label="Drill + stopwatch + weight (90% interval)")
ax.plot([], [], "D", mfc=SURF, mec=ORANGE, mew=2, ms=7, label="Stopwatch + weight only")
ax.legend(loc="upper left", frameon=False, fontsize=10)
ax.set_title("The drill predicts the next class, but not beyond the stopwatch", loc="left", color=INK, fontsize=13)
fig.tight_layout()
out = os.path.join(HERE, "..", "figs", "forward_check.png")
fig.savefig(out, dpi=200)
print("wrote", out)
