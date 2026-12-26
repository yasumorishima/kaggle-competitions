"""Figures for the Writeup, from our own code and measurements only (no task content).
Run: python3 make_figs.py  (matplotlib). Writes fig1_architecture, fig2_control_loop, fig3_validity (.png, .svg)."""
import csv, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

HERE = os.path.dirname(os.path.abspath(__file__))
plt.rcParams.update({"font.family": ["Inter", "DejaVu Sans"], "font.size": 10, "svg.fonttype": "none"})
INK, INK2, GRID, SURF = "#191919", "#666666", "#e5e5e5", "#ffffff"
BLUE, BLUE_L, GRAY_L = "#257de0", "#cce3fd", "#efefef"


def box(ax, x, y, w, h, title, body="", accent=False, fs=10, align="center"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.08",
                                fc=BLUE_L if accent else GRAY_L, ec=BLUE if accent else "#bdbdbd", lw=1.2))
    ax.text(x + w / 2, y + h - 0.14, title, ha="center", va="top", fontsize=fs, fontweight="bold", color=INK)
    if body:
        bx = x + w / 2 if align == "center" else x + 0.18
        ax.text(bx, y + h - 0.48, body, ha=align, va="top", fontsize=fs - 1.5, color=INK2, linespacing=1.45)


def path(ax, pts, text="", tpos=None, color=INK2, ha="center", va="bottom"):
    """Orthogonal arrow along the points; the head at the last point."""
    xs, ys = zip(*pts)
    ax.plot(xs[:-1] + (xs[-1],), ys[:-1] + (ys[-1],), color=color, lw=1.3, solid_capstyle="round")
    ax.add_patch(FancyArrowPatch(pts[-2], pts[-1], arrowstyle="-|>", mutation_scale=12, lw=1.3, color=color,
                                 shrinkA=0, shrinkB=0))
    if text:
        tx, ty = tpos if tpos else ((pts[0][0] + pts[1][0]) / 2, (pts[0][1] + pts[1][1]) / 2 + 0.06)
        ax.text(tx, ty, text, ha=ha, va=va, fontsize=8.5, color=INK2)


def save(fig, name):
    for ext in ("png", "svg"):
        fig.savefig(os.path.join(HERE, f"{name}.{ext}"), dpi=200, bbox_inches="tight", facecolor=SURF)
    plt.close(fig)


def fig1():
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.set_xlim(0, 10); ax.set_ylim(0, 6); ax.axis("off")
    # outside the harness
    box(ax, 0.1, 4.3, 2.3, 1.3, "Evaluator (kit)", "sends the task and budget,\nrelays exec / write / cancel")
    box(ax, 0.1, 2.2, 2.3, 1.5, "Task container", "project files, templates/\noutput/ deliverables\n/tmp/ledger scratch")
    box(ax, 0.1, 0.3, 2.3, 1.3, "Model endpoint", "OpenAI-compatible,\nMODEL_* variables only")
    # the harness
    ax.add_patch(FancyBboxPatch((3.1, 0.15), 6.8, 5.65, boxstyle="round,pad=0,rounding_size=0.1", fc=SURF, ec="#bdbdbd", lw=1.2))
    ax.text(6.5, 5.65, "Ledger harness (our code: serve.py + harness.py, httpx + websockets only)", ha="center", va="top",
            fontsize=10, fontweight="bold", color=INK)
    box(ax, 3.35, 4.3, 2.6, 1.0, "serve.py: TaskLink", "WebSocket, protocol v1", fs=9.5)
    box(ax, 3.35, 2.25, 2.6, 1.55, "Agent loop", "one model reply, then its\ntool calls: bash, write_file,\nledger, finish, apps_*", fs=9.5)
    box(ax, 3.35, 0.35, 2.6, 1.2, "Model client", "streaming, retries,\n429 delay, min call gap", fs=9.5)
    col = [("Survey + checklist", "template sheets, named sections"), ("Status line + stall push", "filled n of m, next empty item"),
           ("Ledger + compaction", "requirements, facts, open items"), ("Safety net + format repair", "placeholder, re-pack, stub check"),
           ("Finish gate", "parses, no gaps, audit rounds")]
    for i, (t, b) in enumerate(col):
        y = 4.35 - i * 1.0
        box(ax, 6.75, y, 2.95, 0.85, t, b, accent=(i != 2), fs=9.5)
    # arrows
    path(ax, [(2.4, 4.8), (3.35, 4.8)], "WebSocket")
    path(ax, [(1.25, 4.3), (1.25, 3.7)], "exec / write", tpos=(1.35, 3.95), ha="left")
    path(ax, [(4.65, 4.3), (4.65, 3.8)])
    path(ax, [(4.65, 2.25), (4.65, 1.55)])
    path(ax, [(3.35, 0.95), (2.4, 0.95)], "chat")
    path(ax, [(5.95, 3.0), (6.75, 3.0)], "")
    ax.plot([6.55, 6.55], [0.78, 4.78], color=INK2, lw=1.3)
    for i in range(5):
        y = 4.78 - i * 1.0
        ax.plot([6.55, 6.75], [y, y], color=INK2, lw=1.3)
    ax.text(3.2, 0.02, "", fontsize=8)
    fig.text(0.02, 0.0, "Blue: harness-side components that keep a valid deliverable on disk and push the model from reading "
             "to writing.\nTheir checks run as small standard-library scripts in the task container, through the same exec "
             "channel as the model's tools.", fontsize=8.5, color=INK2)
    save(fig, "fig1_architecture")


def fig2():
    fig, ax = plt.subplots(figsize=(10.5, 6.2))
    ax.set_xlim(0, 10.5); ax.set_ylim(-0.1, 6.2); ax.axis("off")
    L, W = 1.0, 4.1
    box(ax, L, 4.9, W, 1.0, "Model call", "reply with tool calls (or finish)")
    box(ax, L, 3.45, W, 1.05, "Tool calls run", "in the task container; long output\nsaved, head and tail returned")
    box(ax, L, 1.75, W, 1.3, "Status line appended", "minutes and calls left, deliverables\nmissing or still stubs, checklist:\nn of m items hold content",
        accent=True)
    box(ax, L, -0.05, W, 1.45, "Push rules",
        "time push: at 30 % of budget or < 15 calls left\nstall push: no new item in STALL_CALLS replies\nclosing request: 4 typical calls before the end",
        accent=True, align="left")
    R, RW = 6.2, 4.1
    box(ax, R, 4.9, RW, 1.0, "Finish gate", "exists, changed, parses, not a stub", accent=True)
    box(ax, R, 3.0, RW, 1.4, "Problems found?", "empty sheets or sections listed;\nthen audit as a strict reviewer\n(2 rounds, 4 if problems)", accent=True)
    box(ax, R, 1.2, RW, 1.1, "Accepted", "or time / model runs out:\nfinal safety net packs every deliverable")
    c, rc = L + W / 2, R + RW / 2
    path(ax, [(c, 4.9), (c, 4.5)])
    path(ax, [(c, 3.45), (c, 3.05)])
    path(ax, [(c, 1.75), (c, 1.4)])
    path(ax, [(L, 0.7), (0.45, 0.7), (0.45, 5.4), (L, 5.4)], "next call", tpos=(0.37, 3.0), ha="right", va="center")
    path(ax, [(L + W, 5.55), (R, 5.55)], "finish")
    path(ax, [(rc, 4.9), (rc, 4.4)])
    path(ax, [(rc, 3.0), (rc, 2.3)], "no", tpos=(rc + 0.1, 2.65), ha="left", va="center")
    path(ax, [(R, 3.5), (5.65, 3.5), (5.65, 5.15), (L + W, 5.15)], "yes", tpos=(5.75, 3.56), ha="left", va="bottom")
    save(fig, "fig2_control_loop")


STAGES = ["no deliverable\n(or unreplaced stub)", "grader cannot\nfind / open files", "files read; fails\na content check", "valid = 1"]


def fig3():
    rows = list(csv.DictReader(open(os.path.join(HERE, "validity.csv"))))
    fig, ax = plt.subplots(figsize=(9.5, 6.2))
    n = len(rows)
    for i, r in enumerate(rows):
        y = n - 1 - i
        # stages 0 (path not detected) and 1 (stub kept) share the first column
        b, a = max(int(r["stage_before"]) - 1, 0), max(int(r["stage_after"]) - 1, 0)
        if a != b:
            ax.annotate("", xy=(a - 0.12, y), xytext=(b + 0.12, y),
                        arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=2, mutation_scale=12))
        ax.scatter([b], [y], s=90, facecolor=SURF, edgecolor=INK2, linewidth=2, zorder=3)
        ax.scatter([a], [y], s=70, color=BLUE, edgecolor=SURF, linewidth=2, zorder=4)
    labels = [r["task"] + ("  [model output, GHA]" if "GHA" in r["run"] else "") for r in rows]
    ax.set_yticks(range(n)); ax.set_yticklabels(labels[::-1], color=INK)
    ax.set_xticks(range(4)); ax.set_xticklabels(STAGES, color=INK2, fontsize=9)
    ax.set_xlim(-0.4, 3.4); ax.set_ylim(-0.7, n - 0.3)
    ax.grid(axis="x", color=GRID, lw=1); ax.set_axisbelow(True)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    ax.axhline(0.5, color=GRID, lw=1)
    ax.scatter([], [], s=90, facecolor=SURF, edgecolor=INK2, linewidth=2, label="before the fixes")
    ax.scatter([], [], s=70, color=BLUE, label="after the fixes")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.08), ncol=2, frameon=False, fontsize=9)
    ax.set_title("Furthest grading stage reached by the harness's own output, organiser's graders run locally",
                 fontsize=10.5, color=INK, pad=28, loc="left")
    fig.text(0.01, -0.02, "12 auto-graded dev tasks, no model (safety net only), harness of 12-26 before vs after; "
             "bottom row: one model-written deliverable from GitHub Actions,\nbefore vs after format repair (12-25). "
             "Scores: every task 0.0 except seismic-diaphragm-shear (reward 0.059 from template content).",
             fontsize=8.5, color=INK2)
    save(fig, "fig3_validity")


if __name__ == "__main__":
    fig1(); fig2(); fig3()
