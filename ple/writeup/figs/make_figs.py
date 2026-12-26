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


def box(ax, x, y, w, h, title, body="", accent=False, fs=10, align="center", dashed=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.08",
                                fc=SURF if dashed else (BLUE_L if accent else GRAY_L),
                                ec=INK2 if dashed else (BLUE if accent else "#bdbdbd"), lw=1.4 if dashed else 1.2,
                                ls=(0, (5, 3)) if dashed else "-"))
    ax.text(x + w / 2, y + h - 0.14, title, ha="center", va="top", fontsize=11, fontweight="bold", color=INK)
    if body:
        bx = x + w / 2 if align == "center" else x + 0.18
        ax.text(bx, y + h - 0.5, body, ha=align, va="top", fontsize=10, color=INK2, linespacing=1.4)


def path(ax, pts, text="", tpos=None, color=INK2, ha="center", va="bottom"):
    """Orthogonal arrow along the points; the head at the last point."""
    xs, ys = zip(*pts)
    ax.plot(xs[:-1] + (xs[-1],), ys[:-1] + (ys[-1],), color=color, lw=1.3, solid_capstyle="round")
    ax.add_patch(FancyArrowPatch(pts[-2], pts[-1], arrowstyle="-|>", mutation_scale=12, lw=1.3, color=color,
                                 shrinkA=0, shrinkB=0))
    if text:
        tx, ty = tpos if tpos else ((pts[0][0] + pts[1][0]) / 2, (pts[0][1] + pts[1][1]) / 2 + 0.06)
        ax.text(tx, ty, text, ha=ha, va=va, fontsize=10, color=INK2)


def save(fig, name):
    for ext in ("png", "svg"):
        fig.savefig(os.path.join(HERE, f"{name}.{ext}"), dpi=200, bbox_inches="tight", facecolor=SURF)
    plt.close(fig)


def fig1():
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.set_xlim(0, 10); ax.set_ylim(0.1, 5.9); ax.axis("off")
    # outside the harness
    box(ax, 0.1, 4.2, 2.0, 1.45, "Evaluator (kit)", "sends task, budget;\nrelays exec,\nwrite, cancel")
    box(ax, 0.1, 2.2, 2.0, 1.5, "Task container", "project files,\ntemplates/, output/\n/tmp/ledger scratch")
    box(ax, 0.1, 0.25, 2.0, 1.55, "Model endpoint", "OpenAI-compatible;\nreads MODEL_*\nvariables")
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
    path(ax, [(2.1, 4.8), (3.35, 4.8)], "Web-\nSocket", tpos=(2.6, 4.72), va="top")
    ax.add_patch(FancyArrowPatch((3.35, 4.8), (2.1, 4.8), arrowstyle="-|>", mutation_scale=12, lw=1.3, color=INK2, shrinkA=0, shrinkB=0))
    path(ax, [(1.1, 4.2), (1.1, 3.7)], "exec / write", tpos=(1.2, 3.95), ha="left")
    path(ax, [(4.65, 4.3), (4.65, 3.8)])
    path(ax, [(4.65, 2.25), (4.65, 1.55)])
    path(ax, [(3.35, 0.95), (2.1, 0.95)], "chat")
    ax.add_patch(FancyArrowPatch((2.1, 0.95), (3.35, 0.95), arrowstyle="-|>", mutation_scale=12, lw=1.3, color=INK2, shrinkA=0, shrinkB=0))
    path(ax, [(5.95, 3.0), (6.55, 3.0)], "uses", tpos=(6.25, 3.06))
    ax.plot([6.55, 6.55], [0.78, 4.78], color=INK2, lw=1.3)
    for i in range(5):
        y = 4.78 - i * 1.0
        path(ax, [(6.55, y), (6.75, y)])
    ax.text(0.1, 0.0, "Blue: harness-side components that keep a valid deliverable on disk and push the model from reading "
             "to writing.\nTheir checks run as small standard-library scripts in the task container, through the same exec "
             "channel as the model's tools.", fontsize=10, color=INK2, va="top", linespacing=1.4)
    save(fig, "fig1_architecture")


def fig2():
    fig, ax = plt.subplots(figsize=(10.6, 7.6))
    ax.set_xlim(0, 10.6); ax.set_ylim(0.05, 7.75); ax.axis("off")
    L, W, R, RW = 1.0, 4.4, 6.1, 4.3
    box(ax, L, 6.6, W, 1.0, "Model call", "reply with tool calls (or finish)")
    box(ax, L, 5.0, W, 1.25, "Tool calls run", "in the task container; long output\nsaved, head and tail returned")
    box(ax, L, 3.0, W, 1.55, "Status line appended", "minutes and calls left, deliverables\nmissing or still stubs, checklist:\nn of m items hold content",
        accent=True)
    box(ax, L, 0.2, W, 2.1, "Push rules",
        "time push: at 30 % of budget or < 15 calls left\nstall push: no new item in 10 replies\n   (PLE_STALL_CALLS)\nclosing request: 4 typical calls before the end",
        accent=True, align="left")
    box(ax, R, 6.4, RW, 1.2, "Finish gate", "exists, changed, parses, not a stub,\nno empty sheet or section", accent=True)
    box(ax, R, 4.2, RW, 1.6, "Audit rounds (always)", "as a strict reviewer: 2 rounds,\n4 if the gate listed problems;\nthe problems go back to the model", accent=True)
    box(ax, R, 2.6, RW, 1.0, "Accepted", "after the audit rounds")
    box(ax, R, 0.2, RW, 1.4, "Event: time or model runs out", "at any point in the loop:\nfinal safety net packs every deliverable", dashed=True)
    c, rc = L + W / 2, R + RW / 2
    path(ax, [(c, 6.6), (c, 6.25)])
    path(ax, [(c, 5.0), (c, 4.55)])
    path(ax, [(c, 3.0), (c, 2.3)])
    path(ax, [(L, 1.25), (0.45, 1.25), (0.45, 7.1), (L, 7.1)], "next call", tpos=(0.37, 4.2), ha="right", va="center")
    path(ax, [(L + W, 7.3), (R, 7.3)], "finish")
    path(ax, [(rc, 6.4), (rc, 5.8)])
    path(ax, [(rc, 4.2), (rc, 3.6)], "rounds done", tpos=(rc + 0.1, 3.9), ha="left", va="center")
    path(ax, [(R, 5.0), (5.75, 5.0), (5.75, 6.85), (L + W, 6.85)])
    ax.text(5.65, 5.9, "next round", rotation=90, ha="right", va="center", fontsize=10, color=INK2)
    save(fig, "fig2_control_loop")


STAGES = ["deliverable\nnot detected", "project stub\nnot replaced", "grader cannot\nfind / open files",
          "files read; fails\na content check", "valid = 1"]


def fig3():
    rows = list(csv.DictReader(open(os.path.join(HERE, "validity.csv"))))
    fig, ax = plt.subplots(figsize=(10, 6.6))
    n = len(rows)
    for i, r in enumerate(rows):
        y = n - 1 - i
        b, a = int(r["stage_before"]), int(r["stage_after"])
        model = "model runs" in r["run"]
        mk = "s" if model else "o"
        if a != b:
            ax.annotate("", xy=(a - 0.13, y), xytext=(b + 0.13, y),
                        arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=2, mutation_scale=12))
        ax.scatter([b], [y], s=95, marker=mk, facecolor=SURF, edgecolor=INK2, linewidth=2, zorder=3)
        ax.scatter([a], [y], s=70 if a != b else 40, marker=mk, color=BLUE, edgecolor=SURF, linewidth=1.5, zorder=4)
    labels = [r["task"] + ("\n(two model runs, GitHub Actions)" if "model runs" in r["run"] else "") for r in rows]
    ax.set_yticks(range(n)); ax.set_yticklabels(labels[::-1], color=INK, fontsize=9.5)
    ax.set_xticks(range(len(STAGES))); ax.set_xticklabels(STAGES, color=INK2, fontsize=9)
    ax.set_xlim(-0.45, len(STAGES) - 0.55); ax.set_ylim(-0.8, n - 0.3)
    ax.grid(axis="x", color=GRID, lw=1); ax.set_axisbelow(True)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(length=0)
    ax.axhline(0.5, color=GRID, lw=1)
    ax.scatter([], [], s=95, facecolor=SURF, edgecolor=INK2, linewidth=2, label="before the fixes")
    ax.scatter([], [], s=70, color=BLUE, label="after the fixes")
    ax.scatter([], [], s=95, facecolor=SURF, edgecolor=INK2, linewidth=2, label="ringed dot: unchanged")
    ax.scatter([], [], s=95, marker="s", facecolor=SURF, edgecolor=INK2, linewidth=2, label="run 1: no format repair")
    ax.scatter([], [], s=70, marker="s", color=BLUE, label="run 2: format repair")
    h, l = ax.get_legend_handles_labels()
    from matplotlib.lines import Line2D
    h[2] = (Line2D([], [], marker="o", ls="", ms=10, mfc=SURF, mec=INK2, mew=2),
            Line2D([], [], marker="o", ls="", ms=5, mfc=BLUE, mec=SURF))
    ax.legend(h, l, loc="upper center", bbox_to_anchor=(0.4, 1.09), ncol=5, frameon=False, fontsize=10,
              handletextpad=0.3, columnspacing=1.2)
    ax.set_title("Furthest grading stage reached, organiser's graders run locally", fontsize=11, color=INK, pad=34, loc="left")
    fig.text(0.01, -0.085, "Top 12 rows (n = 12 auto-graded dev tasks): safety net only, no model; harness before vs after "
             "the fixes this sweep prompted.\nBottom row: one task, two separate model runs on GitHub Actions "
             "(CPU model), graded locally with the organiser's verifier.\nAll scores 0.0 except one task with reward "
             "0.059 from template content.", fontsize=10.5, color=INK2, linespacing=1.5)
    save(fig, "fig3_validity")


if __name__ == "__main__":
    fig1(); fig2(); fig3()
