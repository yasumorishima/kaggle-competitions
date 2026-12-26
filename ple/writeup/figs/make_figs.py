"""Figures for the Writeup, from our own code and measurements only (no task content).
Run: python3 make_figs.py  (matplotlib). Writes fig1_architecture, fig2_score_cost, fig3_failures (.png, .svg) and card.png.
Data: runs.csv (every graded run we have), tasks29.csv (the 29 public dev task ids and grading type)."""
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


def fig1(card=False):
    if card:
        return card_img()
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



def card_img():
    """2:1 card (1120 x 560 px); the key visual sits in the centre square, which survives a square crop."""
    fig = plt.figure(figsize=(11.2, 5.6))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 11.2); ax.set_ylim(0, 5.6); ax.axis("off")
    ax.text(5.6, 5.25, "Ledger harness", ha="center", va="top", fontsize=26, fontweight="bold", color=INK)
    ax.text(5.6, 4.62, "a checklist-driven agent loop for long engineering deliverables", ha="center", va="top",
            fontsize=12, color=INK2)
    col = [("Survey + checklist", True), ("Status line + stall push", True), ("Ledger + compaction", False),
           ("Safety net + format repair", True), ("Finish gate", True)]
    for i, (t, acc) in enumerate(col):
        y = 3.62 - i * 0.74
        ax.add_patch(FancyBboxPatch((3.55, y), 4.1, 0.6, boxstyle="round,pad=0,rounding_size=0.08",
                                    fc=BLUE_L if acc else GRAY_L, ec=BLUE if acc else "#bdbdbd", lw=1.4))
        ax.text(5.6, y + 0.3, t, ha="center", va="center", fontsize=14, fontweight="bold", color=INK)
    for x, t in ((1.55, "Evaluator\n(kit)"), (9.65, "Model\nendpoint")):
        ax.add_patch(FancyBboxPatch((x - 0.95, 1.9), 1.9, 1.1, boxstyle="round,pad=0,rounding_size=0.08",
                                    fc=GRAY_L, ec="#bdbdbd", lw=1.2))
        ax.text(x, 2.45, t, ha="center", va="center", fontsize=12, color=INK2)
    for a, b in (((2.5, 2.45), (3.55, 2.45)), ((8.7, 2.45), (7.65, 2.45))):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="<|-|>", mutation_scale=14, lw=1.4, color=INK2))
    fig.savefig(os.path.join(HERE, "card.png"), dpi=100, facecolor=SURF)
    plt.close(fig)


C_NONE, C_CPU, C_GHA = "#257de0", "#f47230", "#00b894"   # categorical slots 1-3 (validated all-pairs)


def fig2():
    from matplotlib.lines import Line2D
    import random
    rows = list(csv.DictReader(open(os.path.join(HERE, "runs.csv"))))
    fig, (a0, a1) = plt.subplots(1, 2, figsize=(10, 5.4), sharey=True,
                                 gridspec_kw={"width_ratios": [1, 4.2], "wspace": 0.05})
    for ax in (a0, a1):
        ax.set_ylim(-0.008, 0.16)
        ax.grid(axis="y", color=GRID, lw=1); ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.spines["left"].set_color("#bdbdbd"); ax.spines["bottom"].set_color("#bdbdbd")
        ax.tick_params(colors=INK2, labelsize=10)
        ax.axhline(0.138, color=INK2, lw=1.2, ls=(0, (5, 3)))
    a1.spines["left"].set_visible(False); a1.tick_params(axis="y", length=0)
    nm = [r for r in rows if r["config"] == "no model"]
    random.seed(1)
    for r in nm:
        v = int(r["valid"])
        a0.scatter(random.uniform(-0.28, 0.28) if float(r["reward"]) == 0 else 0.0, float(r["reward"]), s=70, marker="o",
                   facecolor=C_NONE if v else SURF, edgecolor=C_NONE, linewidth=2, zorder=3)
    mean_nm = sum(float(r["reward"]) for r in nm) / len(nm)
    a0.plot([-0.4, 0.4], [mean_nm, mean_nm], color=INK, lw=2, zorder=4)
    a0.text(0.0, 0.022, f"mean {mean_nm:.3f}", ha="center", fontsize=10, color=INK)
    seis = [r for r in nm if float(r["reward"]) > 0][0]
    a0.text(0.07, float(seis["reward"]), "0.059", ha="left", va="center", fontsize=10, color=INK2)
    a0.set_xlim(-0.5, 0.5); a0.set_xticks([0]); a0.set_xticklabels(["0 tokens\n(no model)"])
    a0.set_ylabel("Task reward (0 to 1)", color=INK, fontsize=10.5)
    md = [r for r in rows if r["config"] != "no model"]
    lab = {"wind-diaphragm-shear": (4, 12, "right"), "roof-deck-design": (0, 30, "center"),
           "seismic-diaphragm-shear": (0, 12, "center"), "cooling-water-flush-plan": (-4, 12, "right"),
           "division-26-specifications": (-3, 30, "left")}
    for r in md:
        x = int(r["input_tokens"]) + int(r["output_tokens"])
        gha = "GitHub" in r["where"]
        c = C_GHA if gha else C_CPU
        v = int(r["valid"])
        a1.scatter(x, float(r["reward"]), s=80, marker="s" if gha else "D", facecolor=c if v else SURF,
                   edgecolor=c, linewidth=2, zorder=3)
        if gha:
            t = "run 1: no format repair\n(package cannot be opened)" if "no format" in r["where"] else "run 2: format repair\n(valid, reward 0)"
            run1 = "no format" in r["where"]
            a1.annotate(t, (x, 0), xytext=(-6 if run1 else 0, 62 if run1 else 14), textcoords="offset points",
                        ha="left" if run1 else "center", va="bottom", fontsize=10, color=INK2,
                        arrowprops=dict(arrowstyle="-", color="#bdbdbd", lw=1, shrinkA=2, shrinkB=6) if run1 else None)
        else:
            dx, dy, ha = lab[r["task"]]
            a1.annotate(r["task"].split("-")[0], (x, 0), xytext=(dx, dy), textcoords="offset points", ha=ha,
                        va="bottom", fontsize=10, color=INK2,
                        arrowprops=dict(arrowstyle="-", color="#bdbdbd", lw=1, shrinkA=1, shrinkB=6) if dy > 20 else None)
    a1.set_xscale("log"); a1.set_xlim(6e3, 2e6)
    a1.text(1.1e5, 0.075, "Every model run scored 0.0: no plateau can be marked and\nno headroom estimated from these points "
            "(a capable model was not run)", ha="center", va="center", fontsize=10, color=INK)
    a1.set_xlabel("Model tokens per task run (input + output, log scale)", color=INK, fontsize=10.5)
    a1.text(1.9e6, 0.141, "prize condition: mean reward \u2265 0.138 (hidden tasks)", ha="right", va="bottom",
            fontsize=10, color=INK2)
    h = [Line2D([], [], marker="o", ls="", ms=8, mfc=C_NONE, mec=C_NONE, mew=2),
         Line2D([], [], marker="D", ls="", ms=8, mfc=SURF, mec=C_CPU, mew=2),
         Line2D([], [], marker="s", ls="", ms=8, mfc=C_GHA, mec=C_GHA, mew=2),
         Line2D([], [], marker="o", ls="", ms=8, mfc=SURF, mec=INK2, mew=2)]
    l = ["No model: harness safety net only (12 tasks)", "Gemma 4 26B A4B 3-bit, cloud CPU (5 runs)",
         "Same model, GitHub Actions CPU (2 runs, 1 task)", "Hollow = invalid output; filled = valid"]
    fig.legend(h, l, loc="lower left", bbox_to_anchor=(0.06, 0.9), ncol=2, frameon=False, fontsize=10,
               handletextpad=0.3, columnspacing=1.5)
    fig.text(0.06, 1.0, "Score vs cost, auto-graded dev tasks: every graded run we have",
             fontsize=11, color=INK, fontweight="bold")
    fig.text(0.06, -0.06, "Cost = model tokens (input including cache hits, plus output), the one measure recorded for every "
             "run; wall-clock is missing for run 2.\nOne marker per task run, scored by the organiser's grader. "
             "No sponsored model was run; judge-graded tasks were not run.", fontsize=10, color=INK2, linespacing=1.5)
    save(fig, "fig2_score_cost")


CLASSES = [("not run: grading needs a judge model", GRAY_L, INK),
           ("project stub not replaced", "#84b9f3", INK),
           ("files read; fails a content check", "#519ced", INK),
           ("valid; reward 0", "#2370cd", SURF),
           ("valid; reward 0.059", "#0e3d7e", SURF)]


def fig3():
    import textwrap
    tasks = list(csv.DictReader(open(os.path.join(HERE, "tasks29.csv"))))
    disc = ["Electrical", "Mechanical", "Structural", "Civil"]
    tag = {"checks": "C", "checks-judge": "C+J", "rubric": "R"}
    fig, ax = plt.subplots(figsize=(13.6, 7.0))
    ax.set_xlim(0, 13.85); ax.set_ylim(0.6, 7.6); ax.axis("off")
    W, H, gap = 3.32, 0.4, 0.06
    colx = [0.05 + i * (W + 0.12) for i in range(4)]
    top = 6.3
    count = [0] * len(CLASSES)
    for t in tasks:
        count[int(t["class"])] += 1
    for gi, dn in enumerate(disc):
        rows = [t for t in tasks if t["domain"] == dn]
        ax.text(colx[gi], top + 0.08, f"{dn} ({len(rows)} tasks)", fontsize=11, fontweight="bold", color=INK, va="bottom")
        for i, t in enumerate(rows):
            name, fc, tc = CLASSES[int(t["class"])]
            y = top - (i + 1) * (H + gap)
            ax.add_patch(FancyBboxPatch((colx[gi], y), W, H, boxstyle="round,pad=0,rounding_size=0.05", fc=fc,
                                        ec="#bdbdbd" if fc == GRAY_L else fc, lw=1))
            ax.text(colx[gi] + 0.08, y + H / 2, t["task"], fontsize=10, color=tc, va="center")
            ax.text(colx[gi] + W - 0.08, y + H / 2, ("M  " if t["model"] else "") + tag[t["grading"]], fontsize=10,
                    color=tc, va="center", ha="right", fontweight="bold" if t["model"] else "normal")
    ax.text(0.05, 7.55, "Failure breakdown, all 29 public dev tasks by discipline: harness safety net only, no model, after the fixes",
            fontsize=11, fontweight="bold", color=INK, va="top")
    pos = [(0.05, 7.12), (4.75, 7.12), (8.8, 7.12), (0.05, 6.8), (4.75, 6.8)]
    for ci, (name, fc, tc) in enumerate(CLASSES):
        x, y = pos[ci]
        ax.add_patch(FancyBboxPatch((x, y - 0.11), 0.3, 0.22, boxstyle="round,pad=0,rounding_size=0.04", fc=fc,
                                    ec="#bdbdbd" if fc == GRAY_L else fc, lw=1))
        ax.text(x + 0.4, y, f"{name}: {count[ci]}", fontsize=10, color=INK, va="center")
    ax.text(8.8, 6.8, "Grading: C checks, C+J checks + judge, R rubric", fontsize=10, color=INK, va="center")
    note = ("M = also run with a model (Gemma 4 26B A4B, 3-bit, CPU); every model run scored 0.0. wind, roof, seismic: no file "
            "in time. cooling: model server crashed; file fails a content check. division-26: file fails a content check. "
            "mv-conveyance: run 1 package cannot be opened; run 2 (format repair) valid, 9 of 11 sheets empty. "
            "Judge-graded tasks (C+J, R) need a judge model to grade; we used no model API, so they were not run here "
            "and count as 0.")
    ax.text(0.05, top - 9 * (H + gap) - 0.15, "\n".join(textwrap.wrap(note, 160)), fontsize=10, color=INK2, va="top",
            linespacing=1.45)
    save(fig, "fig3_failures")


if __name__ == "__main__":
    fig1(); fig1(card=True); fig2(); fig3()
