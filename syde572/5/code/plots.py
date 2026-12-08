import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from experiments import BLOCKED

BLUE, ORANGE, AQUA, VIOLET, INK, MUTED = "#2a78d6", "#eb6834", "#1baf7a", "#4a3aa7", "#0b0b0b", "#8a8984"
WALL, GOAL, LAVA = "#3d3c39", "#1baf7a", "#d8442b"
plt.rcParams.update({
    "figure.dpi": 160, "savefig.bbox": "tight", "font.size": 10, "axes.titlesize": 11,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.spines.top": False,
    "axes.spines.right": False, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True, "grid.color": "#e8e7e3",
    "grid.linewidth": 0.8, "legend.frameon": False, "figure.facecolor": "white",
    "mathtext.fontset": "dejavusans",
})
OUT = "../media/"
R = json.load(open("results.json"))
ARROW = {"up": (0, 1), "down": (0, -1), "left": (-1, 0), "right": (1, 0)}


def save(fig, name):
    fig.savefig(OUT + name)
    plt.close(fig)


def draw_grid(ax, world, cells, title, values=True, arrows=True, vmax=1.0, fontsize=8):
    """Gridworld in the style of simple_rl's visualizer: values as cell colour, greedy action as arrow."""
    w, h = world["width"], world["height"]
    cmap, norm = plt.get_cmap("RdBu"), TwoSlopeNorm(0, -vmax, vmax)
    for x in range(1, w + 1):
        for y in range(1, h + 1):
            key = f"{x},{y}"
            if (x, y) in map(tuple, world["walls"]):
                face = WALL
            elif (x, y) in map(tuple, world["goal_locs"]) or (x, y) in map(tuple, world["lava_locs"]):
                face = "white"
            else:
                face = cmap(norm(np.clip(cells[key][0], -vmax, vmax))) if values else "white"
            ax.add_patch(plt.Rectangle((x - 0.5, y - 0.5), 1, 1, facecolor=face, edgecolor="#c9c8c3", lw=1))
            if (x, y) in map(tuple, world["goal_locs"]):
                ax.add_patch(plt.Circle((x, y), 0.32, color=GOAL))
            elif (x, y) in map(tuple, world["lava_locs"]):
                ax.add_patch(plt.Circle((x, y), 0.32, color=LAVA))
            elif key in cells:
                v, a = cells[key]
                if arrows and a:
                    dx, dy = ARROW[a]
                    ax.annotate("", (x + 0.28 * dx, y + 0.28 * dy + 0.1), (x - 0.28 * dx, y - 0.28 * dy + 0.1),
                                arrowprops=dict(arrowstyle="-|>", lw=1.4,
                                                color="white" if abs(v) > 0.6 * vmax else INK))
                if values:
                    ax.text(x, y - 0.3, f"{v:.3f}", ha="center", va="center", fontsize=fontsize,
                            color="white" if abs(v) > 0.6 * vmax else INK)
    sx, sy = world["init_loc"]
    ax.plot(sx - 0.36, sy + 0.36, marker="^", color=BLUE, ms=9, mec="white")
    ax.set(xlim=(0.5, w + 0.5), ylim=(0.5, h + 0.5), title=title)
    ax.set_xticks(range(1, w + 1))
    ax.set_yticks(range(1, h + 1))
    ax.set_aspect("equal")
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)






def deltas():
    fig, ax = plt.subplots(figsize=(7, 3.8))
    d = R["p1"]["delta"]["0.0001"]["diffs"]
    ax.plot(range(1, len(d) + 1), d, "-o", color=BLUE, lw=2, ms=7, mec="white", label="largest value change in sweep")
    for k, (name, r) in enumerate(R["p1"]["delta"].items()):
        ax.axhline(float(name), color=MUTED, lw=0.8, ls="--")
        ax.text(10.3, float(name) * 1.15, f"δ = {name}: {r['iterations']} iteration{'s' if r['iterations'] > 1 else ''}", ha="right", va="bottom", fontsize=8.5, color=INK)
    ax.set_yscale("log")
    ax.set(xlim=(0.5, 10.4), xlabel="iteration", ylabel=r"$\max_s\,|V_k(s) - V_{k-1}(s)|$",
           title="VI stops at the first sweep whose largest change is ≤ δ (γ = 0.95)")
    ax.legend(loc="lower left")
    save(fig, "p1_delta.png")


def blocked():
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.4), gridspec_kw={"width_ratios": [1, 1.4]})
    draw_grid(a1, BLOCKED, R["p1"]["blocked"]["grid"], "Start walled in (γ = 0.95)")
    v = R["p1"]["blocked"]["v_start"]
    k = np.arange(1, len(v) + 1)
    a2.plot(k, v, color=BLUE, lw=2, label="V_k(start) from VI")
    a2.plot(k, -2 * (1 - 0.95 ** k), color=ORANGE, lw=1.4, ls="--", label="−2(1 − 0.95ᵏ)")
    a2.axhline(-2, color=MUTED, lw=1)
    a2.set(xlabel="iteration k", ylabel="value of start state", title=f"Start state converges to −0.1 / (1 − γ) = −2")
    a2.legend(loc="upper right")
    save(fig, "p1_blocked.png")


def sizes():
    s = R["p1"]["sizes"]
    S = np.array([r["states"] for r in s])
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.plot(S, [r["t_total"] for r in s], "-o", color=BLUE, lw=2, ms=7, mec="white", label="total")
    ax.plot(S, [r["t_model"] for r in s], "--s", color=AQUA, lw=1.6, ms=6, mec="white", label="estimating T (1000 samples per s, a)")
    ax.plot(S, [r["t_sweeps"] for r in s], "-^", color=ORANGE, lw=1.6, ms=7, mec="white", label="Bellman sweeps")
    for r in s:
        ax.annotate(f"{r['n']}×{r['n']}", (r["states"], r["t_total"]), xytext=(-6, 8), textcoords="offset points", fontsize=8.5, ha="right")
    ax.set(xlabel="number of states |S|", ylabel="time (s)", title="VI run time vs state count")
    ax.legend(loc="upper left")
    save(fig, "p1_sizes.png")








if __name__ == "__main__":
    for f in (deltas, blocked, sizes):
        f()


REAL = json.load(open("real/results.json")) if __import__("os").path.exists("real/results.json") else {}


def montage(files, titles, ncols, name, crop=None, width=3.4):
    """Tile real simple_rl screenshots/plots (media/real/*.png) into one figure."""
    nrows = -(-len(files) // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(width * ncols, width * nrows * (0.78 if crop is None else 1)))
    for ax in np.atleast_1d(axes).flat:
        ax.axis("off")
    for ax, f, t in zip(np.atleast_1d(axes).flat, files, titles):
        img = plt.imread(OUT + "real/" + f)
        if crop:
            img = img[crop[0]:crop[1], crop[2]:crop[3]]
        ax.imshow(img)
        ax.set_title(t, fontsize=10)
    fig.tight_layout()
    save(fig, name)


def real_figures():
    grid = (95, 625, 65, 655)   # pygame window: crop the blank margin around the grid
    it = lambda k: REAL[k].get("iterations")
    montage([f"vi_gamma_{g}.png" for g in ("0.9", "0.7", "0.1", "0.001", "1")],
            [f"γ = {g}  ({it('vi_gamma_' + g)} iterations)" for g in ("0.9", "0.7", "0.1", "0.001", "1")],
            5, "real_gamma.png", crop=grid)
    montage([f"vi_delta_{d}.png" for d in ("1", "0.1", "0.01", "0.001", "0.0001")],
            [f"δ = {d}  ({it('vi_delta_' + d)} iteration{'s' if it('vi_delta_' + d) > 1 else ''})" for d in ("1", "0.1", "0.01", "0.001", "0.0001")],
            5, "real_delta.png", crop=grid)
    montage(["vi_gamma_1_blocked.png"], [f"γ = 1, start walled in ({it('vi_gamma_1_blocked')} iterations, stopped)"],
            1, "real_gamma1_blocked.png", crop=grid, width=4.2)
    montage([f"vi_size_{n}_0.png" for n in (5, 10, 15, 20, 25)], [f"{n} × {n}" for n in (5, 10, 15, 20, 25)],
            5, "real_sizes.png", crop=grid)
    q = lambda k: f"{REAL['q_' + k].get('Q-learning', REAL['q_' + k].get('Q-learning-softmax')):.0f}"
    montage([f"q_epsilon_{e}.png" for e in ("0.01", "0.5", "0.99", "1", "0")],
            [f"ε = {e}  (Q: {q('epsilon_' + e)})" for e in ("0.01", "0.5", "0.99", "1", "0")], 3, "real_q_epsilon.png", width=4.2)
    montage([f"q_alpha_{a}.png" for a in ("0.01", "0.5", "0.99")],
            [f"α = {a}  (Q: {q('alpha_' + a)})" for a in ("0.01", "0.5", "0.99")], 3, "real_q_alpha.png", width=3.8)
    montage(["q_default.png", "q_softmax.png", "q_anneal.png"],
            [f"uniform ε-greedy (Q: {q('default')})", f"softmax (Q: {q('softmax')})", f"uniform + annealing (Q: {q('anneal')})"],
            3, "real_q_explore.png", width=3.8)


if __name__ == "__main__" and REAL:
    real_figures()
