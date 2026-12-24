"""Learning curves from a run's ``metrics.jsonl``: ``cambio plot runs/<name> [runs/<other> ...]``.

One run: four panels, each with one y-axis: the relative win rate against the eval field at every
table size (darker = more players) with the mean, game length, policy entropy and value loss.
Several runs: the same panels, one line per run (the win-rate panel shows each run's mean), for
comparing experiments. Noisy per-iteration series are smoothed with a trailing moving average;
evaluation points (every ``eval_every`` iterations) are drawn as they are.

Reading metrics needs only the standard library; drawing needs matplotlib (``.[plot]``).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

SIZES = (2, 3, 4, 5, 6)
# Ordinal blue ramp, light to dark (table size 2 -> 6), and the categorical order for runs.
SIZE_COLORS = ("#84b9f3", "#519ced", "#257de0", "#1b64be", "#0e3d7e")
RUN_COLORS = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17")
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"


@dataclass
class Curves:
    """A run's metrics as columns. ``eval_iter`` and ``rel[n]`` / ``rel_mean`` hold only the
    iterations where the model was evaluated (against a field of ``opponent``)."""

    name: str
    opponent: str  # the eval field (heuristic before ROADMAP 1.4's retrain, careful since)
    iters: list[int]
    length: list[float]  # decisions per game
    entropy: list[float]
    v_loss: list[float]
    eval_iter: list[int]
    rel: dict[int, list[float]]
    rel_mean: list[float]

    def best(self) -> tuple[int, float]:
        """(iteration, mean relative win rate) of the best evaluation."""
        if not self.rel_mean:
            return (0, float("nan"))
        i = max(range(len(self.rel_mean)), key=self.rel_mean.__getitem__)
        return self.eval_iter[i], self.rel_mean[i]


def load_curves(run: str | Path) -> Curves:
    run = Path(run)
    path = run / "metrics.jsonl" if run.is_dir() else run
    name = path.parent.name if path.name == "metrics.jsonl" else path.stem
    recs = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    opp = next((k[3:-9] for r in recs for k in r if k.startswith("vs_")
                and k.endswith("_rel_mean")), "heuristic")
    pre = f"vs_{opp}_rel_"
    evals = [r for r in recs if pre + "mean" in r]
    return Curves(
        name=name,
        opponent=opp,
        iters=[r["iter"] for r in recs],
        length=[r["decisions_per_game"] for r in recs],
        entropy=[r["entropy"] for r in recs],
        v_loss=[r["v_loss"] for r in recs],
        eval_iter=[r["iter"] for r in evals],
        rel={n: [r[f"{pre}n{n}"] for r in evals] for n in SIZES
             if evals and f"{pre}n{n}" in evals[0]},
        rel_mean=[r[pre + "mean"] for r in evals],
    )


def smooth(xs: list[float], window: int) -> list[float]:
    """Trailing moving average: point i is the mean of the last ``window`` values up to i."""
    out, total = [], 0.0
    for i, x in enumerate(xs):
        total += x
        if i >= window:
            total -= xs[i - window]
        out.append(total / min(i + 1, window))
    return out


def plot(runs: list[str | Path], out: str | Path | None = None, window: int = 10) -> Path:
    """Draw the panels for one or more runs; returns the PNG path (default
    ``<first run>/curves.png``)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    curves = [load_curves(r) for r in runs]
    if out is None:
        first = Path(runs[0])
        out = (first if first.is_dir() else first.parent) / "curves.png"
    out = Path(out)
    plt.rcParams.update({
        "font.size": 9, "axes.edgecolor": INK_2, "axes.labelcolor": INK_2,
        "xtick.color": INK_2, "ytick.color": INK_2, "axes.titlecolor": INK,
        "axes.spines.top": False, "axes.spines.right": False,
    })
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.4), constrained_layout=True)
    win, length, ent, vloss = axes.flat
    single = len(curves) == 1

    win.axhline(1.0, color=INK_2, lw=1, ls=(0, (4, 3)))
    win.annotate("parity", (0, 1.0), xycoords=("axes fraction", "data"), xytext=(2, 3),
                 textcoords="offset points", color=INK_2, fontsize=8)
    if single:
        c = curves[0]
        for n, color in zip(SIZES, SIZE_COLORS, strict=True):
            if n in c.rel:
                win.plot(c.eval_iter, c.rel[n], color=color, lw=1.2, label=f"{n} players")
        # end labels, skipping any that would overlap one already placed (the legend has all)
        ends = sorted((c.rel[n][-1], n) for n in c.rel if c.rel[n])
        span = max((max(v) for v in c.rel.values() if v), default=1) or 1
        placed: list[float] = []
        for y, n in ends:
            if all(abs(y - p) > 0.05 * span for p in placed):
                placed.append(y)
                win.annotate(f"{n}p", (c.eval_iter[-1], y), xytext=(4, 0),
                             textcoords="offset points", va="center", color=INK_2, fontsize=8)
        win.plot(c.eval_iter, c.rel_mean, color=INK, lw=2, label="mean")
        win.set_title(f"{c.name}: relative win rate vs {c.opponent}, by table size", loc="left")
    else:
        opps = sorted({c.opponent for c in curves})
        for c, color in zip(curves, RUN_COLORS, strict=False):
            label = c.name if len(opps) == 1 else f"{c.name} (vs {c.opponent})"
            win.plot(c.eval_iter, c.rel_mean, color=color, lw=2, label=label)
        win.set_title(f"Relative win rate vs {' / '.join(opps)} (mean over table sizes)",
                      loc="left")
    win.set_ylabel("win share × table size")
    win.legend(frameon=False, fontsize=8, loc="lower right")

    panels = ((length, "length", "Game length (decisions per game)"),
              (ent, "entropy", "Policy entropy"),
              (vloss, "v_loss", "Value loss (cross-entropy over seats)"))
    for ax, key, title in panels:
        for c, color in zip(curves, RUN_COLORS, strict=False):
            ax.plot(c.iters, smooth(getattr(c, key), window), color=color, lw=1.5,
                    label=None if single else c.name)
        ax.set_title(f"{title}, {window}-iteration average", loc="left")
        if not single:
            ax.legend(frameon=False, fontsize=8)
    for ax in axes.flat:
        ax.grid(True, color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.set_xlabel("iteration")
        ax.set_xlim(left=0)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, facecolor="white")
    plt.close(fig)
    return out
