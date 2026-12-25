"""King-decision diagnostic (ROADMAP 3.8): where does the network lose the swap's information?

At a black king's last step (KING_DECIDE) the player has looked at one of its own cards (the
selected slot) and one opponent card (the looked-at slot), and chooses to swap them or not.
Swapping a lower card in is the obvious move; the network swaps almost always. Three readings
place the failure:

- **behaviour**: P(swap) by the card difference (looked-at minus own);
- **representation**: linear probes for "the looked-at card is lower" (and for the difference)
  on the global token (the one the swap/keep logits are read from), at the input embedding (a
  control: it has not attended to any card yet), after every trunk layer, and on the two card
  tokens themselves. Cross-validated, against the majority-class rate;
- **value**: the value head's own comparison, read from the decider's view after each option
  (it knows both cards either way, so nothing is redealt). If the value head ranks the options
  right and the policy does not, the fix is in the policy; if neither does, it is upstream.

``collect`` plays a network in one seat against a field and records every such decision;
``report`` turns the records into the three readings.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field

import numpy as np
import torch

from cambio.agents.base import Agent
from cambio.agents.neural import NeuralAgent
from cambio.env.runner import play
from cambio.game import Game, Rules
from cambio.game import actions as A
from cambio.game.engine import Phase


@dataclass
class KingRecords:
    n: list[int] = field(default_factory=list)
    own: list[int] = field(default_factory=list)       # value of the selected own card
    looked: list[int] = field(default_factory=list)    # value of the looked-at opponent card
    p_swap: list[float] = field(default_factory=list)  # the policy's P(CONFIRM)
    swapped: list[bool] = field(default_factory=list)  # what was played
    v_swap: list[float] = field(default_factory=list)  # value head (decider's view) after swap
    v_keep: list[float] = field(default_factory=list)  # ... after keeping
    layers: list[np.ndarray] = field(default_factory=list)  # [L+1, d] global token per layer
    tokens: list[np.ndarray] = field(default_factory=list)  # [2, d] own and looked-at tokens

    def __len__(self) -> int:
        return len(self.n)

    def arrays(self) -> dict[str, np.ndarray]:
        return {k: np.asarray(v) for k, v in self.__dict__.items()}


class KingRecorder(Agent):
    """Plays as ``net`` does (or overrides the king's decision with ``policy``) and records each
    of its king decisions. ``policy``: None (the network), "value" (the value head's
    comparison) or "lower" (swap only for a strictly lower card)."""

    def __init__(self, net: NeuralAgent, rules: Rules, policy: str | None = None):
        self.net, self.rules, self.policy = net, rules, policy
        self.name = net.name
        self.rec = KingRecords()
        self.games: list[Game] | None = None

    def bind(self, games: list[Game]) -> None:
        self.games = games

    @property
    def history(self) -> bool:
        """Views carry the public move history when the network reads it."""
        return self.net.history

    @torch.no_grad()
    def act_batch(self, views, ctx) -> list[int]:
        acts = self.net.act_batch(views, ctx)
        idx = [i for i, v in enumerate(views)
               if v.phase == Phase.KING_DECIDE and A.CONFIRM in v.legal]
        if not idx or self.games is None:
            return acts
        sub = [views[i] for i in idx]
        logits, hidden_layers, tokens = self._forward(sub)
        probs = torch.softmax(logits, -1)
        after, owners = [], []
        for i in idx:
            gi, seat = ctx[i]
            g = self.games[gi]
            for a in (A.CONFIRM, A.PASS):
                s = copy.deepcopy(g, {id(g.rules): g.rules})
                s.log = None
                s.step(a)
                after.append(s)
                owners.append(seat)
        values = self._values(after, owners)
        for k, i in enumerate(idx):
            gi, seat = ctx[i]
            g, v = self.games[gi], views[i]
            own = self.rules.value(g.hands[g.sel[0]][g.sel[1]])
            looked = self.rules.value(g.hands[g.sel2[0]][g.sel2[1]])
            vs, vk = values[2 * k], values[2 * k + 1]
            if self.policy == "value":
                acts[i] = A.CONFIRM if vs > vk else A.PASS
            elif self.policy == "lower":
                acts[i] = A.CONFIRM if looked < own else A.PASS
            r = self.rec
            r.n.append(v.n_players)
            r.own.append(own)
            r.looked.append(looked)
            r.p_swap.append(probs[k, A.CONFIRM].item())
            r.swapped.append(acts[i] == A.CONFIRM)
            r.v_swap.append(vs)
            r.v_keep.append(vk)
            r.layers.append(hidden_layers[k])
            r.tokens.append(tokens[k])
        return acts

    def _forward(self, views):
        """Policy logits, the global token after the input embedding and every layer, and the
        final own and looked-at token states."""
        model = self.net.model
        t = [torch.from_numpy(x) for x in self.net.encode(views)]
        caught: list[torch.Tensor] = []
        hooks = [layer.register_forward_hook(lambda _m, _i, out: caught.append(out[:, 0]))
                 for layer in model.trunk.layers]
        try:
            logits, _, h = model(*t, return_hidden=True)
        finally:
            for hk in hooks:
                hk.remove()
        g0 = model.glob_in(t[1])
        layers = torch.stack([g0, *caught], dim=1).numpy()            # [B, L+1, d]
        tok = []
        for k, v in enumerate(views):
            own = 1 + v.selected[0] * A.MAX_SLOTS + v.selected[1]
            look = 1 + v.looked[0] * A.MAX_SLOTS + v.looked[1]
            tok.append(torch.stack([h[k, own], h[k, look]]).numpy())
        return logits, layers, tok

    def _values(self, games: list[Game], seats: list[int]) -> list[float]:
        out = [g.shares[p] if g.over else 0.0 for g, p in zip(games, seats, strict=True)]
        live = [i for i, g in enumerate(games) if not g.over]
        if live:
            views = [games[i].view(seats[i], self.net.history) for i in live]
            t = self.net.encode(views)
            _, vlogits = self.net.model(*(torch.from_numpy(x) for x in t))
            wins = torch.softmax(vlogits, -1)[:, 0]
            for k, i in enumerate(live):
                out[i] = wins[k].item()
        return out


def collect(net: NeuralAgent, opponent: Agent, rules: Rules, sizes=A.TABLE_SIZES,
            games_per_size: int = 1500, seed: int = 10_000,
            policy: str | None = None) -> tuple[KingRecords, dict[int, float]]:
    """Play ``net`` in one seat (rotating) against a field of ``opponent``; every king decision
    it makes, and its relative win rate by table size (on the arena's deals)."""
    rec = KingRecorder(net, rules, policy)
    rel = {}
    for n in sizes:
        games, seats = [], []
        for i in range(games_per_size):
            c = i % n
            games.append(Game(rules, n, seed=seed + 1000 * n + i))
            seats.append([rec if p == c else opponent for p in range(n)])
        play(games, seats)
        rel[n] = n * sum(g.shares[i % n] for i, g in enumerate(games)) / len(games)
    return rec.rec, rel


def probe(x: np.ndarray, y: np.ndarray, folds: int = 5, l2: float = 1e-2,
          regress: bool = False, seed: int = 0) -> float:
    """Cross-validated linear probe: accuracy (logistic) or R² (ridge, ``regress``)."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(y))
    parts = np.array_split(order, folds)
    hits, sse, sst = 0.0, 0.0, 0.0
    for f in range(folds):
        te = parts[f]
        tr = np.concatenate([parts[j] for j in range(folds) if j != f])
        mu, sd = x[tr].mean(0), x[tr].std(0) + 1e-6
        xtr = torch.tensor((x[tr] - mu) / sd, dtype=torch.float64)
        xte = torch.tensor((x[te] - mu) / sd, dtype=torch.float64)
        xtr = torch.cat([xtr, torch.ones(len(tr), 1, dtype=torch.float64)], 1)
        xte = torch.cat([xte, torch.ones(len(te), 1, dtype=torch.float64)], 1)
        ytr = torch.tensor(y[tr], dtype=torch.float64)
        if regress:
            reg = l2 * len(tr) * torch.eye(xtr.shape[1], dtype=torch.float64)
            reg[-1, -1] = 0
            w = torch.linalg.solve(xtr.T @ xtr + reg, xtr.T @ ytr)
            pred = (xte @ w).numpy()
            sse += float(((y[te] - pred) ** 2).sum())
            sst += float(((y[te] - y[tr].mean()) ** 2).sum())
            continue
        w = torch.zeros(xtr.shape[1], dtype=torch.float64, requires_grad=True)
        opt = torch.optim.LBFGS([w], max_iter=200, line_search_fn="strong_wolfe")

        def closure(w=w, xtr=xtr, ytr=ytr, opt=opt):
            opt.zero_grad()
            loss = torch.nn.functional.binary_cross_entropy_with_logits(xtr @ w, ytr)
            loss = loss + l2 * (w[:-1] ** 2).sum()
            loss.backward()
            return loss

        opt.step(closure)
        with torch.no_grad():
            hits += float(((xte @ w > 0).numpy() == (y[te] > 0.5)).sum())
    return 1 - sse / sst if regress else hits / len(y)


def report(rec: KingRecords) -> dict:
    a = rec.arrays()
    d = a["looked"] - a["own"]
    lower = (d < 0).astype(float)
    out: dict = {"decisions": len(rec)}
    buckets = {"lower": d < 0, "equal": d == 0, "higher": d > 0}
    out["behaviour"] = {
        k: {"decisions": int(m.sum()),
            "p_swap": float(a["p_swap"][m].mean()) if m.any() else None,
            "swapped": float(a["swapped"][m].mean()) if m.any() else None,
            "value_prefers_swap": float((a["v_swap"] > a["v_keep"])[m].mean()) if m.any()
            else None,
            "value_gap": float((a["v_swap"] - a["v_keep"])[m].mean()) if m.any() else None}
        for k, m in buckets.items()}
    decided = d != 0
    out["value_head_right"] = float(((a["v_swap"] > a["v_keep"]) == (d < 0))[decided].mean())
    out["policy_right"] = float(((a["p_swap"] > 0.5) == (d < 0))[decided].mean())
    ld = lower[decided]
    out["majority_decided"] = float(max(ld.mean(), 1 - ld.mean()))
    out["majority"] = float(max(lower.mean(), 1 - lower.mean()))  # the probes' baseline
    layers = a["layers"]                                  # [N, L+1, d]
    names = ["input"] + [f"layer {i + 1}" for i in range(layers.shape[1] - 1)]
    out["probe_global"] = {
        nm: {"lower_acc": probe(layers[:, i], lower),
             "diff_r2": probe(layers[:, i], d.astype(float), regress=True)}
        for i, nm in enumerate(names)}
    tok = a["tokens"]                                     # [N, 2, d]
    both = tok.reshape(len(tok), -1)
    out["probe_tokens"] = {
        "own value r2 (own token)": probe(tok[:, 0], a["own"].astype(float), regress=True),
        "looked value r2 (looked token)": probe(tok[:, 1], a["looked"].astype(float), regress=True),
        "lower acc (both tokens)": probe(both, lower),
        "diff r2 (both tokens)": probe(both, d.astype(float), regress=True),
    }
    return out


def format_report(r: dict) -> str:
    lines = [f"king decisions: {r['decisions']}", "",
             "  card looked at   decisions  P(swap)  swapped  value prefers swap  value gap"]
    for k, b in r["behaviour"].items():
        if not b["decisions"]:
            continue
        lines.append(f"  {k:<15} {b['decisions']:>10}  {b['p_swap']:>7.1%}  {b['swapped']:>7.1%}"
                     f"  {b['value_prefers_swap']:>18.1%}  {b['value_gap']:>+9.4f}")
    lines += ["", f"  right (lower vs higher; equal left out): policy {r['policy_right']:.1%}, "
              f"value head {r['value_head_right']:.1%}, majority class {r['majority_decided']:.1%}",
              "", f"  probes (5-fold; 'lower' majority class {r['majority']:.1%})",
              "  probe on the global token   'lower' accuracy   difference R²"]
    for nm, p in r["probe_global"].items():
        lines.append(f"  {nm:<26} {p['lower_acc']:>17.1%}   {p['diff_r2']:>13.3f}")
    lines.append("")
    for nm, val in r["probe_tokens"].items():
        lines.append(f"  {nm:<32} {val:.3f}")
    return "\n".join(lines)
