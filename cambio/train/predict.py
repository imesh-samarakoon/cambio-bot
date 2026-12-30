"""Card prediction (ROADMAP 3.23, a side project): a network trained only to say what each
hidden card is, to see how far the information a player has can go.

The input is what a playing network reads (one player's View: the discard pile's counts, every
card it remembers, each seat's move history, who has looked at which card) through the same
trunk (``CambioNet`` with its belief head). Training is supervised: the true card at every
position is known at every step, so every row grades every prediction it makes.

Games are played by fixed agents (``careful`` at every seat by default) at 6 players, so the
predictions learn how those agents play. At each decision each player's view is kept with
probability ``keep``: a row is one player's view at one moment, and its targets are the true
class (15: joker, A..Q, black king, red king) of every card on the table that player does not
know. Data is fresh every iteration (workers play the next batch while the learner trains on
this one), so no row is seen twice.

Yardsticks on a fixed held-out set: the deck prior (each class's share of a fresh deck), and
exact card counting (the classes of the cards that player has not seen, the same distribution
at every hidden position). The net can beat counting only by reading behaviour: who kept,
swapped, slammed, or looked at which card.
"""

from __future__ import annotations

import json
import math
import random
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field, fields
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch
import yaml

from cambio.agents.base import Agent
from cambio.agents.specs import make_agent
from cambio.env.encode import (
    N_TOKENS,
    S_CLS,
    SLOT_DIM,
    HistLayout,
    encode_batch,
    hist_turns,
    truth,
)
from cambio.env.runner import play
from cambio.game import Game, cards, load_rules
from cambio.game import actions as A
from cambio.nn.model import CambioNet, NetConfig, load_state
from cambio.train.ppo import _device
from cambio.train.rollout import _init_worker

UNKNOWN = S_CLS + cards.N_CLASSES  # the slot token's "unknown card" flag
# the breakdown of every score: whose card, and whether anyone has looked at it since it arrived
CLASS_NAMES = ["Jk", "A", *map(str, range(2, 11)), "J", "Q", "Kblk", "Kred"]
GROUPS = ("own, looked at", "own, unlooked", "other, looked at", "other, unlooked")


@dataclass
class PredictConfig:
    name: str = "predict"
    rules: str = "standard"
    rules_overrides: dict = field(default_factory=dict)
    players: int | list[int] = 6  # a list: each game's size drawn from it
    agents: list[str] = field(default_factory=lambda: ["careful"])  # each seat: one, at random
    memory: int | None = None
    net: dict = field(default_factory=lambda: {"d_model": 128, "layers": 4, "heads": 4,
                                               "history": 6})
    iterations: int = 2000
    games_per_iter: int = 256
    keep: float = 0.25        # chance each player's view is kept at each decision
    workers: int = 6
    lr: float = 3e-4
    min_lr_frac: float = 0.1  # cosine decay to lr * this at the last iteration
    warmup: int = 20          # iterations of linear warmup
    weight_decay: float = 0.01
    minibatch: int = 1024
    eval_every: int = 25
    eval_games: int = 200
    seed: int = 0
    device: str = "auto"

    def net_config(self) -> NetConfig:
        return NetConfig(**{**self.net, "belief": True})

    def as_dict(self) -> dict:
        return asdict(self)


def load_config(path, **overrides) -> PredictConfig:
    raw = yaml.safe_load(Path(path).read_text()) or {}
    raw.update({k: v for k, v in overrides.items() if v is not None})
    return PredictConfig(**raw)


# ------------------------------------------------------------------ data


def deck_prior(rules) -> np.ndarray:
    """Each class's share of a fresh deck."""
    p = np.zeros(cards.N_CLASSES)
    for c in cards.make_deck(rules.num_decks, rules.jokers_per_deck):
        p[cards.card_class(c)] += 1
    return p / p.sum()


def counting(g: Game, p: int) -> np.ndarray:
    """Exact card counting: the classes of the cards p has not seen, as a distribution."""
    from cambio.human import unseen

    left = unseen(g, p)
    out = np.zeros(cards.N_CLASSES)
    for k, n in left.items():
        out[k] = n
    s = out.sum()
    return out / s if s else np.full(cards.N_CLASSES, 1 / cards.N_CLASSES)


class Recorder(Agent):
    """Plays every seat through that seat's own agent and, before each decision, keeps each
    player's view (with probability ``keep``), the true cards and the counting distribution."""

    name = "recorder"

    def __init__(self, seat_agents: list[list[Agent]], values, history, keep: float, seed: int,
                 at_call: bool = False):
        self.seat_agents = seat_agents
        # at_call: instead, every player's view once a game, at the first decision after
        # Cambio is called (games with no call give no rows)
        self.at_call, self.called = at_call, set()
        self.values = values
        self.hist = history
        self.keep = keep
        self.rng = random.Random(seed)
        self.history = any(getattr(a, "history", False) for row in seat_agents for a in row)
        self.views, self.cards, self.count, self.where = [], [], [], []
        self.caller = []  # the caller's seat relative to each view's player (-1: none yet)

    def bind(self, games):
        self.games = games
        for a in {id(a): a for row in self.seat_agents for a in row}.values():
            if hasattr(a, "bind"):
                a.bind(games)

    def act_batch(self, views, ctx):
        for gi, _ in ctx:
            g = self.games[gi]
            if self.at_call:
                if g.caller < 0 or gi in self.called:
                    continue
                self.called.add(gi)
            for p in range(g.n):
                if self.at_call or self.rng.random() < self.keep:
                    self.views.append(g.view(p, history=True))
                    self.cards.append(truth(g, p, self.values)[0])
                    self.count.append(counting(g, p))
                    self.where.append((gi, p))
                    self.caller.append(g.rel(g.caller, p) if g.caller >= 0 else -1)
        out = [0] * len(views)
        groups: dict[int, tuple[Agent, list[int]]] = {}
        for i, (gi, seat) in enumerate(ctx):
            a = self.seat_agents[gi][seat]
            groups.setdefault(id(a), (a, []))[1].append(i)
        for a, idx in groups.values():
            for i, act in zip(idx, a.act_batch([views[i] for i in idx], [ctx[i] for i in idx]),
                              strict=True):
                out[i] = act
        return out


def generate(task: dict) -> dict:
    """Play ``task["games"]`` games and return the kept rows as arrays (float16 inputs)."""
    known = {f.name for f in fields(PredictConfig)}
    cfg = PredictConfig(**{k: v for k, v in task["cfg"].items() if k in known})
    rules = load_rules(cfg.rules, **cfg.rules_overrides)
    rng = random.Random(task["seed"])
    pool = [make_agent(s, rules, seed=task["seed"] + i) for i, s in enumerate(cfg.agents)]
    sizes = cfg.players if isinstance(cfg.players, list) else [cfg.players]
    games = [Game(rules, rng.choice(sizes), seed=rng.getrandbits(48), memory=cfg.memory)
             for _ in range(task["games"])]
    seats = [[rng.choice(pool) for _ in range(g.n)] for g in games]
    history = cfg.net.get("history", 6)
    rec = Recorder(seats, rules.values, history, task.get("keep", cfg.keep), task["seed"],
                   at_call=task.get("at_call", False))
    play(games, [[rec] * g.n for g in games])
    slots, glob, _, n = encode_batch(rec.views, rules.values, history=history)
    # the outcome from each view's seat: win shares by relative seat (0 where absent)
    shares = np.zeros((len(rec.views), A.MAX_SEATS), dtype=np.float32)
    for i, (gi, p) in enumerate(rec.where):
        g = games[gi]
        for rs in range(g.n):
            shares[i, rs] = g.shares[(p + rs) % g.n]
    return {"slots": slots.astype(np.float16), "glob": glob.astype(np.float16),
            "n": n.astype(np.int8), "cards": np.stack(rec.cards).astype(np.int8),
            "count": np.stack(rec.count).astype(np.float32), "shares": shares,
            "turn": np.array([v.turn for v in rec.views], dtype=np.int16),
            "caller": np.array(rec.caller, dtype=np.int8)}


def concat(parts: list[dict]) -> dict:
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def groups_of(slots: torch.Tensor, history) -> torch.Tensor:
    """[B, N_TOKENS] index into GROUPS: own card or another seat's, looked at by anyone or not."""
    lay = HistLayout(hist_turns(history))
    seen = slots[..., SLOT_DIM + lay.seen: SLOT_DIM + lay.seen + A.MAX_SEATS].amax(-1) > 0
    own = (torch.arange(N_TOKENS, device=slots.device) < A.MAX_SLOTS).unsqueeze(0)
    return (~own).long() * 2 + (~seen).long()


# ------------------------------------------------------------------ the model's side


def card_logits(model: CambioNet, b: dict) -> torch.Tensor:
    """[B, N_TOKENS, N_CLASSES] class logits at every position."""
    slots = b["slots"].float()
    mask = torch.ones(slots.shape[0], A.N_ACTIONS, dtype=torch.bool, device=slots.device)
    out = model(slots, b["glob"].float(), mask, b["n"].long(), return_belief=True)
    return out[2][0]


def hidden(b: dict) -> torch.Tensor:
    """[B, N_TOKENS] positions with a card the player does not know: what is graded."""
    return (b["cards"] >= 0) & (b["slots"][..., UNKNOWN] > 0)


def to_device(data: dict, idx, device) -> dict:
    return {k: torch.from_numpy(v[idx]).to(device) for k, v in data.items()}


@torch.no_grad()
def evaluate(model: CambioNet, data: dict, prior: np.ndarray, device, history,
             chunk: int = 2048) -> dict:
    """Mean log loss (nats per hidden card) and accuracy of the net, card counting and the deck
    prior, overall and by GROUPS; and the net's calibration (expected calibration error of its
    top class, 10 bins)."""
    model.eval()
    k = len(GROUPS)
    sums = {m: np.zeros(k) for m in ("net", "count", "prior", "net_acc", "count_acc", "n")}
    bins = np.zeros((10, 3))  # per bin: count, sum of confidence, sum of correct
    per_n = np.zeros((A.MAX_SEATS + 1, 4))  # by table size: cards, net, count nats, net hits
    bins_n = np.zeros((A.MAX_SEATS + 1, 10, 3))
    logprior = torch.log(torch.tensor(prior, dtype=torch.float32, device=device))
    for s in range(0, len(data["n"]), chunk):
        b = to_device(data, slice(s, s + chunk), device)
        sel = hidden(b)
        if not sel.any():
            continue
        target = b["cards"][sel].long()
        grp = groups_of(b["slots"], history)[sel]
        logp = torch.log_softmax(card_logits(model, b)[sel], -1)
        count = b["count"].unsqueeze(1).expand(-1, N_TOKENS, -1)[sel]
        net_nll = -logp.gather(1, target[:, None]).squeeze(1)
        cnt_nll = -torch.log(count.gather(1, target[:, None]).squeeze(1).clamp(min=1e-6))
        pri_nll = -logprior[target]
        net_hit = (logp.argmax(-1) == target).float()
        # counting's best guess; ties go to the lowest class, as argmax does
        cnt_hit = (count.argmax(-1) == target).float()
        for name, x in (("net", net_nll), ("count", cnt_nll), ("prior", pri_nll),
                        ("net_acc", net_hit), ("count_acc", cnt_hit),
                        ("n", torch.ones_like(net_nll))):
            sums[name] += torch.zeros(k, device=device).index_add_(0, grp, x).cpu().numpy()
        conf = logp.exp().amax(-1)
        bi = (conf * 10).long().clamp(max=9)
        for col, x in enumerate((torch.ones_like(conf), conf, net_hit)):
            bins[:, col] += torch.zeros(10, device=device).index_add_(0, bi, x).cpu().numpy()
        size = b["n"].long().unsqueeze(1).expand(-1, N_TOKENS)[sel]
        for col, x in enumerate((torch.ones_like(conf), net_nll, cnt_nll, net_hit)):
            per_n[:, col] += torch.zeros(A.MAX_SEATS + 1, device=device).index_add_(
                0, size, x).cpu().numpy()
        cell = size * 10 + bi
        for col, x in enumerate((torch.ones_like(conf), conf, net_hit)):
            bins_n[..., col] += torch.zeros((A.MAX_SEATS + 1) * 10, device=device).index_add_(
                0, cell, x).cpu().numpy().reshape(A.MAX_SEATS + 1, 10)
    model.train()
    n = sums["n"]
    out = {"cards": int(n.sum())}
    for name in ("net", "count", "prior", "net_acc", "count_acc"):
        out[name] = float(sums[name].sum() / max(n.sum(), 1))
        out[name + "_by"] = [float(x / m) if m else None for x, m in zip(sums[name], n,
                                                                         strict=True)]
    out["n_by"] = [int(x) for x in n]
    used = bins[:, 0] > 0
    out["ece"] = float(np.abs(bins[used, 1] - bins[used, 2]).sum() / max(bins[:, 0].sum(), 1))
    out["by_n"] = {
        int(k): {"cards": int(per_n[k, 0]), "net": float(per_n[k, 1] / per_n[k, 0]),
                 "count": float(per_n[k, 2] / per_n[k, 0]),
                 "net_acc": float(per_n[k, 3] / per_n[k, 0]),
                 "ece": float(np.abs(bins_n[k, :, 1] - bins_n[k, :, 2]).sum() / per_n[k, 0])}
        for k in range(A.MAX_SEATS + 1) if per_n[k, 0]}
    return out


def report(m: dict) -> str:
    """The evaluation as a table: nats per hidden card (lower is better) and accuracy."""
    bits = (m["count"] - m["net"]) / math.log(2)
    lines = [f"{'':22} {'cards':>8} {'prior':>7} {'count':>7} {'net':>7}   "
             f"{'acc cnt':>7} {'acc net':>7}"]
    rows = [("all", m["cards"], m["prior"], m["count"], m["net"], m["count_acc"], m["net_acc"])]
    for i, gname in enumerate(GROUPS):
        if m["n_by"][i]:
            rows.append((gname, m["n_by"][i], m["prior_by"][i], m["count_by"][i], m["net_by"][i],
                         m["count_acc_by"][i], m["net_acc_by"][i]))
    for name, n, pr, ct, nt, ca, na in rows:
        lines.append(f"{name:22} {n:>8,} {pr:>7.3f} {ct:>7.3f} {nt:>7.3f}   {ca:>7.1%} {na:>7.1%}")
    by_n = m.get("by_n") or {}
    if len(by_n) > 1:
        lines.append(f"{'':22} {'cards':>8} {'':>7} {'count':>7} {'net':>7}   {'':>7} "
                     f"{'acc net':>7}   calib.")
        for k, d in sorted(by_n.items()):
            lines.append(f"{f'{k} players':22} {d['cards']:>8,} {'':>7} {d['count']:>7.3f} "
                         f"{d['net']:>7.3f}   {'':>7} {d['net_acc']:>7.1%}   {d['ece']:.3f}")
    lines.append(f"log loss in nats per hidden card; the net is {bits:+.3f} bits/card better than "
                 f"counting; calibration error {m['ece']:.3f}")
    return "\n".join(lines)


# ------------------------------------------------------------------ training


def _lr(cfg: PredictConfig, it: int) -> float:
    if it < cfg.warmup:
        return cfg.lr * (it + 1) / cfg.warmup
    t = (it - cfg.warmup) / max(cfg.iterations - cfg.warmup, 1)
    return cfg.lr * (cfg.min_lr_frac + (1 - cfg.min_lr_frac) * 0.5 * (1 + math.cos(math.pi * t)))


class CardTask:
    """What ``fit`` trains here: the belief card head, cross-entropy on every hidden card."""

    kind = "predict"

    def __init__(self, cfg: PredictConfig, rules, device):
        self.prior, self.device = deck_prior(rules), device
        self.history = cfg.net.get("history", 6)

    def loss(self, model, b):
        sel = hidden(b)
        if not sel.any():
            return None
        lg = card_logits(model, b)[sel]
        target = b["cards"][sel].long()
        loss = torch.nn.functional.cross_entropy(lg, target)
        m = int(sel.sum())
        return loss, {"n": m, "loss": loss.item() * m,
                      "hit": float((lg.argmax(-1) == target).float().sum())}

    def summary(self, t: dict) -> dict:
        n = max(t.get("n", 0), 1)
        return {"loss": t.get("loss", 0) / n, "acc": t.get("hit", 0) / n, "cards": int(n)}

    def evaluate(self, model, data) -> dict:
        return evaluate(model, data, self.prior, self.device, self.history)

    def line(self, rec: dict, ev: dict) -> str:
        return (f"train {rec['loss']:.3f}  eval net {ev['net']:.3f} vs count {ev['count']:.3f} "
                f"(prior {ev['prior']:.3f})  acc {ev['net_acc']:.1%} vs {ev['count_acc']:.1%}  "
                f"ece {ev['ece']:.3f}")


def fit(cfg: PredictConfig, model: CambioNet, task, out_root: str = "runs",
        resume: str | None = None, say=print, device=None) -> Path:
    """The supervised loop both the card predictor and the win model (``winprob``) train with:
    workers play fresh games (``generate``) while the learner trains on the last batch; a fixed
    held-out set scored by ``task.evaluate`` every ``eval_every`` iterations, then a checkpoint."""
    from cambio.stamp import stamp

    rules = load_rules(cfg.rules, **cfg.rules_overrides)
    device = device or _device(cfg.device)
    out = Path(out_root) / cfg.name
    out.mkdir(parents=True, exist_ok=True)
    model.trunk_rows = 1024
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    start = 0
    if resume:
        ck = torch.load(resume, map_location=device, weights_only=False)
        model.load_state_dict(ck["state"])
        opt.load_state_dict(ck["opt"])
        start = ck["iteration"]
    s = stamp(rules, cfg.as_dict(), kind=task.kind)
    with open(out / "run.json", "a") as f:
        f.write(json.dumps(s) + "\n")
    cdict = cfg.as_dict()

    ex = ProcessPoolExecutor(max_workers=cfg.workers, mp_context=get_context("spawn"),
                             initializer=_init_worker)
    per = -(-cfg.games_per_iter // cfg.workers)

    def submit(it: int):
        return [ex.submit(generate, {"cfg": cdict, "seed": cfg.seed * 1_000_003 + it * 97 + w,
                                     "games": per}) for w in range(cfg.workers)]

    say(f"evaluation set: {cfg.eval_games} games")
    eval_set = concat(list(ex.map(generate, [
        {"cfg": cdict, "seed": 10**9 + cfg.seed * 1000 + w, "games": -(-cfg.eval_games // 8)}
        for w in range(8)])))
    say(f"  {len(eval_set['n']):,} views, {int((eval_set['cards'] >= 0).sum()):,} cards; "
        f"{sum(p.numel() for p in params):,} trained parameters on {device}")
    nxt = submit(start)
    try:
        with open(out / "metrics.jsonl", "a") as log:
            for it in range(start, cfg.iterations):
                t0 = time.perf_counter()
                data = concat([f.result() for f in nxt])
                t_wait = time.perf_counter() - t0
                if it + 1 < cfg.iterations:
                    nxt = submit(it + 1)
                for gr in opt.param_groups:
                    gr["lr"] = _lr(cfg, it)
                perm = np.random.default_rng(it).permutation(len(data["n"]))
                tot: dict = {}
                for s0 in range(0, len(perm), cfg.minibatch):
                    b = to_device(data, perm[s0: s0 + cfg.minibatch], device)
                    got = task.loss(model, b)
                    if got is None:
                        continue
                    loss, stats = got
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(params, 1.0)
                    opt.step()
                    for k, v in stats.items():
                        tot[k] = tot.get(k, 0) + v
                rec = {"iteration": it + 1, **task.summary(tot), "views": len(perm),
                       "lr": _lr(cfg, it), "wait_s": t_wait, "iter_s": time.perf_counter() - t0}
                done = it + 1
                if done % cfg.eval_every == 0 or done == cfg.iterations:
                    ev = task.evaluate(model, eval_set)
                    rec["eval"] = ev
                    say(f"[{done}] {task.line(rec, ev)}  {rec['iter_s']:.1f}s/iter")
                    ck = {"config": model.config_dict(), "state": model.state_dict(),
                          "opt": opt.state_dict(), "iteration": done, task.kind: cdict,
                          "stamp": s}
                    torch.save(ck, out / "latest.pt.part")
                    (out / "latest.pt.part").replace(out / "latest.pt")
                log.write(json.dumps(rec) + "\n")
                log.flush()
    finally:
        ex.shutdown(cancel_futures=True)
    return out


def train(cfg: PredictConfig, out_root: str = "runs", resume: str | None = None,
          say=print) -> Path:
    rules = load_rules(cfg.rules, **cfg.rules_overrides)
    device = _device(cfg.device)
    torch.manual_seed(cfg.seed)
    model = CambioNet(cfg.net_config()).to(device)
    return fit(cfg, model, CardTask(cfg, rules, device), out_root, resume, say, device)


def load(path, device="cpu") -> tuple[CambioNet, PredictConfig]:
    ck = torch.load(path, map_location=device, weights_only=False)
    cfg = PredictConfig(**ck["predict"])
    model = CambioNet(cfg.net_config()).to(device)
    load_state(model, ck["state"])
    model.eval()
    return model, cfg


def eval_checkpoint(path, games: int = 400, seed: int = 12345, device: str = "auto",
                    agents: list[str] | None = None, players: list[int] | None = None) -> dict:
    """Score a checkpoint on fresh games (``agents``: who plays them, ``players``: the table
    sizes; default its own)."""
    device = _device(device)
    model, cfg = load(path, device)
    if agents:
        cfg.agents = agents
    if players:
        cfg.players = players
    data = generate({"cfg": cfg.as_dict(), "seed": seed, "games": games})
    rules = load_rules(cfg.rules, **cfg.rules_overrides)
    return evaluate(model, data, deck_prior(rules), device, cfg.net.get("history", 6))


def show(path, seed: int = 0, seat: int = 0, say=print) -> None:
    """One game from ``seat``'s side: at each of its turns, every card it does not know, the
    truth, the net's top three classes and counting's chance of the truth."""
    model, cfg = load(path)
    rules = load_rules(cfg.rules, **cfg.rules_overrides)
    history = cfg.net.get("history", 6)
    pool = [make_agent(s, rules, seed=seed + i) for i, s in enumerate(cfg.agents)]
    rng = random.Random(seed)
    g = Game(rules, cfg.players, seed=rng.getrandbits(48), memory=cfg.memory)
    seats = [rng.choice(pool) for _ in range(cfg.players)]
    names = CLASS_NAMES
    last = -1
    while not g.over:
        if g.current == seat and g.turns != last and g.phase.name == "TURN_START":
            last = g.turns
            v = g.view(seat, history=True)
            slots, glob, _, n = encode_batch([v], rules.values, history=history)
            t = truth(g, seat, rules.values)[0]
            b = {"slots": torch.from_numpy(slots), "glob": torch.from_numpy(glob),
                 "n": torch.from_numpy(n), "cards": torch.from_numpy(t)[None]}
            with torch.no_grad():
                p = torch.softmax(card_logits(model, b)[0], -1).numpy()
            cnt = counting(g, seat)
            sel = hidden(b)[0].numpy()
            say(f"\n-- turn {g.turns}: seat {seat}'s view, {int(sel.sum())} hidden cards")
            for i in np.flatnonzero(sel):
                rs, sl = divmod(int(i), A.MAX_SLOTS)
                top = np.argsort(-p[i])[:3]
                guess = "  ".join(f"{names[k]:>4} {p[i, k]:4.0%}" for k in top)
                say(f"  seat +{rs} slot {sl}: truth {names[int(t[i])]:>4}   net {guess}   "
                    f"P(truth) net {p[i, t[i]]:4.0%} count {cnt[t[i]]:4.0%}")
        g.step(seats[g.actor].act_batch([g.view(g.actor)], [(0, g.actor)])[0])


# ------------------------------------------------------------------ reading a live table


def next_card(left: np.ndarray, hidden_probs: list[np.ndarray], deck_size: int) -> np.ndarray:
    """What the next card off the deck may be, given the unseen cards by class (``left``,
    counts) and a prediction for every face-down card on the table: what is unseen and not
    expected on the table is expected in the deck. With no predictions this is counting."""
    rest = left.astype(float) - (np.sum(hidden_probs, axis=0) if hidden_probs else 0)
    rest = np.clip(rest, 0, None)
    if deck_size <= 0 or rest.sum() <= 0:
        return left / max(left.sum(), 1)
    return rest / rest.sum()


def read_table(model: CambioNet | None, g: Game, p: int, history=6) -> tuple[dict, np.ndarray]:
    """From seat p's knowledge only: {(owner, slot): class distribution} for every card on the
    table p does not know, and the next draw's distribution. ``model`` None: card counting."""
    from cambio.human import next_draw, unseen

    v = g.view(p, history=bool(model))
    left = np.zeros(cards.N_CLASSES)
    for k, c in unseen(g, p).items():
        left[k] = c
    count = left / max(left.sum(), 1)
    out: dict = {}
    probs = None
    if model is not None:
        slots, glob, _, n = encode_batch([v], g.rules.values, history=history)
        b = {"slots": torch.from_numpy(slots), "glob": torch.from_numpy(glob),
             "n": torch.from_numpy(n)}
        with torch.no_grad():
            probs = torch.softmax(card_logits(model, b)[0], -1).numpy()
    for rs in range(g.n):
        for s, occ in enumerate(v.occupied[rs]):
            if occ and (rs, s) not in v.memory:
                out[((p + rs) % g.n, s)] = probs[rs * A.MAX_SLOTS + s] if probs is not None \
                    else count
    if not g.deck:   # out: the reshuffled discard, known exactly
        nd = np.zeros(cards.N_CLASSES)
        for k, c in next_draw(g, p).items():
            nd[k] = c
        return out, nd / max(nd.sum(), 1)
    return out, next_card(left, list(out.values()) if probs is not None else [], len(g.deck))
