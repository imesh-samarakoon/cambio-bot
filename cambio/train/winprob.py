"""The win model (ROADMAP 3.25): from what one player knows, each player's chance of winning.

It only predicts: it never plays. Its input is one player's View (the cards it knows, its own
and others', the discard pile's counts, every seat's move history) plus the card predictor's
distribution for every card it does not know (``cambio predict``, 3.23; ``card_probs`` on the
net's slot tokens). Its output is the value head of a ``CambioNet``: a distribution over the
seats of who wins, seen from the viewer (relative seat 0 is you). It is trained on the games'
outcomes, supervised, with the card predictor's loop (``predict.fit``) on fresh games by careful
at 2 to 6 players. ``predictor: null`` trains the same net without the card predictor's input,
to see what that input adds.

Scored on a fixed held-out set against the chance baseline (1/n each): log loss of the winner
distribution, log loss and Brier score of your own chance, how often its favourite wins, and its
calibration; by table size and by round.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import yaml

from cambio.env.encode import S_OCC, encode_batch
from cambio.game import Game
from cambio.game import actions as A
from cambio.nn.model import CambioNet, NetConfig, load_state
from cambio.train import predict as P
from cambio.train.ppo import _device

ROUNDS = ("round 1", "round 2", "round 3", "round 4+")


@dataclass
class WinConfig(P.PredictConfig):
    name: str = "winprob"
    players: int | list[int] = field(default_factory=lambda: [2, 3, 4, 5, 6])
    predictor: str | None = "runs/predict-6p/latest.pt"   # None: no card predictor input
    iterations: int = 2000

    def net_config(self) -> NetConfig:
        return NetConfig(**{**self.net, "card_probs": bool(self.predictor)})


def load_config(path, **overrides) -> WinConfig:
    raw = yaml.safe_load(Path(path).read_text()) or {}
    raw.update({k: v for k, v in overrides.items() if v is not None})
    return WinConfig(**raw)


def unknown(slots: torch.Tensor) -> torch.Tensor:
    """[B, N_TOKENS] positions holding a card the viewer does not know (from the input only)."""
    return (slots[..., S_OCC] > 0) & (slots[..., P.UNKNOWN] > 0)


class Win:
    """A win model with the card predictor it reads (None without one)."""

    def __init__(self, model: CambioNet, cfg: WinConfig, predictor: CambioNet | None):
        self.model, self.cfg, self.predictor = model, cfg, predictor
        # the table sizes it was trained at: elsewhere its chances are a guess
        self.sizes = set(cfg.players if isinstance(cfg.players, list) else [cfg.players])

    def card_probs(self, b: dict) -> torch.Tensor | None:
        if self.predictor is None:
            return None
        with torch.no_grad():
            p = torch.softmax(P.card_logits(self.predictor, b), -1)
        return p * unknown(b["slots"]).unsqueeze(-1)

    def logits(self, b: dict) -> torch.Tensor:
        """[B, MAX_SEATS] who-wins logits by relative seat (absent seats -1e9)."""
        slots = b["slots"].float()
        mask = torch.ones(slots.shape[0], A.N_ACTIONS, dtype=torch.bool, device=slots.device)
        return self.model(slots, b["glob"].float(), mask, b["n"].long(),
                          card_probs=self.card_probs(b))[1]


def _load_predictor(path, device) -> CambioNet | None:
    if not path:
        return None
    model, _ = P.load(path, device)
    model.requires_grad_(False)
    return model


class WinTask:
    kind = "winprob"

    def __init__(self, win: Win, device):
        self.win, self.device = win, device

    def loss(self, model, b):
        logp = torch.log_softmax(self.win.logits(b), -1)
        target = b["shares"]
        loss = -(target * logp.clamp(min=-1e4)).sum(-1).mean()
        m = target.shape[0]
        return loss, {"n": m, "loss": loss.item() * m}

    def summary(self, t: dict) -> dict:
        return {"loss": t.get("loss", 0) / max(t.get("n", 0), 1)}

    def evaluate(self, model, data) -> dict:
        return evaluate(self.win, data, self.device)

    def line(self, rec: dict, ev: dict) -> str:
        return (f"train {rec['loss']:.4f}  eval {ev['seat_ll']:.4f} vs chance {ev['seat_ll0']:.4f}"
                f"  favourite wins {ev['fav']:.1%} vs {ev['fav0']:.1%}  ece {ev['ece']:.3f}")


@torch.no_grad()
def evaluate(win: Win, data: dict, device, chunk: int = 2048) -> dict:
    """Over every view: log loss of who wins (nats) and of your own chance (binary, soft label:
    a tie's share), its Brier score, how often the favourite wins, each against chance (1/n);
    by table size and by round; and the calibration of your own chance (10 bins)."""
    win.model.eval()
    keys = ("seat_ll", "seat_ll0", "me_ll", "me_ll0", "brier", "brier0", "fav", "fav0", "n")
    by_n = {n: dict.fromkeys(keys, 0.0) for n in range(2, A.MAX_SEATS + 1)}
    by_r = {r: dict.fromkeys(keys, 0.0) for r in range(len(ROUNDS))}
    tot = dict.fromkeys(keys, 0.0)
    bins = np.zeros((10, 3))
    for s in range(0, len(data["n"]), chunk):
        b = P.to_device(data, slice(s, s + chunk), device)
        p = torch.softmax(win.logits(b), -1).cpu().double()   # MPS has no float64
        sh = b["shares"].cpu().double()
        n = b["n"].cpu().long()
        nf = n.double()
        logp = torch.log(p.clamp(min=1e-9))
        pm, sm = p[:, 0].clamp(1e-9, 1 - 1e-9), sh[:, 0]
        best = sh.max(-1).values
        fav_hit = sh.gather(1, p.argmax(-1, keepdim=True)).squeeze(1) == best
        rows = {
            "seat_ll": -(sh * logp).sum(-1), "seat_ll0": torch.log(nf),
            "me_ll": -(sm * torch.log(pm) + (1 - sm) * torch.log(1 - pm)),
            "me_ll0": -(sm * torch.log(1 / nf) + (1 - sm) * torch.log(1 - 1 / nf)),
            "brier": (pm - sm) ** 2, "brier0": (1 / nf - sm) ** 2,
            "fav": fav_hit.double(), "fav0": (sh > 0).sum(-1).double() / nf,
            "n": torch.ones_like(nf),
        }
        rnd = (b["turn"].cpu().long() // n).clamp(max=len(ROUNDS) - 1)
        for k, v in rows.items():
            v = v.cpu().numpy()
            tot[k] += v.sum()
            for size in by_n:
                by_n[size][k] += v[(n == size).cpu().numpy()].sum()
            for r in by_r:
                by_r[r][k] += v[(rnd == r).cpu().numpy()].sum()
        bi = (pm * 10).long().clamp(max=9).cpu().numpy()
        for col, x in enumerate((np.ones(len(bi)), pm.cpu().numpy(), sm.cpu().numpy())):
            np.add.at(bins[:, col], bi, x)
    win.model.train()

    def mean(d):
        m = max(d["n"], 1)
        return {k: (d[k] / m if k != "n" else int(d[k])) for k in keys}

    out = mean(tot)
    out["by_n"] = {str(k): mean(v) for k, v in by_n.items() if v["n"]}
    out["by_round"] = {ROUNDS[k]: mean(v) for k, v in by_r.items() if v["n"]}
    used = bins[:, 0] > 0
    out["ece"] = float(np.abs(bins[used, 1] - bins[used, 2]).sum() / max(bins[:, 0].sum(), 1))
    return out


def report(m: dict) -> str:
    head = (f"{'':12} {'views':>8} {'who wins (nats)':>17} {'your chance (nats)':>19} "
            f"{'Brier':>13} {'favourite wins':>16}")
    sub = f"{'':12} {'':>8} {'chance':>8} {'net':>8} {'chance':>9} {'net':>9} " \
          f"{'chance':>6} {'net':>6} {'chance':>7} {'net':>8}"
    lines = [head, sub]

    def row(name, d):
        return (f"{name:12} {d['n']:>8,} {d['seat_ll0']:>8.4f} {d['seat_ll']:>8.4f} "
                f"{d['me_ll0']:>9.4f} {d['me_ll']:>9.4f} {d['brier0']:>6.3f} {d['brier']:>6.3f} "
                f"{d['fav0']:>7.1%} {d['fav']:>8.1%}")

    lines.append(row("all", m))
    for k, d in m["by_n"].items():
        lines.append(row(f"{k} players", d))
    for k, d in m["by_round"].items():
        lines.append(row(k, d))
    gain = (m["me_ll0"] - m["me_ll"]) / math.log(2)
    lines.append(f"your own chance: {gain:.3f} bits a view better than chance; calibration error "
                 f"{m['ece']:.3f}")
    return "\n".join(lines)


def train(cfg: WinConfig, out_root: str = "runs", resume: str | None = None, say=print) -> Path:
    device = _device(cfg.device)
    torch.manual_seed(cfg.seed)
    model = CambioNet(cfg.net_config()).to(device)
    win = Win(model, cfg, _load_predictor(cfg.predictor, device))
    return P.fit(cfg, model, WinTask(win, device), out_root, resume, say, device)


def load(path, device="cpu") -> Win:
    ck = torch.load(path, map_location=device, weights_only=False)
    cfg = WinConfig(**ck["winprob"])
    model = CambioNet(cfg.net_config()).to(device)
    load_state(model, ck["state"])
    model.eval()
    return Win(model, cfg, _load_predictor(cfg.predictor, device))


def eval_checkpoint(path, games: int = 400, seed: int = 12345, device: str = "auto",
                    players: list[int] | None = None) -> dict:
    device = _device(device)
    win = load(path, device)
    cfg = win.cfg
    if players:
        cfg.players = players
    data = P.generate({"cfg": cfg.as_dict(), "seed": seed, "games": games})
    return evaluate(win, data, device)


VIEWS = ("caller's view", "others' views", "all views")


@torch.no_grad()
def at_call(win: Win, data: dict, device, chunk: int = 2048) -> dict:
    """On rows recorded at the call (``generate(at_call=True)``): how often the net's favourite
    wins, against chance and against always picking the caller, from the caller's own view,
    the others' and all, by table size. A hit is a pick whose share is the best (a tie counts)."""
    win.model.eval()
    probs = []
    for s in range(0, len(data["n"]), chunk):
        b = P.to_device(data, slice(s, s + chunk), device)
        probs.append(torch.softmax(win.logits(b), -1).cpu().numpy())
    p = np.concatenate(probs)
    sh, n, caller = data["shares"], data["n"].astype(int), data["caller"].astype(int)
    rows = np.arange(len(n))
    best = sh.max(1)
    fav = p.argmax(1)
    hit = {"net": sh[rows, fav] == best, "caller": sh[rows, caller] == best,
           "chance": (sh > 0).sum(1) / n, "picks_caller": fav == caller,
           "p_caller": p[rows, caller]}
    view = {VIEWS[0]: caller == 0, VIEWS[1]: caller != 0, VIEWS[2]: np.ones_like(n, bool)}
    out = {"games": int((caller == 0).sum()), "by": {}}
    for vname, vm in view.items():
        for size in [None, *sorted(set(n.tolist()))]:
            m = vm & (n == size) if size else vm
            if m.any():
                out["by"][(vname, size)] = {"views": int(m.sum()),
                                            **{k: float(v[m].mean()) for k, v in hit.items()}}
    return out


def eval_at_call(path, games: int = 1400, seed: int = 12345, device: str = "auto",
                 players: list[int] | None = None) -> dict:
    device = _device(device)
    win = load(path, device)
    cfg = win.cfg
    if players:
        cfg.players = players
    data = P.generate({"cfg": cfg.as_dict(), "seed": seed, "games": games, "at_call": True})
    return at_call(win, data, device)


def report_at_call(m: dict) -> str:
    lines = [f"at the call ({m['games']:,} games with a call): how often each pick wins",
             f"{'':28} {'views':>7} {'chance':>7} {'caller':>7} {'net':>7}   "
             f"{'net picks caller':>16} {'P(caller)':>9}"]
    for (vname, size), d in m["by"].items():
        name = f"{vname}, {size} players" if size else vname
        lines.append(f"{name:28} {d['views']:>7,} {d['chance']:>7.1%} {d['caller']:>7.1%} "
                     f"{d['net']:>7.1%}   {d['picks_caller']:>16.1%} {d['p_caller']:>9.1%}")
    return "\n".join(lines)


def win_chances(win: Win, g: Game, p: int) -> np.ndarray:
    """Each seat's chance of winning (by absolute seat), from seat p's knowledge only."""
    slots, glob, _, n = encode_batch([g.view(p, history=True)], g.rules.values,
                                     history=win.cfg.net.get("history", 6))
    b = {"slots": torch.from_numpy(slots), "glob": torch.from_numpy(glob),
         "n": torch.from_numpy(n)}
    with torch.no_grad():
        rel = torch.softmax(win.logits(b), -1)[0].numpy()
    return np.array([rel[g.rel(q, p)] for q in range(g.n)])

