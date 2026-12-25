"""Decision-time search (ROADMAP 3.6): determinized rollouts for the calls that matter most.

A ``SearchAgent`` plays as its network does, except at two kinds of decision:

- **the king's swap** (KING_DECIDE): swap, or keep;
- **Cambio**, only when ``gate`` is set: at the start of a turn where calling is legal and the
  network gives it at least ``gate`` probability: call, or play on (the network's own choice
  among the rest). Off by default: searching the calls cost what the king's search gained
  (base against careful, one step ahead: 1.13 plain, 1.14 kings only, 1.12 with the calls).

There it scores each option on ``worlds`` determinizations and takes the best. A determinization
keeps everything the searcher knows (its memory, the cards a king just showed it, its held card
if it can see it, the discard pile) and deals every other card at random among the hidden hand
slots and the deck; everyone else's memory follows the cards it names. The options share their
worlds (common random numbers), so the comparison is not swamped by the deal. From each world
the option is played, then every seat plays on with the network for ``depth`` decisions, and the
searcher's share is read from the value head there (``depth=None``: played to the end and read
from the result). The value head reads the searcher's own view (``read="self"``): it knows its
own cards; the seat about to act (``read="actor"``) does not, and with it the search gained
nothing. Defaults (8 worlds, depth 4, king swaps only) are the best measured per unit of compute
(docs/experiments.md).

A known approximation: *which* positions the other players remember is copied from the real
game (their memories' values are redealt, never their contents). Inferring it from play would
need a model of their memory; the searcher never sees a card it does not know.

The searcher needs the games themselves, not only views: ``env.runner.play`` hands them over
through ``bind``.
"""

from __future__ import annotations

import copy
import random

import torch

from cambio.agents.base import Agent
from cambio.agents.neural import NeuralAgent
from cambio.env.encode import encode_batch
from cambio.game import actions as A
from cambio.game.engine import Game, Phase, View


def determinize(g: Game, p: int, rng: random.Random) -> Game:
    """A copy of ``g`` with every card ``p`` does not know dealt again at random."""
    w = copy.deepcopy(g, {id(g.rules): g.rules})
    known = set(w.mem[p])
    if w.phase == Phase.KING_DECIDE and w.actor == p:
        known |= {w.sel, w.sel2}
    known |= {(o, s) for obs, o, s, _ in w.forget_queue if obs == p}
    hidden = [(o, s) for o in range(w.n) for s, c in enumerate(w.hands[o])
              if c >= 0 and (o, s) not in known]
    held_hidden = w.held >= 0 and not (w.current == p or w.held_from_discard)
    pool = [w.hands[o][s] for o, s in hidden] + list(w.deck) + ([w.held] if held_hidden else [])
    rng.shuffle(pool)
    new = dict(zip(hidden, pool, strict=False))
    for (o, s), c in new.items():
        w.hands[o][s] = c
    rest = pool[len(hidden):]
    if held_hidden:
        w.held = rest.pop()
    w.deck = rest
    for q in range(w.n):
        if q != p:
            w.mem[q] = {k: new.get(k, c) for k, c in w.mem[q].items()}
    w.forget_queue = [(obs, o, s, new.get((o, s), c) if obs != p else c)
                      for obs, o, s, c in w.forget_queue]
    w.rng = random.Random(rng.getrandbits(48))
    w.log = None
    return w


class SearchAgent(Agent):
    def __init__(self, net: NeuralAgent, worlds: int = 8, depth: int | None = 4,
                 gate: float | None = None, read: str = "self", seed: int = 0,
                 name: str = "search"):
        self.net = net
        self.worlds = worlds
        self.depth = depth
        self.gate = gate
        if read not in ("actor", "self"):
            raise ValueError(f"read={read!r}: actor | self")
        self.read = read
        self.rng = random.Random(seed)
        self.name = name
        self.games: list[Game] | None = None
        self.searches = 0        # decisions searched, and changed from the network's choice
        self.changed = 0

    def bind(self, games: list[Game]) -> None:
        self.games = games

    @torch.no_grad()
    def act_batch(self, views: list[View], ctx) -> list[int]:
        acts = self.net.act_batch(views, ctx)
        if self.games is None:
            return acts
        slots, glob, mask, n = encode_batch(views, self.net.values, self.net.discard_counts)
        logits, _ = self.net.model(*(torch.from_numpy(x) for x in (slots, glob, mask, n)))
        probs = torch.softmax(logits, -1)
        for i, (v, (gi, seat)) in enumerate(zip(views, ctx, strict=True)):
            options = self._options(v, probs[i], acts[i])
            if options:
                best = self._search(self.games[gi], seat, options)
                self.searches += 1
                self.changed += best != acts[i]
                acts[i] = best
        return acts

    def _options(self, v: View, p: torch.Tensor, chosen: int) -> list[int]:
        if v.phase == Phase.KING_DECIDE and A.CONFIRM in v.legal:
            return [A.PASS, A.CONFIRM]
        call = A.CALL_CAMBIO
        if (v.phase == Phase.TURN_START and self.gate is not None and call in v.legal
                and p[call] >= self.gate):
            rest = [a for a in v.legal if a != A.CALL_CAMBIO]
            if not rest:
                return []
            other = chosen if chosen != A.CALL_CAMBIO else max(rest, key=lambda a: p[a].item())
            return [A.CALL_CAMBIO, other]
        return []

    def _search(self, g: Game, p: int, options: list[int]) -> int:
        worlds = [determinize(g, p, self.rng) for _ in range(self.worlds)]
        sims, owners = [], []
        for a in options:
            for w in worlds:
                s = copy.deepcopy(w, {id(w.rules): w.rules})
                s.step(a)
                sims.append(s)
                owners.append(a)
        value = self._play_out(sims, p)
        score = {a: 0.0 for a in options}
        for a, x in zip(owners, value, strict=True):
            score[a] += x
        return max(options, key=lambda a: score[a])

    def _play_out(self, sims: list[Game], p: int) -> list[float]:
        """Every seat plays on with the network for ``depth`` decisions (all, if None); then
        seat p's share: from the result if over, else the value head, from the view of the seat
        about to act (``read="actor"``) or of the searcher itself (``read="self"``)."""
        steps = 0
        live = [i for i, s in enumerate(sims) if not s.over]
        while live and (self.depth is None or steps < self.depth):
            views = [sims[i].view(sims[i].actor) for i in live]
            for i, a in zip(live, self.net.act_batch(views, [(i, sims[i].actor) for i in live]),
                            strict=True):
                sims[i].step(a)
            steps += 1
            live = [i for i in live if not sims[i].over]
        out = [s.shares[p] if s.over else 0.0 for s in sims]
        if live:
            seat = {i: p if self.read == "self" else sims[i].actor for i in live}
            views = [sims[i].view(seat[i]) for i in live]
            t = encode_batch(views, self.net.values, self.net.discard_counts)
            _, vlogits = self.net.model(*(torch.from_numpy(x) for x in t))
            wins = torch.softmax(vlogits, -1)
            for k, i in enumerate(live):
                s = sims[i]
                out[i] = wins[k, s.rel(p, seat[i])].item()
        return out
