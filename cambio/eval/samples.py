"""Sample games: record a game compactly, replay it with every state, describe every step.

A game is saved as its deal (rules, table size, seed, memory caps) plus the list of actions,
because the engine is deterministic: replaying the actions on the same seed rebuilds every hand,
every player's memory and every slam order. Neural agents also save what they were thinking at
each decision (``NeuralAgent(annotate=True)``): their top actions with probabilities and each
seat's estimated chance to win.

Training saves ``sample_games`` of these at evenly spaced generations (``runs/<name>/games/``);
``cambio sample`` makes them from saved checkpoints; ``cambio review`` shows them
(``review.py``). If the engine's rules change, an old game may replay differently: ``replay``
checks the final scores against the saved ones and says so.
"""

from __future__ import annotations

import json
import random
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from cambio.agents.base import Agent
from cambio.game import Game, Phase, Rules
from cambio.game import actions as A
from cambio.game.rules import rules_from_dict, rules_to_dict
from cambio.stamp import git_commit

FORMAT = 1
_POWER_NAMES = {
    Phase.PEEK_OWN: "peek at your own card",
    Phase.PEEK_OTHER: "spy on an opponent's card",
    Phase.SWAP_OWN: "blind switch",
    Phase.KING_OWN: "look at two and maybe switch",
}


# ------------------------------------------------------------------ recording
def record_game(
    agents: list[Agent], rules: Rules, n: int, seed: int,
    memory: list[int | None] | None = None, **meta,
) -> dict:
    """Play one game with ``agents[p]`` in seat p; return it as a JSON-safe record."""
    memory = memory if memory is not None else [None] * n
    g = Game(rules, n, seed=seed, memory=memory)
    steps = []
    while not g.over:
        p = g.actor
        agent = agents[p]
        a = agent.act_batch([g.view(p, getattr(agent, "history", False))], [(0, p)])[0]
        step: dict = {"a": int(a)}
        if getattr(agent, "annotate", False) and agent.last_info:
            step["m"] = agent.last_info[0]
        steps.append(step)
        g.step(a)
    return {
        "format": FORMAT, "commit": git_commit(), **meta,
        "rules": rules_to_dict(rules), "n": n, "seed": seed, "memory": list(memory),
        "agents": [getattr(a, "name", "agent") for a in agents],
        "steps": steps, "scores": g.scores, "shares": g.shares, "caller": g.caller,
    }


def sample_game(model, rules: Rules, players, memory_choices, seed: int, generation: int,
                discard_counts: bool = True) -> dict:
    """One self-play game of ``model`` at a table size and caps drawn from the choices."""
    from cambio.agents.neural import NeuralAgent

    rng = random.Random(seed)
    n = rng.choice(list(players))
    memory = [rng.choice(list(memory_choices)) for _ in range(n)]
    agent = NeuralAgent(model, rules.values, discard_counts=discard_counts, seed=seed,
                        annotate=True, name=f"gen {generation}")
    return record_game([agent] * n, rules, n, rng.getrandbits(48), memory,
                       generation=generation)


def save_game(rec: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rec, separators=(",", ":")))


def load_games(path: str | Path) -> list[dict]:
    """A game file, a games directory, or a run directory (its ``games/``), oldest first."""
    path = Path(path)
    if path.is_dir() and (path / "games").is_dir():
        path = path / "games"
    files = sorted(path.glob("*.json")) if path.is_dir() else [path]
    games = [json.loads(f.read_text()) for f in files]
    return sorted(games, key=lambda r: (r.get("generation", 0), r["seed"]))


# ------------------------------------------------------------------ replaying
@dataclass
class Event:
    actor: int
    phase: str
    action: int
    text: str  # what happened, in words
    alternatives: str  # what else the model weighed, in words ("" if not recorded)
    chosen_p: float | None
    win: list[float] | None  # the actor's estimate, by seat relative to the actor


@dataclass
class Snapshot:
    """The table at the start of a turn, as an all-seeing observer sees it."""
    hands: list[list[int]]
    memory: list[dict]  # per player: {(owner, slot): card}
    caps: list[int | None]
    discard_top: int
    deck_size: int
    caller: int


@dataclass
class Turn:
    number: int
    player: int
    state: Snapshot
    events: list[Event] = field(default_factory=list)


@dataclass
class Replay:
    rec: dict
    turns: list[Turn]
    scores: list[int]
    shares: list[float]
    caller: int
    matches_record: bool


def _snapshot(g: Game) -> Snapshot:
    return Snapshot(
        hands=[list(h) for h in g.hands], memory=[dict(m) for m in g.mem], caps=list(g.cap),
        discard_top=g.discard[-1] if g.discard else -1, deck_size=len(g.deck), caller=g.caller,
    )


def replay(rec: dict, fmt: Callable[[int], str]) -> Replay:
    rules = rules_from_dict(rec["rules"])
    g = Game(rules, rec["n"], seed=rec["seed"], memory=rec["memory"])
    turns: list[Turn] = []
    for step in rec["steps"]:
        if not turns or turns[-1].number != g.turns:
            turns.append(Turn(g.turns, g.current, _snapshot(g)))
        a, p, ph = step["a"], g.actor, g.phase
        pre = _before(g, a, fmt)
        g.step(a)
        text = _after(g, a, p, ph, pre, fmt)
        m = step.get("m")
        alts = ""
        if m:
            others = [(x, pr) for x, pr in m["top"] if x != a and pr >= 0.05]
            alts = ", ".join(f"{short_action(x, p, rec['n'])} {pr:.0%}" for x, pr in others)
        turns[-1].events.append(Event(p, ph.name, a, text, alts,
                                      m["chosen_p"] if m else None, m["win"] if m else None))
    ok = g.over and g.scores == rec["scores"]
    return Replay(rec, turns, g.scores or [], g.shares or [], g.caller, ok)


def short_action(a: int, actor: int, n: int) -> str:
    if a < A.SLOT_BASE:
        return {A.DRAW_DECK: "draw", A.DRAW_DISCARD: "take discard", A.CALL_CAMBIO: "call Cambio",
                A.DISCARD: "discard", A.PASS: "pass", A.CONFIRM: "switch"}[a]
    rs, s = A.decode_slot(a)
    return f"own #{s + 1}" if rs == 0 else f"P{(actor + rs) % n}#{s + 1}"


def _where(g: Game, a: int, p: int) -> tuple[int, int, str]:
    o, s = g._abs(a, p)
    return o, s, ("own card" if o == p else f"P{o}'s card") + f" #{s + 1}"


def _before(g: Game, a: int, fmt) -> dict:
    """What must be read before the step changes it."""
    pre = {"held": g.held, "top": g.discard[-1] if g.discard else -1}
    if a >= A.SLOT_BASE:
        o, s, where = _where(g, a, g.actor)
        pre.update(o=o, s=s, where=where, card=g.hands[o][s])
        if g.phase == Phase.SNAP:
            pre["correct"] = g.rules.snap_key(g.hands[o][s]) == g.snap_key
        if g.phase == Phase.FORGET:
            _, po, ps, pc = g.forget_queue[0]
            pre["pending"] = ((po, ps), pc)
            if (o, s) != (po, ps):
                pre["card"] = g.mem[g.actor][(o, s)]
    if g.phase == Phase.SNAP_GIVE:
        pre["to"] = g.give_to
    if g.phase == Phase.KING_DECIDE:
        pre["sel"], pre["sel2"] = g.sel, g.sel2
    return pre


def _after(g: Game, a: int, p: int, ph: Phase, pre: dict, fmt) -> str:
    c = fmt(pre["card"]) if "card" in pre else ""
    where = pre.get("where", "")
    if ph == Phase.TURN_START:
        if a == A.DRAW_DECK:
            return f"draws {fmt(g.held)} from the deck"
        if a == A.DRAW_DISCARD:
            return f"takes {fmt(pre['top'])} from the discard pile"
        return "calls CAMBIO! everyone else gets one last turn"
    if ph == Phase.HOLD:
        if a == A.DISCARD:
            power = _POWER_NAMES.get(g.phase) if g.actor == p else None
            return f"discards {fmt(pre['held'])}" + (f" -> {power}" if power else "")
        return f"keeps {fmt(pre['held'])} as {where}, throwing away {c}"
    if a == A.PASS:
        return {
            Phase.SNAP: "could slam, but doesn't",
            Phase.KING_DECIDE: "decides not to switch",
        }.get(ph, "skips the power")
    if ph in (Phase.PEEK_OWN, Phase.KING_OWN):
        return f"looks at {where}: {c}"
    if ph in (Phase.PEEK_OTHER, Phase.KING_OTHER):
        return f"looks at {where}: {c}"
    if ph == Phase.SWAP_OWN:
        return f"blind switch: picks {where} ({c})"
    if ph == Phase.SWAP_OTHER:
        return f"... and switches it, unseen, with {where} ({c})"
    if ph == Phase.KING_DECIDE:
        return "switches the two cards"
    if ph == Phase.SNAP:
        if pre["correct"]:
            return f"SLAMS {where} ({c}) on {fmt(pre['top'])}: correct, one card fewer"
        return f"SLAMS {where} ({c}) on {fmt(pre['top'])}: wrong! takes a penalty card"
    if ph == Phase.SNAP_GIVE:
        return f"gives {where} ({c}) to P{pre['to'][0]}"
    if ph == Phase.FORGET:
        (po, ps), pc = pre["pending"]
        if (pre["o"], pre["s"]) == (po, ps):
            return f"memory full: lets the new card go ({where}, {fmt(pc)})"
        return f"memory full: forgets {where} ({c}) to remember {fmt(pc)}"
    return A.name(a)
