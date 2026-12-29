"""Play Cambio yourself, one against one in the terminal (``cambio human``, ROADMAP 3.22).

You play against careful (or any agent spec or checkpoint). Every game is saved to
``runs/human/games.jsonl`` and the running tally shows your record against that opponent under
those rules, and your **Elo** on the ladder's scale (``configs/ladder.yml``: heuristic = 1000):
the opponent's rating comes from calibrating the gauntlet at two players under the rules in play
(once per ruleset, cached in ``runs/human/``), and yours is fitted against it by the ladder's own
model (``ladder.fit``: win shares, Plackett-Luce, which heads-up is Elo; one virtual win and one
loss against the anchor keep it finite after a few games).

You are asked after every discard whether to slam, whatever you know, so being asked gives
nothing away (``Game(ask_always=...)``); the computer is asked only when it remembers a match, as
the rules say. With probabilities on (``p``), the table shows what counting the cards you have
seen says: every card you have not seen (yours, the opponent's, the deck's next) is equally
likely to be any of the unseen cards, so one distribution covers them all, and each hand's
expected total follows from it. That is exact counting from your knowledge, not a read of how
the opponent plays.
"""

from __future__ import annotations

import json
import math
import random
import time
from collections import Counter
from collections.abc import Callable
from pathlib import Path

from cambio.agents.specs import make_agent
from cambio.game import Game, Phase, Rules, cards
from cambio.game import actions as A
from cambio.stamp import rules_hash

OUT = Path("runs/human")
CLASS_NAMES = ["Jk", "A", "2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K♠", "K♥"]
POWERS = {"peek_own": "look at one of yours", "peek_other": "look at one of theirs",
          "blind_swap": "switch one of yours with one of theirs, unseen",
          "look_swap": "look at one of yours and one of theirs, then swap if you like"}
RATING_GAMES = 3000  # games per size when calibrating the gauntlet for a ruleset


# ------------------------------------------------------------------ what you know


def _cls(card: int) -> int:
    return cards.card_class(card)


def unseen(g: Game, p: int) -> Counter:
    """Cards by class that p has not seen and that are not face up: the full deck less the
    discard pile, the cards p remembers on the table, and the card p holds."""
    left = Counter(_cls(c) for c in cards.make_deck(g.rules.num_decks, g.rules.jokers_per_deck))
    seen = [c for c in g.discard] + list(g.mem[p].values())
    if g.held >= 0 and (g.current == p or g.held_from_discard):
        seen.append(g.held)
    left.subtract(_cls(c) for c in seen)
    return +left


def next_draw(g: Game, p: int) -> Counter:
    """What the next card drawn may be: an unseen card, or, when the deck is out, one of the
    discard pile under its top card (reshuffled, every one of them face up so far)."""
    if g.deck:
        return unseen(g, p)
    return Counter(_cls(c) for c in g.discard[:-1])


def expected_total(g: Game, p: int, owner: int) -> tuple[int, int, float]:
    """(sum of owner's cards p knows, how many p does not, expected total)."""
    left = unseen(g, p)
    n = sum(left.values())
    mean = sum(g.rules.values[c] * k for c, k in left.items()) / n if n else 0.0
    known = unknown = 0
    for s, c in enumerate(g.hands[owner]):
        if c < 0:
            continue
        if (owner, s) in g.mem[p]:
            known += g.rules.value(g.mem[p][(owner, s)])
        else:
            unknown += 1
    return known, unknown, known + unknown * mean


def distribution_line(left: Counter, rules: Rules) -> str:
    n = sum(left.values())
    if not n:
        return "  (nothing unseen)"
    mean = sum(rules.values[c] * k for c, k in left.items()) / n
    parts = [f"{CLASS_NAMES[c]} {100 * left[c] / n:.0f}%" for c in range(cards.N_CLASSES)
             if left[c]]
    return "  " + "  ".join(parts) + f"   (mean {mean:.1f}, {n} cards)"


# ------------------------------------------------------------------ talking about the table


class Table:
    """The terminal side of one game: the table as the human sees it, the moves, the prompts."""

    def __init__(self, g: Game, me: int, opp_name: str, say: Callable[[str], None]):
        self.g, self.me, self.opp, self.say = g, me, opp_name, say
        self.probs = False
        # heads-up the opponent is its name; at a bigger table each is numbered by how many
        # seats after you it plays (careful 1 plays next)
        self.names = [opp_name if g.n == 2 else f"{opp_name} {g.rel(p, me)}" for p in range(g.n)]

    def who(self, p: int) -> str:
        return "you" if p == self.me else self.names[p]

    def pos(self, owner: int, slot: int, actor: int | None = None) -> str:
        """``actor``: who is doing it, so a computer player's own card reads "its 2"."""
        if owner == self.me:
            return f"your {slot + 1}"
        if owner == actor:
            return f"its {slot + 1}"
        return f"{self.names[owner]}'s {slot + 1}"

    def _card_at(self, owner: int, slot: int) -> str:
        c = self.g.mem[self.me].get((owner, slot))
        return cards.name(c) if c is not None else "?"

    def hand(self, owner: int) -> str:
        return "  ".join(f"[{s + 1}] {self._card_at(owner, s):>3}"
                         for s, c in enumerate(self.g.hands[owner]) if c >= 0)

    def show(self) -> None:
        g, me = self.g, self.me
        top = cards.name(g.discard[-1]) if g.discard else "--"
        caller = f"   {self.who(g.caller)} called Cambio" if g.caller >= 0 else ""
        self.say(f"\n  round {g.turns // g.n + 1} · deck {len(g.deck)} · discard top {top}"
                 f"{caller}   [p: probabilities {'on' if self.probs else 'off'}]")
        others = [(p, self.names[p]) for p in range(g.n) if p != me]
        for owner, label in [*others, (me, "you")]:
            line = f"  {label:>9}: {self.hand(owner)}"
            if self.probs:
                known, unknown, ev = expected_total(g, me, owner)
                line += f"     known {known}" + (f" + {unknown} unseen ≈ {ev:.1f}" if unknown
                                                 else "")
            self.say(line)
        if g.held >= 0 and g.current == me:
            self.say(f"  holding: {cards.name(g.held)}")
        if self.probs:
            self.say("  each card you have not seen (yours, theirs, the deck's):")
            self.say(distribution_line(unseen(g, me), g.rules))
            if not g.deck:
                self.say("  the deck is out: the next card comes from the reshuffled discard:")
                self.say(distribution_line(next_draw(g, me), g.rules))

    # what one step did, as the human sees it
    def narrate(self, before: dict, actor: int, ph: Phase, a: int) -> str | None:
        g, w = self.g, self.who(actor)
        s_ = "" if actor == self.me else "s"
        es = "" if actor == self.me else "es"
        if ph == Phase.TURN_START:
            if a == A.DRAW_DECK:
                if actor == self.me:
                    return f"you draw {cards.name(g.held)}"
                return f"{w} draws from the deck"
            if a == A.DRAW_DISCARD:
                return f"{w} take{s_} {cards.name(g.held)} from the discard"
            return f"{w} call{s_} Cambio! everyone else gets one more turn"
        if ph == Phase.HOLD:
            if a == A.DISCARD:
                return f"{w} discard{s_} {cards.name(g.discard[-1])}"
            _, slot = A.decode_slot(a)
            where = self.pos(actor, slot, actor)
            return (f"{w} keep{s_} the drawn card as {where}; "
                    f"{cards.name(g.discard[-1])} goes to the discard")
        if a == A.PASS:
            if ph in (Phase.PEEK_OWN, Phase.PEEK_OTHER, Phase.SWAP_OWN, Phase.KING_OWN):
                return f"{w} skip{s_} the power"
            if ph == Phase.KING_DECIDE:
                return f"{w} keep{s_} both cards where they are"
            if ph in (Phase.SWAP_OTHER, Phase.KING_OTHER):
                return f"{w} stop{s_} there"
            return None  # a pass in a slam window says nothing
        if ph == Phase.KING_DECIDE:
            (ao, as_), (bo, bs) = before["sel"], before["sel2"]
            return f"{w} swap{s_} {self.pos(ao, as_, actor)} with {self.pos(bo, bs, actor)}"
        if ph == Phase.SNAP_GIVE:
            _, slot = A.decode_slot(a)
            to = before["give_to"]
            dest = f" (now {self.pos(*to)})" if to else ""
            whom = self.who(to[0]) if to else "the slammed player"
            return f"{w} give{s_} {self.pos(actor, slot, actor)} to {whom}{dest}"
        o, slot = g._abs(a, actor)
        where = self.pos(o, slot, actor)
        if ph in (Phase.PEEK_OWN, Phase.PEEK_OTHER, Phase.KING_OWN, Phase.KING_OTHER):
            seen = f": {cards.name(g.mem[self.me][(o, slot)])}" if actor == self.me else ""
            return f"{w} look{s_} at {where}{seen}"
        if ph == Phase.SWAP_OWN:
            return f"{w} pick{s_} {where} to switch"
        if ph == Phase.SWAP_OTHER:
            return f"{w} switch{es} it with {where}"
        if ph == Phase.SNAP:
            card = cards.name(before["hands"][o][slot])
            if g.hands[o][slot] < 0 or g.hands[o][slot] != before["hands"][o][slot]:
                give = " and must give a card in its place" if o != actor else ""
                return f"{w} slam{s_} {card} from {where}: a match{give}"
            return f"{w} slam{s_} {where}: {card}, not a match; it goes back, plus a penalty card"
        return None

    # the human's choices, numbered
    def options(self) -> list[tuple[int, str]]:
        out = [(a, self._describe(a)) for a in self.g.legal_actions()]
        if self.g.phase == Phase.SNAP:   # pass first, then your cards, then theirs
            out.sort(key=lambda o: (o[0] != A.PASS, o[0]))
        return out

    def _describe(self, a: int) -> str:
        g, ph = self.g, self.g.phase
        if a == A.DRAW_DECK:
            return "draw from the deck"
        if a == A.DRAW_DISCARD:
            return f"take {cards.name(g.discard[-1])} from the discard"
        if a == A.CALL_CAMBIO:
            return "call Cambio"
        if a == A.DISCARD:
            power = POWERS.get(g.rules.power(g.held)) if not g.held_from_discard or \
                g.rules.powers_from_discard_draw else None
            return f"discard {cards.name(g.held)}" + (f" (power: {power})" if power else "")
        if a == A.CONFIRM:
            (ao, as_), (bo, bs) = g.sel, g.sel2
            return (f"swap {self.pos(ao, as_)} ({self._card_at(ao, as_)}) with "
                    f"{self.pos(bo, bs)} ({self._card_at(bo, bs)})")
        if a == A.PASS:
            return {Phase.SNAP: "don't slam", Phase.KING_DECIDE: "keep both where they are"}.get(
                ph, "skip the power")
        o, slot = g._abs(a, g.actor)
        here = f"{self.pos(o, slot)} ({self._card_at(o, slot)})"
        verb = {Phase.HOLD: "keep it as", Phase.PEEK_OWN: "look at", Phase.PEEK_OTHER: "look at",
                Phase.KING_OWN: "look at", Phase.KING_OTHER: "look at",
                Phase.SWAP_OWN: "switch", Phase.SWAP_OTHER: "switch with",
                Phase.SNAP: "slam", Phase.SNAP_GIVE: "give"}.get(ph, "choose")
        return f"{verb} {here}"

    def prompt_line(self) -> str:
        g = self.g
        if g.phase == Phase.SNAP:
            top = cards.name(g.discard[-1])
            line = f"{top} was discarded: slam?"
            if self.probs:
                left = unseen(g, self.me)
                n = sum(left.values())
                k = left[_cls(g.discard[-1])]
                if n:
                    line += f"  (a card you have not seen matches with {100 * k / n:.0f}%)"
            return line
        return {Phase.TURN_START: "your turn", Phase.HOLD: f"you hold {cards.name(g.held)}",
                Phase.SNAP_GIVE: "give one of your cards in its place",
                Phase.KING_DECIDE: "swap them?"}.get(g.phase, g.phase.name.lower().replace("_",
                                                                                            " "))


# ------------------------------------------------------------------ one game


class Quit(Exception):
    pass


def play_one(rules: Rules, opponent: str, me: int, seed: int,
             ask: Callable[[str], str] = input, say: Callable[[str], None] = print,
             probs: bool = False) -> dict:
    """One game, the human at seat ``me``. Returns its record (raises Quit if abandoned)."""
    g = Game(rules, 2, seed=seed, record=True, ask_always=(me,))
    agent = make_agent(opponent, rules, seed)
    if hasattr(agent, "bind"):
        agent.bind([g])
    hist = getattr(agent, "history", False)
    t = Table(g, me, agent.name if opponent == "careful" else opponent, say)
    t.probs = probs
    say(f"\n=== new game: you are {'first' if me == 0 else 'second'} to play "
        f"(seed {seed}) ===")
    say("you looked at your " + " and ".join(f"[{s + 1}]" for s in range(rules.initial_peek)))
    while not g.over:
        actor, ph = g.actor, g.phase
        if actor == me:
            t.show()
            opts = t.options()
            say(f"  {t.prompt_line()}")
            for i, (_, text) in enumerate(opts, 1):
                say(f"    {i}. {text}")
            while True:
                raw = ask("  > ").strip().lower()
                if raw == "p":
                    t.probs = not t.probs
                    t.show()
                    say(f"  {t.prompt_line()}")
                    for i, (_, text) in enumerate(opts, 1):
                        say(f"    {i}. {text}")
                    continue
                if raw in ("q", "quit"):
                    raise Quit
                if raw.isdigit() and 1 <= int(raw) <= len(opts):
                    a = opts[int(raw) - 1][0]
                    break
                say("  a number from the list, p (probabilities on/off) or q (quit)")
        else:
            a = agent.act_batch([g.view(actor, hist)], [(0, actor)])[0]
        before = {"hands": [list(h) for h in g.hands], "sel": g.sel, "sel2": g.sel2,
                  "give_to": g.give_to}
        g.step(a)
        line = t.narrate(before, actor, ph, a)
        if line:
            say(f"  · {line}")
    say("\n  final hands:")
    for p in (1 - me, me):
        shown = "  ".join(cards.name(c) for c in g.hands[p] if c >= 0)
        say(f"  {t.who(p):>9}: {shown}  = {g.scores[p]}")
    share = g.shares[me]
    say(f"  {'you win' if share == 1 else 'you lose' if share == 0 else 'a tie'} "
        f"({g.scores[me]} vs {g.scores[1 - me]})")
    return {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "opponent": opponent,
            "rules_hash": rules_hash(rules), "seed": seed, "seat": me,
            "scores": list(g.scores), "share": share, "margin": g.scores[1 - me] - g.scores[me],
            "turns": g.turns, "log": g.log}


# ------------------------------------------------------------------ the record and the rating


def load_games(path: Path, opponent: str, rh: str) -> list[dict]:
    if not path.exists():
        return []
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    # heads-up games only: the record and the Elo are 1v1 (the table records bigger games too)
    return [r for r in rows if r["opponent"] == opponent and r["rules_hash"] == rh
            and r.get("players", 2) == 2]


def reference(rules: Rules, opponent: str, out: Path = OUT, say=print,
              gauntlet_path: str = "configs/ladder.yml", games: int = RATING_GAMES) -> dict:
    """The gauntlet's log strengths at two players under these rules, and the opponent's index
    among them (rated against the gauntlet if it is not in it). Cached per ruleset."""
    from cambio.eval import ladder as L

    rh = rules_hash(rules)
    path = out / f"ratings-{rh}.json"
    ref = json.loads(path.read_text()) if path.exists() else None
    g = L.Gauntlet.load(gauntlet_path)
    if ref is None:
        say(f"rating the gauntlet under these rules (once; {games} games)...")
        agents = L.gauntlet_agents(g, rules)
        _, thetas = L.calibrate(g, agents, rules, [2], games)
        ref = {"names": g.names, "specs": g.specs, "anchor": g.names.index(g.anchor),
               "anchor_rating": g.anchor_rating, "theta": [float(x) for x in thetas[2]],
               "extra": {}}
    if opponent not in ref["specs"] and opponent not in ref["extra"]:
        say(f"rating {opponent} against the gauntlet (once; 2000 games)...")
        agents = L.gauntlet_agents(g, rules)
        import numpy as np

        r = L.rate(make_agent(opponent, rules, 7), g, agents, {2: np.array(ref["theta"])},
                   rules, [2], 2000)
        ref["extra"][opponent] = (r.by_n[2][0] - ref["anchor_rating"]) / L.SCALE
    out.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(ref, indent=1))
    tmp.replace(path)
    return ref


def elo(ref: dict, opponent: str, shares: list[float]) -> tuple[float, float, float]:
    """(your rating, its standard error, the opponent's rating), heads-up, by ladder.fit."""
    from cambio.eval import ladder as L

    theta = list(ref["theta"])
    if opponent in ref["specs"]:
        opp = ref["specs"].index(opponent)
    else:
        opp = len(theta)
        theta.append(ref["extra"][opponent])
    k = len(theta)
    tables = [[k, opp] for _ in shares]
    wins = [[s, 1 - s] for s in shares]
    fixed = {i: v for i, v in enumerate(theta)}
    th, se = L.fit(tables, wins, k + 1, ref["anchor"], fixed=fixed)
    rate = lambda x: ref["anchor_rating"] + L.SCALE * x  # noqa: E731
    return rate(th[k]), L.SCALE * se[k], rate(theta[opp])


def tally_lines(rows: list[dict], rating: tuple[float, float, float] | None, opp: str) -> str:
    n = len(rows)
    if not n:
        return "  no games yet"
    wins = sum(r["share"] for r in rows)
    margin = sum(r["margin"] for r in rows) / n
    p = wins / n
    se = math.sqrt(max(p * (1 - p), 0.25 / n) / n)
    s = (f"  vs {opp}: {n} game{'s' if n != 1 else ''}, won {wins:g} ({100 * p:.0f}% ± "
         f"{100 * se:.0f}), average margin {margin:+.1f} points")
    if rating:
        you, err, theirs = rating
        s += f"\n  your Elo ≈ {you:.0f} ± {err:.0f}   ({opp} {theirs:.0f}, heuristic 1000)"
    return s


def session(rules: Rules, opponent: str = "careful", games: int | None = None,
            out: Path = OUT, ask=input, say=print, seed: int | None = None,
            rated: bool = True, probs: bool = False) -> list[dict]:
    """Play games until ``games`` are done or the human quits; each one is saved."""
    out.mkdir(parents=True, exist_ok=True)
    path = out / "games.jsonl"
    rh = rules_hash(rules)
    ref = None
    if rated:
        try:
            ref = reference(rules, opponent, out, say)
        except (FileNotFoundError, ValueError) as e:  # a gauntlet checkpoint missing, say
            say(f"(no Elo: {e})")
    rows = load_games(path, opponent, rh)
    say(tally_lines(rows, elo(ref, opponent, [r["share"] for r in rows])
                    if ref and rows else None, opponent))
    say("each turn: type the number of a move; p turns probabilities on/off; q quits")
    rng = random.Random(seed)
    played = []
    while games is None or len(played) < games:
        me = len(rows) % 2  # take turns going first
        try:
            rec = play_one(rules, opponent, me, rng.randrange(2**31), ask, say, probs)
        except (Quit, EOFError, KeyboardInterrupt):
            say("\n  game abandoned (not recorded)")
            break
        with path.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        rows.append(rec)
        played.append(rec)
        say(tally_lines(rows, elo(ref, opponent, [r["share"] for r in rows]) if ref else None,
                        opponent))
        if games is None:
            try:
                again = ask("  another? [Y/n] ").strip().lower()
            except (EOFError, KeyboardInterrupt):
                break
            if again in ("n", "no", "q"):
                break
    return played
