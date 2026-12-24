"""Review saved games in the terminal, turn by turn: ``cambio review runs/<name>``.

Each turn shows the table at the start of the turn as an all-seeing observer sees it: every
player's cards, which of them that player knows (cards they don't know are in brackets), the
opponents' cards they know, and how full a capped memory is. Then every step of the turn, slams
and forgetting included, with what the model thought: how sure it was of the move it made, what
else it weighed, and its estimated chance of winning.

Games are listed oldest generation first, so stepping through them in order shows how play
changed over training. ``--print`` writes everything without stopping (for a pager or a file).
"""

from __future__ import annotations

import os
import sys

from cambio.eval.samples import Replay, Turn, load_games, replay
from cambio.game import cards

SUITS = {"H": "♥", "D": "♦", "C": "♣", "S": "♠"}


class Style:
    def __init__(self, color: bool):
        self.color = color

    def _w(self, code: str, s: str) -> str:
        return f"\033[{code}m{s}\033[0m" if self.color else s

    def bold(self, s):
        return self._w("1", s)

    def dim(self, s):
        return self._w("2", s)

    def red(self, s):
        return self._w("31", s)

    def cyan(self, s):
        return self._w("36", s)

    def yellow(self, s):
        return self._w("33", s)

    def card(self, c: int) -> str:
        if c < 0:
            return "--"
        name = cards.name(c)
        if name == "Jk":
            return self._w("35", "Jk")
        text = name[:-1] + SUITS[name[-1]]
        return self.red(text) if name[-1] in "HD" else text


def _pad(s: str, width: int) -> str:
    visible = len(_strip(s))
    return s + " " * max(0, width - visible)


def _strip(s: str) -> str:
    out, skip = [], False
    for ch in s:
        if ch == "\033":
            skip = True
        elif skip and ch == "m":
            skip = False
        elif not skip:
            out.append(ch)
    return "".join(out)


def _value(rules: dict, c: int) -> int:
    return rules["values"][cards.card_class(c)]


def render_turn(r: Replay, t: Turn, st: Style, game_no: int, n_games: int) -> str:
    rec, n = r.rec, r.rec["n"]
    s = t.state
    rnd = t.number // n + 1
    gen = rec.get("generation", "?")
    lines = [
        st.bold(f"━━ Generation {gen} · game {game_no} of {n_games} · {n} players "
                f"· turn {t.number + 1} (round {rnd}) ━━"),
        f"P{t.player} to play · deck {s.deck_size} · discard pile top: {st.card(s.discard_top)}"
        + (st.yellow(f" · P{s.caller} has called Cambio") if s.caller >= 0 else ""),
        "",
    ]
    for p in range(n):
        known = s.memory[p]
        hand = []
        last = max((i for i, c in enumerate(s.hands[p]) if c >= 0), default=-1)
        for slot, c in enumerate(s.hands[p][: last + 1]):
            if c < 0:
                hand.append(st.dim("··"))  # an empty slot, kept so card #numbers line up
                continue
            txt = st.card(c)
            hand.append(txt if (p, slot) in known else st.dim(f"({_strip(txt)})"))
        total = sum(_value(rec["rules"], c) for c in s.hands[p] if c >= 0)
        others = [f"P{o}#{slot + 1}={st.card(c)}" for (o, slot), c in sorted(known.items())
                  if o != p]
        cap = s.caps[p]
        mem = f"  memory {len(known)}/{cap}" if cap is not None else ""
        tag = st.cyan("▶") if p == t.player else " "
        line = f" {tag} P{p}  {_pad(' '.join(hand), 34)} = {total:3d}{mem}"
        if others:
            line += "   knows " + " ".join(others)
        lines.append(line)
    lines.append(st.dim("     (bracketed: unknown to their owner · ··: empty slot · "
                        "#n counts slots from the left)"))
    lines.append("")
    for e in t.events:
        who = st.cyan(f"P{e.actor}") if e.actor == t.player else st.yellow(f"P{e.actor}")
        line = f"   {who}  {_pad(e.text, 62)}"
        if e.chosen_p is not None:
            line += st.dim(f" {e.chosen_p:4.0%} sure · thinks it wins {e.win[0]:.0%}")
            if e.alternatives:
                line += st.dim(f" · else: {e.alternatives}")
        lines.append(line)
    return "\n".join(lines)


def render_end(r: Replay, st: Style) -> str:
    n = r.rec["n"]
    best = max(r.shares)
    parts = []
    for p in range(n):
        s = f"P{p} {r.scores[p]}"
        parts.append(st.bold(s + " ★") if r.shares[p] == best else s)
    caller = f" · P{r.caller} called Cambio" if r.caller >= 0 else " · nobody called Cambio"
    lines = [st.bold("━━ Game over ━━"), "final scores: " + "  ".join(parts) + caller]
    if not r.matches_record:
        lines.append(st.red("warning: this replay's scores differ from the saved game's; the "
                            "rules or engine changed since it was recorded"))
    return "\n".join(lines)


def game_list(replays: list[Replay], st: Style) -> str:
    lines = [st.bold("  #   gen  players  memory          turns  winner  caller")]
    for i, r in enumerate(replays, 1):
        rec = r.rec
        mem = ",".join("∞" if m is None else str(m) for m in rec["memory"])
        winners = ",".join(f"P{p}" for p, sh in enumerate(r.shares) if sh == max(r.shares))
        caller = f"P{r.caller}" if r.caller >= 0 else "-"
        lines.append(f"  {i:<3d} {str(rec.get('generation', '?')):>4}  {rec['n']:^7d}  "
                     f"{mem:<14}  {len(r.turns):5d}  {winners:<6}  {caller}")
    return "\n".join(lines)


def review(path, interactive: bool | None = None, game: int | None = None,
           color: bool | None = None, out=sys.stdout) -> None:
    if interactive is None:
        interactive = sys.stdin.isatty() and out is sys.stdout
    if color is None:
        color = out is sys.stdout and sys.stdout.isatty() and not os.environ.get("NO_COLOR")
    st = Style(color)
    recs = load_games(path)
    if not recs:
        print(f"no saved games under {path}", file=out)
        return
    replays = [replay(rec, st.card) for rec in recs]
    chosen = [game - 1] if game else range(len(replays))

    if not interactive:
        for gi in chosen:
            r = replays[gi]
            for t in r.turns:
                print(render_turn(r, t, st, gi + 1, len(replays)) + "\n", file=out)
            print(render_end(r, st) + "\n", file=out)
        return
    _interactive(replays, st, game - 1 if game else None)


HELP = ("[enter] next turn · [b] back · [t N] turn N · [e] end of game · "
        "[n]/[p] next/previous game · [l] game list · [q] quit")


def _interactive(replays: list[Replay], st: Style, gi: int | None) -> None:
    clear = "\033[2J\033[H"
    while True:
        if gi is None:
            print(clear + game_list(replays, st))
            cmd = input("\ngame number (enter = 1, q = quit): ").strip().lower()
            if cmd == "q":
                return
            gi = (int(cmd) - 1) if cmd.isdigit() and 0 < int(cmd) <= len(replays) else 0
        r, ti = replays[gi], 0
        while True:
            last = len(r.turns)
            if ti >= last:
                screen = render_end(r, st)
            else:
                screen = render_turn(r, r.turns[ti], st, gi + 1, len(replays))
            print(clear + screen + "\n\n" + st.dim(HELP))
            cmd = input("> ").strip().lower()
            if cmd == "q":
                return
            if cmd == "l":
                gi = None
                break
            if cmd in ("n", "p"):
                gi = (gi + (1 if cmd == "n" else -1)) % len(replays)
                break
            if cmd == "b":
                ti = max(0, ti - 1)
            elif cmd == "e":
                ti = last
            elif cmd.startswith("t") and cmd[1:].strip().isdigit():
                ti = min(max(int(cmd[1:]) - 1, 0), last)
            elif ti < last:
                ti += 1
