"""Play Cambio in the browser against 1 to 5 computer players (``cambio table``).

A local web page (``cambio/web/table.html``) served from this process: each player sits in its
own corner with its cards in a 2-column grid, the deck and discard in the middle, and the turns
go round one decision at a time so you can follow them. You are asked at every slam window, as
in ``cambio human`` (being asked gives nothing away). With probabilities on, hovering a card
you have not seen shows what it may be, hovering the deck what the next card may be: from the
card predictor (``cambio predict``, ROADMAP 3.23) if one is loaded, else from card counting;
and, with a win model (``cambio winprob``), each player's chance of winning from what you know.

The game logic is the engine's and ``human.Table``'s (the move descriptions); this module only
turns a game into JSON from your seat and back. Finished games go to ``runs/human/games.jsonl``
with ``players`` (only heads-up games count toward the 1v1 record and Elo).
"""

from __future__ import annotations

import json
import random
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from pathlib import Path

import numpy as np

from cambio.agents.specs import make_agent
from cambio.game import Game, Phase, Rules, cards
from cambio.game import actions as A
from cambio.human import CLASS_NAMES, OUT, Table
from cambio.stamp import rules_hash

SUITS = "♥♦♣♠"
# the card predictor "auto" picks: the first that exists (2-8 players since 2026-12-29)
PREDICTORS = ("runs/predict-2to8/latest.pt", "runs/predict-6p/latest.pt")
PREDICTOR = "auto"
# the win model "auto" picks: the first that exists (2-8 players since 2026-12-30)
WINPROBS = ("runs/winprob-2to8/latest.pt", "runs/winprob/latest.pt")
WINPROB = "auto"
# where each seat sits, by how many seats after you it plays (play goes clockwise)
# each seat's place on the page, clockwise from the human at the bottom
AREAS = {2: ["b", "t"], 3: ["b", "tl", "tr"], 4: ["bl", "tl", "tr", "br"],
         5: ["b", "bl", "tl", "tr", "br"], 6: ["b", "bl", "tl", "t", "tr", "br"],
         7: ["b", "bl", "l", "tl", "tr", "r", "br"],
         8: ["b", "bl", "l", "tl", "t", "tr", "r", "br"]}
VERBS = {Phase.HOLD: "keep the drawn card in its place", Phase.PEEK_OWN: "look at it",
         Phase.PEEK_OTHER: "look at it", Phase.KING_OWN: "look at it",
         Phase.KING_OTHER: "look at it", Phase.SWAP_OWN: "pick it to switch",
         Phase.SWAP_OTHER: "switch with it", Phase.SNAP: "slam it",
         Phase.SNAP_GIVE: "give it"}


def card_json(c: int, rules: Rules) -> dict:
    k = cards.card_class(c)
    r = cards.rank(c)
    rank = "Jk" if r == 0 else {1: "A", 11: "J", 12: "Q", 13: "K"}.get(r, str(r))
    return {"rank": rank, "suit": "" if c >= 52 else SUITS[c % 4], "red": cards.is_red(c),
            "value": rules.values[k], "name": cards.name(c)}


def dist_json(p: np.ndarray, rules: Rules) -> dict:
    return {"p": [round(float(x), 4) for x in p], "mean": float(p @ np.array(rules.values))}


class Session:
    """One game at a time, from the human's seat."""

    def __init__(self, rules: Rules, opponent: str = "careful", players: int = 4,
                 probs: bool = False, predictor: str | None = PREDICTOR,
                 winprob: str | None = WINPROB, out: Path = OUT, seed: int | None = None):
        self.rules, self.opponent, self.out = rules, opponent, out
        self.probs = probs
        self.rng = random.Random(seed)
        self.lock = threading.Lock()
        self.model = self.win = None
        if predictor == "auto":
            predictor = next((p for p in PREDICTORS if Path(p).exists()), None)
        self.predictor_path = predictor
        if predictor and Path(predictor).exists():
            from cambio.train import predict

            self.model, pcfg = predict.load(predictor)
            self.history = pcfg.net.get("history", 6)
        if winprob == "auto":
            winprob = next((p for p in WINPROBS if Path(p).exists()), None)
        if winprob and Path(winprob).exists():
            from cambio.train import winprob as W

            self.win = W.load(winprob)
        self.played = 0
        self.new(players)

    # ------------------------------------------------------------------ the game
    def new(self, players: int, opponent: str | None = None) -> None:
        if not 2 <= players <= A.MAX_SEATS:
            raise ValueError(f"2 to {A.MAX_SEATS} players")
        self.opponent = opponent or self.opponent
        self.me = self.played % players   # take turns going first
        self.seed = self.rng.randrange(2**31)
        self.g = Game(self.rules, players, seed=self.seed, record=True, ask_always=(self.me,))
        self.agent = make_agent(self.opponent, self.rules, self.seed)
        if hasattr(self.agent, "bind"):
            self.agent.bind([self.g])
        name = self.agent.name if self.opponent == "careful" else Path(self.opponent).stem
        self.t = Table(self.g, self.me, name, lambda _s: None)
        self.log: list[dict] = [{"who": -1, "text": f"new game, {players} players: you play "
                                 f"{'first' if self.me == 0 else 'seat ' + str(self.me + 1)}"}]
        self.recorded = False

    def _step(self, a: int) -> None:
        g = self.g
        actor, ph = g.actor, g.phase
        before = {"hands": [list(h) for h in g.hands], "sel": g.sel, "sel2": g.sel2,
                  "give_to": g.give_to}
        g.step(a)
        line = self.t.narrate(before, actor, ph, a)
        if line:
            self.log.append({"who": actor, "text": line})
        if g.over and not self.recorded:
            self._record()

    def act(self, a: int) -> None:
        g = self.g
        if g.over or g.actor != self.me or a not in g.legal_actions():
            raise ValueError("not a legal move now")
        self._step(a)

    def advance(self) -> None:
        """One computer decision (nothing if it is your move or the game is over)."""
        g = self.g
        if g.over or g.actor == self.me:
            return
        hist = getattr(self.agent, "history", False)
        self._step(self.agent.act_batch([g.view(g.actor, hist)], [(0, g.actor)])[0])

    def _record(self) -> None:
        g = self.g
        self.recorded = True
        self.played += 1
        rec = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "opponent": self.opponent,
               "rules_hash": rules_hash(self.rules), "seed": self.seed, "seat": self.me,
               "players": g.n, "source": "table", "scores": list(g.scores),
               "share": g.shares[self.me],
               "margin": min(s for p, s in enumerate(g.scores) if p != self.me)
               - g.scores[self.me], "turns": g.turns, "log": g.log}
        self.out.mkdir(parents=True, exist_ok=True)
        with (self.out / "games.jsonl").open("a") as f:
            f.write(json.dumps(rec) + "\n")

    # ------------------------------------------------------------------ what you see
    def state(self) -> dict:
        g, me, rules = self.g, self.me, self.rules
        over = g.over
        mine = g.actor == me and not over
        opts = self.t.options() if mine else []
        by_slot = {}
        fixed = []
        for a, label in opts:
            if a >= A.SLOT_BASE:
                by_slot[g._abs(a, g.actor)] = {"action": a, "label": label}
            else:
                fixed.append({"action": a, "label": label})
        beliefs, deck = ({}, None)
        win = None
        if self.probs and not over:
            from cambio.train.predict import read_table

            beliefs, deck = read_table(self.model, g, me, getattr(self, "history", 6))
            if self.win is not None and g.n in self.win.sizes:
                from cambio.train.winprob import win_chances

                win = win_chances(self.win, g, me)
        known = g.mem[me]
        sel = {g.sel, g.sel2} if mine else set()
        seats = []
        for p in range(g.n):
            hand = g.hands[p]
            last = max([s for s, c in enumerate(hand) if c >= 0], default=-1)
            slots = []
            for s in range(max(last + 1, rules.hand_size)):
                c = hand[s] if s < len(hand) else -1
                entry = {"slot": s, "occupied": c >= 0}
                if c >= 0:
                    if over or (p, s) in known:
                        entry["card"] = card_json(c, rules)
                    if (p, s) in beliefs:
                        entry["probs"] = dist_json(beliefs[(p, s)], rules)
                    if (p, s) in by_slot:
                        entry["option"] = by_slot[(p, s)]
                    entry["selected"] = (p, s) in sel
                slots.append(entry)
            seat = {"seat": p, "name": self.t.who(p), "me": p == me,
                    "area": AREAS[g.n][g.rel(p, me)], "slots": slots,
                    "acting": g.actor == p and not over,
                    "current": g.current == p and not over, "caller": g.caller == p}
            if win is not None:
                seat["win"] = float(win[p])
            if over:
                seat["score"] = g.scores[p]
                seat["share"] = g.shares[p]
            seats.append(seat)
        held = None
        if g.held >= 0 and not over:
            vis = g.current == me or g.held_from_discard
            held = {"by": self.t.who(g.current), "card": card_json(g.held, rules) if vis else None}
        return {
            "players": g.n, "me": me, "over": over, "probs": self.probs,
            "predictor": "net" if self.model is not None else "counting",
            "winmodel": self.win is not None and g.n in self.win.sizes, "class_names": CLASS_NAMES,
            "opponent": self.opponent, "seats": seats,
            "deck": {"size": len(g.deck), "probs": dist_json(deck, rules) if deck is not None
                     else None, "option": next((o for o in fixed if o["action"] == A.DRAW_DECK),
                                               None)},
            "discard": {"top": card_json(g.discard[-1], rules) if g.discard else None,
                        "size": len(g.discard)},
            "held": held, "my_move": mine, "prompt": self.t.prompt_line() if mine else None,
            "verb": VERBS.get(g.phase) if mine and by_slot else None,
            "buttons": [o for o in fixed if o["action"] != A.DRAW_DECK],
            "round": g.turns // g.n + 1, "log": self.log[-14:],
            "result": self._result() if over else None,
        }

    def _result(self) -> str:
        g, me = self.g, self.me
        share = g.shares[me]
        best = min(g.scores)
        if share == 1:
            return f"you win with {g.scores[me]}"
        if share > 0:
            return f"a tie for the win at {best}"
        winner = self.t.who(g.scores.index(best))
        return f"{winner} wins with {best}; you have {g.scores[me]}"


# ------------------------------------------------------------------ the web side


def _page() -> bytes:
    return resources.files("cambio").joinpath("web/table.html").read_bytes()


def make_handler(session: Session):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):   # quiet
            pass

        def _send(self, code: int, body: bytes, kind: str = "application/json"):
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                self._send(200, _page(), "text/html; charset=utf-8")
            elif self.path == "/api/state":
                with session.lock:
                    self._send(200, json.dumps(session.state()).encode())
            else:
                self._send(404, b"{}")

        def do_POST(self):
            n = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(n) or b"{}")
            try:
                with session.lock:
                    if self.path == "/api/act":
                        session.act(int(body["action"]))
                    elif self.path == "/api/advance":
                        session.advance()
                    elif self.path == "/api/new":
                        session.new(int(body.get("players", session.g.n)), body.get("opponent"))
                    elif self.path == "/api/probs":
                        session.probs = bool(body.get("on"))
                    else:
                        return self._send(404, b"{}")
                    self._send(200, json.dumps(session.state()).encode())
            except (ValueError, KeyError) as e:
                self._send(400, json.dumps({"error": str(e)}).encode())

    return Handler


def serve(session: Session, port: int = 8765, open_browser: bool = True) -> None:
    server = ThreadingHTTPServer(("127.0.0.1", port), make_handler(session))
    url = f"http://127.0.0.1:{port}/"
    print(f"the table is at {url}  (ctrl-c to stop)")
    print(f"probabilities from: {'the card predictor' if session.model else 'card counting'}"
          f"{'; win chances from the win model' if session.win else ''}")
    if open_browser:
        import webbrowser

        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
