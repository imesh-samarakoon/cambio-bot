"""Behaviour checks (ROADMAP 3.12): the keep check records the right decisions and counts the
copies of a rank not yet played."""

from cambio.agents.base import Agent
from cambio.agents.careful import CarefulAgent
from cambio.eval.behaviour import KeepRecords, KeepWatcher, adjusted, keep_check, keep_table
from cambio.game import Game, cards, load_rules
from cambio.game import actions as A
from cambio.game.engine import Phase

RULES = load_rules("standard")


class Truth(Agent):
    """Careful, noting the true hand and discard pile at each HOLD decision it makes."""

    def __init__(self):
        self.inner, self.games, self.seen = CarefulAgent(RULES), None, []

    def bind(self, games):
        self.games = games

    def act_batch(self, views, ctx):
        acts = self.inner.act_batch(views, ctx)
        for v, (gi, seat), a in zip(views, ctx, acts, strict=True):
            if v.phase == Phase.HOLD:
                g = self.games[gi]
                self.seen.append((list(g.hands[seat]), list(g.discard), v, a))
        return acts


def test_each_record_is_a_known_hand_a_lower_draw_and_the_copies_unplayed():
    truth = Truth()
    w = KeepWatcher(truth, RULES)
    from cambio.env.runner import play

    games = [Game(RULES, 3, seed=s) for s in range(150)]
    play(games, [[w, CarefulAgent(RULES), CarefulAgent(RULES)] for _ in games])
    rec = w.rec
    assert len(rec) > 50
    want = []
    for hand, discard, v, a in truth.seen:
        own = [(RULES.value(c), s, c) for s, c in enumerate(hand) if c >= 0]
        if v.held_from_discard or any((0, s) not in v.memory for _, s, _ in own):
            continue
        own.sort(reverse=True)
        high, slot, card = own[0]
        if RULES.value(v.held) >= high or (len(own) > 1 and own[1][0] == high):
            continue
        key = RULES.snap_key(card)
        total = sum(RULES.snap_key(c) == key for c in cards.make_deck(1, 2))
        left = total - sum(RULES.snap_key(c) == key for c in discard) - 1
        want.append((high, RULES.value(v.held), left, a == A.slot_action(0, slot)))
    got = list(zip(rec.high, rec.drawn, rec.left, rec.replaced, strict=True))
    assert got == want


def test_the_table_and_its_standardized_rates():
    rec = KeepRecords(n=[2] * 6, high=[10] * 6, drawn=[1] * 6, left=[0, 0, 3, 3, 3, 3],
                      replaced=[True, True, True, False, False, False], round=[0] * 6)
    rows = keep_table(rec)
    assert len(rows) == 1 and rows[0]["by_left"] == {0: (1.0, 2), 3: (0.25, 4)}
    assert adjusted(rows) == {0: 1.0, 3: 0.25}


def test_keep_check_plays_the_arenas_tables():
    rec = keep_check(CarefulAgent(RULES), CarefulAgent(RULES), RULES, sizes=(2,),
                     games_per_size=30)
    assert len(rec) > 0 and all(0 <= x <= 3 for x in rec.left)


# --- the slam check (ROADMAP 3.21) -------------------------------------------------------------

def test_careful_slams_what_it_knows_never_blind_and_keeps_its_red_kings():
    from cambio.eval.behaviour import low_table, slam_check

    rec = slam_check(CarefulAgent(RULES), CarefulAgent(RULES), RULES, sizes=(2,),
                     games_per_size=300)
    assert rec.games == 300 and rec.windows > 0
    assert rec.known_own > 0 and rec.blind_own == rec.blind_opp == rec.wrong_known == 0
    table = low_table(rec)
    # careful never slams a red king and always a known joker (ROADMAP 3.21)
    assert all(p == 0.0 for (v, _), (p, _) in table.items() if v == -1)
    assert all(p == 1.0 for (v, _), (p, _) in table.items() if v == 0)


class SlamFirst(Agent):
    """Careful, except that in every slam window it slams its own first card; counts what it
    did."""

    def __init__(self, rules):
        self.inner, self.windows, self.slams = CarefulAgent(rules), 0, 0

    def act_batch(self, views, ctx):
        acts = self.inner.act_batch(views, ctx)
        out = []
        for v, a in zip(views, acts, strict=True):
            if v.phase == Phase.SNAP:
                self.windows += 1
                first = next((s for s, occ in enumerate(v.occupied[0]) if occ), None)
                if first is not None:
                    a = A.slot_action(0, first)
                    self.slams += 1
            out.append(a)
        return out


def test_every_slam_window_and_slam_is_counted_once_blind_or_known():
    from cambio.eval.behaviour import format_slams, slam_check

    rules = load_rules("slam-open")
    agent = SlamFirst(rules)
    rec = slam_check(agent, CarefulAgent(rules), rules, sizes=(2,), games_per_size=100)
    assert rec.windows == agent.windows
    slams = rec.known_own + rec.known_opp + rec.blind_own + rec.blind_opp + rec.wrong_known
    assert slams == agent.slams and rec.known_opp == rec.blind_opp == 0
    assert 0 < rec.blind_right < rec.blind_own       # blind slams are sometimes right
    assert "blind slams: own" in format_slams("slam-first", rec)
