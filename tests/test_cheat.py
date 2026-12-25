"""A cheating player (ROADMAP 3.9): its inner agent sees every card in every hand, never the
deck, and plays legal moves through the ordinary runner."""

import pytest

from cambio.agents.base import Agent
from cambio.agents.careful import CarefulAgent
from cambio.agents.cheat import CheatAgent, sight
from cambio.agents.specs import make_agent
from cambio.env.runner import play
from cambio.game import Game, load_rules
from cambio.nn.model import CambioNet, NetConfig, save

RULES = load_rules("standard")


class Spy(Agent):
    """Careful, keeping every view it is shown, next to the true hands at that moment."""

    def __init__(self):
        self.inner, self.seen, self.games = CarefulAgent(RULES), [], None

    def bind(self, games):
        self.games = games

    def act_batch(self, views, ctx):
        for v, (gi, seat) in zip(views, ctx, strict=True):
            g = self.games[gi]
            self.seen.append((v, [list(h) for h in g.hands], list(g.deck), seat, g.n))
        return self.inner.act_batch(views, ctx)


def test_the_inner_agent_sees_every_card_in_every_hand_and_nothing_of_the_deck():
    spy = Spy()
    cheat = CheatAgent(spy)
    games = [Game(RULES, n, seed=n) for n in (2, 3, 4, 5, 6)]
    play(games, [[cheat] + [CarefulAgent(RULES)] * (g.n - 1) for g in games])
    assert spy.games is games                              # bind reaches the inner agent
    assert len(spy.seen) > 50
    for v, hands, deck, seat, n in spy.seen:
        want = {((o - seat) % n, s): c for o in range(n) for s, c in enumerate(hands[o])
                if c >= 0}
        assert v.memory == want
        assert not set(v.memory.values()) & set(deck)
    assert all(g.over for g in games)


def test_sight_keys_cards_as_a_views_memory_does():
    g = Game(RULES, 4, seed=3)
    for p in range(4):
        m = sight(g, p)
        assert len(m) == sum(c >= 0 for h in g.hands for c in h)
        own = {k: c for k, c in g.view(p).memory.items() if k[0] == 0}
        assert all(m[k] == c for k, c in own.items())     # agrees with what p remembers


def test_a_cheater_must_be_played_through_the_runner():
    with pytest.raises(RuntimeError):
        CheatAgent(CarefulAgent(RULES)).act_batch([Game(RULES, 2, seed=0).view(0)], [(0, 0)])


def test_specs_name_a_cheater_over_careful_or_a_checkpoint(tmp_path):
    a = make_agent("cheat:base=careful,call_max=99,call_lead=4", RULES)
    assert isinstance(a, CheatAgent) and a.inner.call_lead == 4 and a.inner.call_max == 99
    path = tmp_path / "net.pt"
    save(CambioNet(NetConfig(d_model=16, layers=1, heads=2)), path)
    b = make_agent(f"cheat:base={path}", RULES)
    assert isinstance(b, CheatAgent) and b.inner.name == str(path)


def test_sight_wins_more_than_careful_heads_up_and_at_six():
    from cambio.eval.arena import evaluate

    res = evaluate(make_agent("cheat:base=careful,call_max=99,call_lead=4", RULES),
                   CarefulAgent(RULES), RULES, sizes=(2, 6), games_per_size=300)
    assert res.by_n[6].share * 6 > 1.2
