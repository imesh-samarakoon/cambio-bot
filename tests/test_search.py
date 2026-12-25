"""Decision-time search (ROADMAP 3.6): determinizations keep what the searcher knows and redeal
the rest; the searcher plays legal moves and searches only the decisions it is meant to."""

import random

import pytest

from cambio.agents.neural import NeuralAgent
from cambio.agents.search import SearchAgent, determinize
from cambio.agents.specs import make_agent
from cambio.env.runner import play
from cambio.eval.arena import evaluate
from cambio.game import Game, cards, load_rules
from cambio.game.engine import Phase
from cambio.nn.model import CambioNet, NetConfig, save

RULES = load_rules("standard")


def _mid_game(seed=4, n=4, steps=60):
    g = Game(RULES, n, seed=seed)
    rng = random.Random(seed)
    for _ in range(steps):
        if g.over:
            break
        g.step(rng.choice(g.legal_actions()))
    return g


def _multiset(g):
    held = [g.held] if g.held >= 0 else []
    return sorted([c for h in g.hands for c in h if c >= 0] + g.deck + g.discard + held)


def test_a_determinization_keeps_what_the_player_knows_and_redeals_the_rest():
    for seed in range(8):
        g = _mid_game(seed)
        if g.over:
            continue
        p = g.actor
        before = _multiset(g)
        changed = False
        for k in range(5):
            w = determinize(g, p, random.Random(k))
            assert _multiset(w) == before                       # the same cards, redealt
            assert w.mem[p] == g.mem[p]                         # what p knows is untouched
            for (o, s), c in g.mem[p].items():
                assert w.hands[o][s] == c
            assert w.discard == g.discard and len(w.deck) == len(g.deck)
            for q in range(g.n):                                # memories name their cards
                assert all(w.hands[o][s] == c for (o, s), c in w.mem[q].items())
                assert set(w.mem[q]) == set(g.mem[q])
            changed |= w.hands != g.hands
            assert w.legal_actions() == g.legal_actions()
        assert changed
        assert len(cards.make_deck(RULES.num_decks, RULES.jokers_per_deck)) == len(before)


def _net():
    return NeuralAgent(CambioNet(NetConfig(d_model=16, layers=1, heads=2)), RULES.values, seed=1)


@pytest.mark.parametrize("depth", [0, 3, None])
def test_the_searcher_plays_whole_games_and_searches_only_calls_and_king_swaps(depth):
    agent = SearchAgent(_net(), worlds=3, depth=depth, gate=0.0, seed=2)
    seen = []
    real = agent._search

    def spy(g, p, options):
        seen.append((g.phase, tuple(options)))
        return real(g, p, options)

    agent._search = spy
    games = [Game(RULES, n, seed=10 + n) for n in (2, 3, 5)]
    play(games, [[agent] * g.n for g in games])
    assert all(g.over for g in games)
    assert agent.searches == len(seen) > 0
    for phase, options in seen:                           # call vs play on; keep vs swap
        assert options in ((4, 5),) if phase == Phase.KING_DECIDE else options in ((2, 0), (2, 1))
        assert phase in (Phase.KING_DECIDE, Phase.TURN_START)
    assert 0 <= agent.changed <= agent.searches


@pytest.mark.parametrize("gate", [None, 1.01])     # the default (no call search); none passes
def test_the_gate_skips_calls_the_network_would_not_consider(gate):
    agent = SearchAgent(_net(), worlds=2, depth=0, gate=gate, seed=2)
    seen = []
    real = agent._search
    agent._search = lambda g, p, options: seen.append(tuple(options)) or real(g, p, options)
    games = [Game(RULES, n, seed=20 + n) for n in (2, 4, 6)]
    play(games, [[agent] * g.n for g in games])
    assert all(g.over for g in games)
    assert all(o == (4, 5) for o in seen)                 # only king swaps are searched


def test_search_spec_and_eval(tmp_path):
    path = tmp_path / "m.pt"
    save(CambioNet(NetConfig(d_model=16, layers=1, heads=2)), path, iteration=1)
    agent = make_agent(f"search:ckpt={path},worlds=2,depth=none", RULES, seed=1)
    assert isinstance(agent, SearchAgent) and agent.depth is None and agent.worlds == 2
    assert agent.gate is None
    assert make_agent(f"search:ckpt={path},gate=0.1", RULES, seed=1).gate == 0.1
    agent = make_agent(f"search:worlds=2,ckpt={path}", RULES, seed=1)
    assert agent.depth == 4 and agent.read == "self"         # the defaults
    ev = evaluate(agent, make_agent("heuristic", RULES), RULES, sizes=(2, 3), games_per_size=4)
    assert set(ev.by_n) == {2, 3}
    with pytest.raises(ValueError):
        make_agent("search:worlds=2", RULES)


@pytest.mark.parametrize("read", ["actor", "self"])
def test_the_value_is_read_from_the_actor_or_the_searcher(read):
    agent = SearchAgent(_net(), worlds=1, depth=0, gate=0.0, read=read, seed=2)
    games = [Game(RULES, n, seed=40 + n) for n in (2, 5)]
    play(games, [[agent] * g.n for g in games])
    assert all(g.over for g in games) and agent.searches > 0
    with pytest.raises(ValueError):
        SearchAgent(_net(), read="nobody")
