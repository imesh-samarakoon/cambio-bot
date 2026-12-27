"""`cambio human` (ROADMAP 3.22): the terminal game, its card counting, record and Elo."""

import json
import random

import pytest

from cambio.game import Game, Phase, load_rules
from cambio.human import Quit, elo, expected_total, play_one, session, unseen

RULES = load_rules()


def _random_player(seed, said):
    """Answers each prompt with a random listed option (sometimes toggling probabilities)."""
    rng = random.Random(seed)

    def ask(_prompt):
        opts = []
        for line in reversed(said):
            t = line.strip()
            if t[:1].isdigit() and "." in t:
                opts.append(t.split(".")[0])
            elif opts:
                break
        if rng.random() < 0.05:
            return "p"
        return rng.choice(opts) if opts else "n"

    return ask


def test_counting_covers_exactly_the_cards_you_have_not_seen():
    """Unseen cards = the deck, every face-down card p does not remember, and a held card p
    cannot see; expected totals add the known cards to the unseen mean."""
    rng = random.Random(0)
    for seed in range(30):
        g = Game(RULES, 2, seed=seed)
        while not g.over:
            for p in range(2):
                hidden = sum(1 for o in range(2) for s, c in enumerate(g.hands[o])
                             if c >= 0 and (o, s) not in g.mem[p])
                held = g.held >= 0 and not (g.current == p or g.held_from_discard)
                assert sum(unseen(g, p).values()) == len(g.deck) + hidden + held
                known, unknown, ev = expected_total(g, p, p)
                assert unknown == 0 or ev != known
            g.step(rng.choice(g.legal_actions()))


@pytest.mark.parametrize("seat", [0, 1])
def test_a_whole_game_plays_and_is_recorded(seat):
    for seed in range(6):
        said = []
        rec = play_one(RULES, "careful", seat, seed, _random_player(seed, said), said.append)
        assert rec["seat"] == seat and len(rec["scores"]) == 2 and rec["share"] in (0, 0.5, 1)
        assert rec["margin"] == rec["scores"][1 - seat] - rec["scores"][seat]
        assert any("slam?" in line for line in said)   # asked after discards, known match or not
        assert rec["log"]


def test_you_are_asked_to_slam_after_every_discard():
    """Replaying the record: discards open slam windows for the human seat whatever it knows
    (unless the computer, asked first, slams before it)."""
    said = []
    rec = play_one(RULES, "careful", 0, 3, _random_player(1, said), said.append)
    g = Game(RULES, 2, seed=3, ask_always=(0,))
    asked = 0
    for *_, action in rec["log"]:
        n_discard = len(g.discard)
        g.step(action)
        if g.phase == Phase.SNAP and g.actor == 0 and len(g.discard) > n_discard:
            asked += 1
    assert asked and g.scores == rec["scores"]


def test_quit_abandons_the_game():
    with pytest.raises(Quit):
        play_one(RULES, "careful", 0, 0, lambda _p: "q", lambda _s: None)


def test_elo_rises_with_wins_and_sits_near_the_opponent_at_even():
    ref = {"names": ["heuristic", "careful"], "specs": ["heuristic", "careful"], "anchor": 0,
           "anchor_rating": 1000.0, "theta": [0.0, 0.3], "extra": {}}
    careful = 1000 + 400 / 2.302585 * 0.3
    win, se_w, opp = elo(ref, "careful", [1.0] * 20)
    lose, _, _ = elo(ref, "careful", [0.0] * 20)
    even, se_e, _ = elo(ref, "careful", [1.0, 0.0] * 10)
    assert opp == pytest.approx(careful)
    assert lose < even < win and win > careful > lose
    assert abs(even - careful) < 15 and se_e > 0
    ref["extra"]["x.pt"] = 0.5
    _, _, opp_x = elo(ref, "x.pt", [1.0])
    assert opp_x == pytest.approx(1000 + 400 / 2.302585 * 0.5)


def test_a_session_saves_each_game_and_takes_turns_going_first(tmp_path):
    said = []
    played = session(RULES, "careful", games=2, out=tmp_path, ask=_random_player(5, said),
                     say=said.append, seed=1, rated=False)
    rows = [json.loads(x) for x in (tmp_path / "games.jsonl").read_text().splitlines()]
    assert len(played) == 2 and [r["seat"] for r in rows] == [0, 1]
    assert any("vs careful: 2 games" in line for line in said)
