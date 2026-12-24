"""Sample games: recorded compactly, replayed exactly, reviewable; saved during training."""

import io
import json

import pytest

from cambio.agents.base import RandomAgent
from cambio.agents.heuristic import HeuristicAgent
from cambio.eval import review as review_mod
from cambio.eval.samples import load_games, record_game, replay, sample_game, save_game
from cambio.game import cards, load_rules
from cambio.nn.model import CambioNet, NetConfig
from cambio.train.ppo import sample_generations

RULES = load_rules()


def test_replay_rebuilds_the_game_exactly():
    for seed in range(10):
        n = 2 + seed % 5
        agents = [HeuristicAgent(RULES) if p % 2 else RandomAgent(seed) for p in range(n)]
        rec = record_game(agents, RULES, n, seed, memory=([None, 3] * 3)[:n])
        rec = json.loads(json.dumps(rec))  # what a saved file holds
        r = replay(rec, cards.name)
        assert r.matches_record
        assert sum(len(t.events) for t in r.turns) == len(rec["steps"])
        assert all(e.text for t in r.turns for e in t.events)


def test_record_game_respects_per_seat_memory():
    rec = record_game([HeuristicAgent(RULES)] * 3, RULES, 3, 1, memory=[2, None, 4])
    r = replay(rec, cards.name)
    assert r.matches_record
    for t in r.turns:
        assert len(t.state.memory[0]) <= 2 and len(t.state.memory[2]) <= 4


def test_sampled_neural_game_carries_the_models_thinking(tmp_path):
    net = CambioNet(NetConfig(d_model=32, layers=1, heads=2))
    rec = sample_game(net, RULES, [4], [None, 3], seed=5, generation=40)
    save_game(rec, tmp_path / "games" / "gen_00040.json")
    (loaded,) = load_games(tmp_path)  # a run directory finds its games/
    assert loaded["generation"] == 40 and loaded["n"] == 4
    events = [e for t in replay(loaded, cards.name).turns for e in t.events]
    assert all(e.chosen_p is not None and len(e.win) == 4 for e in events)


def test_sample_generations_are_evenly_spaced():
    assert sample_generations(0, 200, 10) == set(range(20, 201, 20))
    assert sample_generations(0, 5, 10) == {1, 2, 3, 4, 5}
    assert sample_generations(100, 50, 5) == {110, 120, 130, 140, 150}
    assert sample_generations(0, 100, 0) == set()


def _two_games(tmp_path):
    for gen, seed in ((10, 1), (20, 2)):
        rec = record_game([HeuristicAgent(RULES)] * 3, RULES, 3, seed, generation=gen)
        save_game(rec, tmp_path / "games" / f"gen_{gen:05d}.json")


def test_review_prints_every_turn_and_the_end(tmp_path):
    _two_games(tmp_path)
    out = io.StringIO()
    review_mod.review(tmp_path, interactive=False, color=False, out=out)
    text = out.getvalue()
    assert text.count("Game over") == 2
    assert "Generation 10" in text and "Generation 20" in text
    assert "\033[" not in text


def test_interactive_review_navigates(tmp_path, monkeypatch, capsys):
    _two_games(tmp_path)
    keys = iter(["2", "", "", "b", "t 3", "e", "p", "n", "l", "", "q"])
    monkeypatch.setattr("builtins.input", lambda _prompt="": next(keys))
    replays = [replay(r, cards.name) for r in load_games(tmp_path)]
    review_mod._interactive(replays, review_mod.Style(False), None)
    shown = capsys.readouterr().out
    assert "game 2 of 2" in shown and "Game over" in shown and "#   gen" in shown


@pytest.mark.slow
def test_training_saves_sample_games(tmp_path):
    from cambio.train.config import load_config
    from cambio.train.ppo import train

    cfg = load_config("configs/train/smoke.yml", out_dir=str(tmp_path), iterations=3, workers=1,
                      games_per_iter=8, eval_games=4, sample_games=2, sample_same_deal=True)
    train(cfg)
    games = load_games(tmp_path / "smoke")
    assert [g["generation"] for g in games] == [2, 3]  # 3 iterations, 2 samples: 1.5 -> 2, 3
    assert games[0]["seed"] == games[1]["seed"]  # the same deal both times
