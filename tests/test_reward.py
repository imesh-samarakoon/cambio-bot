"""Reward variants (ROADMAP 3.5): every kind pays shares of 1, parity 1/n, and orders seats by
their hands; training runs with each."""

import json

import pytest

from cambio.train.rollout import outcome


class Done:
    def __init__(self, scores):
        self.scores = scores
        self.n = len(scores)
        best = min(scores)
        w = [p for p in range(self.n) if scores[p] == best]
        self.shares = [1 / len(w) if p in w else 0.0 for p in range(self.n)]


@pytest.mark.parametrize("kind", ["win", "rank", "margin"])
def test_every_kind_pays_shares_of_one_and_is_level_when_hands_are(kind):
    for scores in ([3, 10, 7], [0, 1], [5, 5, 5, 5], [12, 2, 2, 9, 30, -1]):
        got = outcome(Done(scores), kind)
        assert sum(got) == pytest.approx(1.0)
        order = sorted(range(len(scores)), key=scores.__getitem__)
        assert all(got[a] >= got[b] - 1e-12 for a, b in zip(order, order[1:], strict=False))
    assert outcome(Done([5, 5, 5, 5]), kind) == pytest.approx([0.25] * 4)


def test_rank_is_the_borda_share_and_margin_follows_the_gap():
    assert outcome(Done([3, 10, 7]), "rank") == pytest.approx([2 / 3, 0.0, 1 / 3])
    assert outcome(Done([1, 1, 9]), "rank") == pytest.approx([0.5, 0.5, 0.0])
    near, far = outcome(Done([4, 5]), "margin"), outcome(Done([4, 25]), "margin")
    assert 0.5 < near[0] < far[0] < 1.0      # the same win pays more by a wider margin
    assert outcome(Done([4, 5]), "win") == outcome(Done([4, 25]), "win") == [1.0, 0.0]
    with pytest.raises(ValueError):
        outcome(Done([1, 2]), "points")


def test_config_refuses_an_unknown_reward():
    from cambio.train.config import load_config

    with pytest.raises(ValueError):
        load_config("configs/train/smoke.yml", reward="points")


@pytest.mark.slow
@pytest.mark.parametrize("kind", ["rank", "margin"])
def test_training_runs_with_each_reward(tmp_path, kind):
    from cambio.train.config import load_config
    from cambio.train.ppo import train

    cfg = load_config("configs/train/smoke.yml", out_dir=str(tmp_path), iterations=2, workers=1,
                      games_per_iter=8, eval_games=4, reward=kind)
    train(cfg)
    recs = [json.loads(x) for x in (tmp_path / "smoke" / "metrics.jsonl").read_text().splitlines()]
    assert len(recs) == 2 and all(r["v_loss"] > 0 for r in recs)
