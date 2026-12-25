"""The table-size curriculum (ROADMAP 3.2): weights by how far each size is behind, a floor for
every size, uniform when off; rollouts sample by them; training records them."""

import json
import math

import pytest

from cambio.eval.arena import EvalResult, SizeResult
from cambio.train.curriculum import SizeCurriculum


def test_uniform_when_off_or_before_any_evaluation():
    assert SizeCurriculum([2, 3, 4], strength=0.0).weights() == pytest.approx([1 / 3] * 3)
    c = SizeCurriculum([2, 3, 4], strength=0.8)
    assert c.weights() == pytest.approx([1 / 3] * 3)
    c.update({2: 1.1, 3: 1.1, 4: 1.1})            # all level: nothing is behind
    assert c.weights() == pytest.approx([1 / 3] * 3)


def test_the_size_furthest_behind_gets_the_most_games_and_every_size_keeps_its_floor():
    c = SizeCurriculum([2, 3, 4, 5], strength=0.6, ema=1.0)
    c.update({2: 0.9, 3: 1.0, 4: 1.2, 5: 1.2})
    w = dict(zip(c.sizes, c.weights(), strict=True))
    assert sum(w.values()) == pytest.approx(1.0)
    assert w[2] > w[3] > w[4] == pytest.approx(w[5]) == pytest.approx(0.4 / 4)
    gaps = c.gaps()
    assert gaps[2] == pytest.approx(math.log(1.2 / 0.9))
    assert w[2] == pytest.approx(0.1 + 0.6 * gaps[2] / sum(gaps.values()))


def test_levels_are_smoothed_across_evaluations_and_other_sizes_ignored():
    c = SizeCurriculum([2, 3], strength=1.0, ema=0.5)
    c.update({2: 1.0, 3: 1.0, 6: 0.1})            # 6 is not trained: ignored
    c.update({2: math.e ** -1, 3: 1.0})
    assert c.level[2] == pytest.approx(-0.5) and 6 not in c.level
    assert c.weights() == pytest.approx([1.0, 0.0])


def test_bad_settings_are_refused():
    with pytest.raises(ValueError):
        SizeCurriculum([2], strength=1.5)
    with pytest.raises(ValueError):
        SizeCurriculum([2], strength=0.5, ema=0.0)


def test_eval_result_reports_its_worst_size():
    def size(n, rel):
        return SizeResult(n=n, games=10, share=rel / n, score=5.0, opp_score=5.0)

    ev = EvalResult({2: size(2, 1.02), 3: size(3, 1.2), 4: size(4, 0.97)})
    assert ev.worst == (4, pytest.approx(0.97))
    assert ev.as_dict()["rel_worst"] == pytest.approx(0.97)
    assert "worst size: n=4 at 0.970" in ev.table()


def test_rollouts_sample_table_sizes_by_the_curriculums_weights(monkeypatch):
    from cambio.nn.model import CambioNet, NetConfig
    from cambio.train import rollout
    from cambio.train.config import TrainConfig
    from cambio.train.ppo import _cpu_state

    seen = []
    real = rollout.Game

    def game(rules, n, **kw):
        seen.append(n)
        return real(rules, n, **kw)

    monkeypatch.setattr(rollout, "Game", game)
    cfg = TrainConfig(players=[2, 4, 6], net=NetConfig(d_model=16, layers=1, heads=2)).as_dict()
    cfg["net"] = NetConfig(d_model=16, layers=1, heads=2).__dict__
    net = CambioNet(NetConfig(d_model=16, layers=1, heads=2))
    rollout.collect({"cfg": cfg, "weights": _cpu_state(net), "games": 6, "seed": 3,
                     "size_weights": [0.0, 0.0, 1.0]})
    assert seen == [6] * 6


@pytest.mark.slow
def test_training_records_the_curriculums_weights(tmp_path):
    from cambio.train.config import load_config
    from cambio.train.ppo import train

    cfg = load_config("configs/train/smoke.yml", out_dir=str(tmp_path), iterations=4, workers=1,
                      games_per_iter=8, eval_games=4, size_curriculum=0.5)
    train(cfg)
    recs = [json.loads(x) for x in (tmp_path / "smoke" / "metrics.jsonl").read_text().splitlines()]
    evals = [r for r in recs if "size_w_n2" in r]
    assert [r["iter"] for r in evals] == [2, 4]
    for r in evals:
        assert sum(r[f"size_w_n{n}"] for n in cfg.players) == pytest.approx(1.0, abs=1e-2)
        assert min(r[f"size_w_n{n}"] for n in cfg.players) >= 0.5 / 3 - 1e-3
        assert "vs_careful_rel_worst" in r
