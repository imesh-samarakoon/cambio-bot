"""The league (ROADMAP 3.3): head-to-head results, PFSP picks, the exploiter in training."""

import json
import random

import pytest

from cambio.train.league import League, head_to_head


def test_head_to_head_is_even_at_parity_at_every_table_size():
    for n in (2, 3, 6):
        assert head_to_head(1 / n, n) == pytest.approx(0.5)
    assert head_to_head(1.0, 4) == 1.0 and head_to_head(0.0, 4) == 0.0
    assert head_to_head(0.5, 3) == pytest.approx(0.5 / (0.5 + 0.25))


def test_uniform_without_pfsp_and_the_pool_keeps_its_newest():
    lg = League(size=3)
    for i in range(5):
        lg.add(f"main@{i}", {"w": i})
    assert [e.id for e in lg.entries] == ["main@2", "main@3", "main@4"]
    assert lg.weights() == [1.0, 1.0, 1.0]
    rng = random.Random(0)
    picks = {lg.pick(rng).id for _ in range(100)}
    assert picks == {"main@2", "main@3", "main@4"}


def test_pfsp_favours_the_snapshots_that_beat_the_learner():
    lg = League(size=5, pfsp=2.0)
    lg.add("easy", {})
    lg.add("hard", {})
    lg.record("easy", 0.9, 10)
    lg.record("hard", 0.4, 10)
    lg.record("nobody", 0.1, 10)              # not in the pool: ignored
    assert [e.x for e in lg.entries] == pytest.approx([0.9, 0.4])
    assert lg.weights() == pytest.approx([0.1 ** 2, 0.6 ** 2])
    rng = random.Random(1)
    hard = sum(lg.pick(rng).id == "hard" for _ in range(2000))
    assert hard / 2000 == pytest.approx(0.36 / 0.37, abs=0.03)
    s = lg.summary()
    assert s["league_x_min"] == 0.4 and s["league_hardest"] == "hard"


def test_results_are_smoothed_after_the_first_batch():
    lg = League(pfsp=1.0, ema=0.5)
    lg.add("a", {})
    lg.record("a", 0.2, 4)                    # first batch: taken as is
    lg.record("a", 0.6, 4)
    assert lg.entries[0].x == pytest.approx(0.4) and lg.entries[0].games == 8
    lg.record("a", 0.0, 0)                    # no games: no change
    assert lg.entries[0].x == pytest.approx(0.4)


def test_rollouts_report_the_learners_league_results():
    from cambio.nn.model import CambioNet, NetConfig
    from cambio.train import rollout
    from cambio.train.config import TrainConfig
    from cambio.train.ppo import _cpu_state

    net_cfg = NetConfig(d_model=16, layers=1, heads=2)
    cfg = TrainConfig(players=[3], net=net_cfg, league_frac=1.0).as_dict()
    cfg["net"] = net_cfg.__dict__
    w = _cpu_state(CambioNet(net_cfg))
    out = rollout.collect({"cfg": cfg, "weights": w, "games": 6, "seed": 2, "opponent": w})
    assert out["league_games"][0] == 6 and 0.0 <= out["league_x"][0] <= 1.0
    out = rollout.collect({"cfg": cfg, "weights": w, "games": 6, "seed": 2, "opponent": None})
    assert out["league_games"][0] == 0


@pytest.mark.slow
def test_training_with_pfsp_and_an_exploiter(tmp_path):
    from cambio.train.config import load_config
    from cambio.train.ppo import train

    cfg = load_config("configs/train/smoke.yml", out_dir=str(tmp_path), iterations=4, workers=1,
                      games_per_iter=8, eval_games=4, snapshot_every=1, pfsp=2.0,
                      league_frac=0.5, exploiter_frac=0.5, exploiter_every=2)
    train(cfg)
    recs = [json.loads(x) for x in (tmp_path / "smoke" / "metrics.jsonl").read_text().splitlines()]
    assert all(0.0 <= r["exploiter_x"] <= 1.0 and "exploiter_v_loss" in r for r in recs)
    # snapshots join from the first iteration, the exploiter's every second
    assert "league_x" not in recs[0] and "league_x" in recs[1]
    assert all(0.0 <= r["league_x"] <= 1.0 for r in recs[1:])


@pytest.mark.slow
def test_exploit_trains_a_best_response_to_a_frozen_agent(tmp_path, capsys, monkeypatch):
    from pathlib import Path

    from cambio.cli import main

    smoke = str(Path("configs/train/smoke.yml").resolve())
    monkeypatch.chdir(tmp_path)                 # the run goes to tmp_path/runs/br
    main(["exploit", "random", "--config", smoke, "--iterations", "2", "--games", "4",
          "--name", "br"])
    assert "best response (2 iterations) vs a field of random" in capsys.readouterr().out
    res = json.loads((tmp_path / "runs" / "br" / "exploit.json").read_text())
    assert res["target"] == "random" and res["rel_mean"] > 0
    lines = (tmp_path / "runs" / "br" / "metrics.jsonl").read_text().splitlines()
    recs = [json.loads(x) for x in lines]
    assert all("train_vs_x" in r and "league_x" not in r for r in recs)
    assert "vs_random_rel_mean" in recs[-1]


def test_exploit_starts_from_the_target_checkpoint(tmp_path, capsys, monkeypatch):
    from pathlib import Path

    from cambio.cli import main
    from cambio.nn.model import CambioNet, NetConfig, save

    smoke = str(Path("configs/train/smoke.yml").resolve())
    monkeypatch.chdir(tmp_path)
    target = tmp_path / "t.pt"
    save(CambioNet(NetConfig(d_model=16, layers=1, heads=2)), target, iteration=7)
    main(["exploit", str(target), "--config", smoke, "--iterations", "1", "--games", "2",
          "--name", "warm"])
    res = json.loads((tmp_path / "runs" / "warm" / "exploit.json").read_text())
    assert res["init"] == str(target)
    stamps = json.loads((tmp_path / "runs" / "warm" / "run.json").read_text())["stamps"]
    assert stamps[-1]["initialized_from"] == str(target) and stamps[-1]["start_iteration"] == 0
    main(["exploit", str(target), "--config", smoke, "--iterations", "1", "--games", "2",
          "--name", "cold", "--fresh"])
    assert json.loads((tmp_path / "runs" / "cold" / "exploit.json").read_text())["init"] is None
