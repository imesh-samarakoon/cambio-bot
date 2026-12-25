"""The rating ladder: the Luce fit recovers known strengths; the ladder rates agents sensibly."""

import json
import math
import random

import numpy as np
import pytest

from cambio.agents.base import RandomAgent
from cambio.agents.heuristic import HeuristicAgent
from cambio.agents.specs import make_agent, parse_spec
from cambio.cli import main
from cambio.eval import ladder as L
from cambio.game import load_rules
from cambio.nn.model import CambioNet, NetConfig, save

RULES = load_rules()


def _simulate(theta, n, games, seed=0):
    """Tables of n distinct players; the winner drawn with probability g_i / sum(g)."""
    rng = random.Random(seed)
    tables, shares = [], []
    for _ in range(games):
        t = rng.sample(range(len(theta)), n)
        g = [math.exp(theta[p]) for p in t]
        w = rng.choices(range(n), weights=g)[0]
        tables.append(t)
        shares.append([1.0 if s == w else 0.0 for s in range(n)])
    return tables, shares


@pytest.mark.parametrize("n", [2, 4])
def test_fit_recovers_known_strengths(n):
    truth = np.array([0.0, 1.0, -1.0, 2.0, 0.5])
    tables, shares = _simulate(truth, n, 6000, seed=n)
    theta, se = L.fit(tables, shares, len(truth), anchor=0)
    assert theta[0] == 0 and se[0] == 0
    assert np.all(np.abs(theta - truth) < 3 * se + 1e-9), (theta, se)
    assert np.all(se[1:] < 0.1)


def test_fit_holds_fixed_players_and_splits_ties():
    tables = [[0, 1]] * 100
    shares = [[0.5, 0.5]] * 100  # every game tied: equal strength
    theta, _ = L.fit(tables, shares, 2, anchor=0)
    assert abs(theta[1]) < 1e-6
    theta, se = L.fit(tables, shares, 3, anchor=0, fixed={1: 0.7})
    assert theta[1] == 0.7 and se[1] == 0 and theta[2] == 0  # 2 never played: the prior's 0


def test_a_player_that_never_wins_gets_a_finite_rating():
    tables = [[0, 1]] * 200
    shares = [[1.0, 0.0]] * 200
    theta, se = L.fit(tables, shares, 2, anchor=0)
    assert -10 < theta[1] < -3 and np.isfinite(se[1])


def test_agent_specs():
    assert parse_spec("heuristic:call_threshold=4,x=true") == (
        "heuristic", {"call_threshold": 4, "x": True})
    assert parse_spec("runs/a:b/ckpt.pt") == ("runs/a:b/ckpt.pt", {})
    h = make_agent("heuristic:call_threshold=4.5", RULES)
    assert isinstance(h, HeuristicAgent) and h.call_threshold == 4.5
    assert h.name == "heuristic:call_threshold=4.5"
    with pytest.raises(ValueError):
        make_agent("bogus", RULES)


def test_ladder_rates_the_anchor_near_itself_and_random_far_below(tmp_path):
    path = tmp_path / "g.yml"
    path.write_text("players:\n  - {name: random, agent: random}\n"
                    "  - {name: heuristic, agent: heuristic}\n"
                    "  - {name: h4, agent: 'heuristic:call_threshold=4'}\n")
    g = L.Gauntlet.load(path)
    agents = L.gauntlet_agents(g, RULES)
    sizes = (2, 4)
    ratings, thetas = L.calibrate(g, agents, RULES, sizes, games=300)
    assert ratings["heuristic"].by_n[2] == (1000, 0)
    assert ratings["random"].mean < 800
    same = L.rate(HeuristicAgent(RULES), g, agents, thetas, RULES, sizes, games=300)
    rand = L.rate(RandomAgent(5), g, agents, thetas, RULES, sizes, games=300)
    assert abs(same.mean - 1000) < 3 * same.mean_se + 20
    assert rand.mean < same.mean - 200
    assert L.regressions([("heuristic", same), ("random", rand)])[0].startswith(
        "random is ")
    assert L.regressions([("random", rand), ("heuristic", same)]) == []


def test_gauntlet_errors(tmp_path):
    p = tmp_path / "g.yml"
    p.write_text("anchor: nobody\nplayers:\n  - {name: random, agent: random}\n")
    with pytest.raises(ValueError, match="anchor"):
        L.Gauntlet.load(p)
    p.write_text("players:\n  - {name: heuristic, agent: heuristic}\n"
                 "  - {name: m, agent: missing/ckpt.pt}\n")
    with pytest.raises(FileNotFoundError):
        L.Gauntlet.load(p)


def test_ladder_cli_rates_a_runs_checkpoints(tmp_path, capsys):
    run = tmp_path / "run"
    run.mkdir()
    net = CambioNet(NetConfig(d_model=16, layers=1, heads=2))
    for it in (10, 20):
        save(net, run / f"ckpt_{it:05d}.pt", iteration=it)
    g = tmp_path / "g.yml"
    g.write_text("players:\n  - {name: random, agent: random}\n"
                 "  - {name: heuristic, agent: heuristic}\n"
                 f"  - {{name: m10, agent: {run / 'ckpt_00010.pt'}}}\n")
    main(["ladder", str(run), "--gauntlet", str(g), "--games", "20",
          "--calibration-games", "30", "--sizes", "2,3"])
    out = capsys.readouterr().out
    assert "run@10" in out and "run@20" in out
    res = json.loads((run / "ladder.json").read_text())
    assert set(res["candidates"]) == {"run@10", "run@20"}
    assert res["gauntlet_ratings"]["heuristic"]["mean"] == 1000


def test_ladder_cli_names_each_file_by_its_run(tmp_path, capsys):
    net = CambioNet(NetConfig(d_model=16, layers=1, heads=2))
    files = []
    for run in ("a", "b"):
        (tmp_path / run).mkdir()
        save(net, tmp_path / run / "latest.pt", iteration=10)
        files.append(str(tmp_path / run / "latest.pt"))
    g = tmp_path / "g.yml"
    g.write_text("players:\n  - {name: random, agent: random}\n"
                 "  - {name: heuristic, agent: heuristic}\n")
    out = tmp_path / "l.json"
    main(["ladder", *files, files[0], "--gauntlet", str(g), "--games", "10",
          "--calibration-games", "20", "--sizes", "2", "--out", str(out)])
    names = set(json.loads(out.read_text())["candidates"])
    assert names == {"a/latest", "b/latest", "a/latest (2)"}
