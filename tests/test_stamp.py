"""Run metadata: stamps on checkpoints, the rules hash, and warnings when a checkpoint is
played under other rules or code."""

import pytest

from cambio.agents.specs import make_agent
from cambio.cli import main
from cambio.eval.samples import record_game
from cambio.game import load_rules
from cambio.nn.model import CambioNet, NetConfig, load, save
from cambio.stamp import describe, git_commit, mismatches, observation, rules_hash, stamp

RULES = load_rules()


def test_rules_hash_tracks_every_rule():
    assert rules_hash(RULES) == rules_hash(load_rules())
    assert rules_hash(RULES) != rules_hash(RULES.with_(snap_owner_first=True))
    assert len(rules_hash(RULES)) == 12


def test_stamp_contents():
    s = stamp(RULES, {"name": "x"}, start_iteration=3)
    assert s["commit"] == git_commit() and s["commit"] != ""
    assert s["observation"] == observation() and s["start_iteration"] == 3
    assert "run x, commit" in describe(s)
    assert describe(None).startswith("unstamped")
    assert mismatches(s, RULES) == []
    assert "snap_owner_first" in mismatches(s, RULES.with_(snap_owner_first=True))[0]


def _ckpt(tmp_path, **stamp_extra):
    net = CambioNet(NetConfig(d_model=16, layers=1, heads=2))
    s = stamp(RULES, {"name": "t"})
    s.update(stamp_extra)
    path = tmp_path / "m.pt"
    save(net, path, iteration=7, stamp=s)
    return path


def test_loading_under_other_rules_warns(tmp_path):
    path = _ckpt(tmp_path)
    with pytest.warns(UserWarning, match="other rules"):
        make_agent(str(path), RULES.with_(lock_caller=True))


def test_loading_another_observation_layout_fails_clearly(tmp_path):
    path = _ckpt(tmp_path, observation={**observation(), "global_dim": 1})
    with pytest.raises(ValueError, match="observation layout"):
        load(path)


def test_info_prints_the_stamp(tmp_path, capsys):
    path = _ckpt(tmp_path)
    main(["info", str(path), str(tmp_path)])
    out = capsys.readouterr().out
    assert f"iteration 7, run t, commit {git_commit()}, rules {rules_hash(RULES)}" in out
    assert "no run.json" in out


def test_sample_games_record_the_commit():
    rec = record_game([make_agent("heuristic", RULES)] * 2, RULES, 2, 0)
    assert rec["commit"] == git_commit()


def test_a_rule_added_later_counts_as_its_default_for_older_checkpoints():
    from cambio.stamp import mismatches, rules_to_dict, stamp

    s = stamp(RULES)
    old = {k: v for k, v in rules_to_dict(RULES).items() if k != "snap_owner_first"}
    s["rules"], s["rules_hash"] = old, "0" * 12
    assert mismatches(s, RULES) == []
    assert "snap_owner_first" in mismatches(s, RULES.with_(snap_owner_first=True))[0]
