"""The win model (ROADMAP 3.25): its targets, its input from the card predictor, its scores."""

import numpy as np
import pytest
import torch

from cambio.game import Game, load_rules
from cambio.nn.model import CambioNet
from cambio.train import predict as P
from cambio.train import winprob as W

NET = {"d_model": 16, "layers": 1, "heads": 2, "history": 6}


def _data(games=8, seed=3):
    cfg = W.WinConfig(net=NET, predictor=None)
    return P.generate({"cfg": cfg.as_dict(), "seed": seed, "games": games})


def test_targets_are_the_outcome_from_the_viewers_seat():
    d = _data()
    assert len(set(d["n"].tolist())) > 1   # mixed table sizes
    assert np.allclose(d["shares"].sum(1), 1)
    for i in range(len(d["n"])):   # nothing on absent seats
        assert (d["shares"][i, d["n"][i]:] == 0).all()


def test_a_card_probs_net_needs_the_predictors_output():
    cfg = W.WinConfig(net=NET, predictor="x.pt")
    net = CambioNet(cfg.net_config())
    d = _data(games=2)
    b = P.to_device(d, slice(0, 4), "cpu")
    mask = torch.ones(4, 6 + 48, dtype=torch.bool)
    with pytest.raises(ValueError, match="card_probs"):
        net(b["slots"].float(), b["glob"].float(), mask, b["n"].long())


def test_card_probs_cover_only_unknown_cards():
    pred = CambioNet(P.PredictConfig(net=NET).net_config())
    cfg = W.WinConfig(net=NET, predictor="x.pt")
    win = W.Win(CambioNet(cfg.net_config()), cfg, pred)
    d = _data(games=2)
    b = P.to_device(d, slice(0, 16), "cpu")
    cp = win.card_probs(b)
    unk = W.unknown(b["slots"])
    assert torch.allclose(cp.sum(-1)[unk], torch.ones(int(unk.sum())), atol=1e-5)
    assert (cp.sum(-1)[~unk] == 0).all()


def test_chance_scores_match_their_formulas_and_win_chances_sum_to_one():
    cfg = W.WinConfig(net=NET, predictor=None)
    win = W.Win(CambioNet(cfg.net_config()), cfg, None)
    d = _data(games=6)
    m = W.evaluate(win, d, "cpu")
    n = d["n"].astype(float)
    assert m["seat_ll0"] == pytest.approx(np.log(n).mean())
    assert m["n"] == len(n) and set(m["by_n"]) <= {"2", "3", "4", "5", "6"}
    assert "bits a view" in W.report(m)
    g = Game(load_rules(), 5, seed=1)
    w = W.win_chances(win, g, 2)
    assert w.shape == (5,) and w.sum() == pytest.approx(1, abs=1e-5)


@pytest.mark.slow
def test_tiny_training_run_and_the_table_shows_win_chances(tmp_path):
    from cambio.table import Session

    pcfg = P.PredictConfig(net=NET, name="p", iterations=1, games_per_iter=2, workers=1,
                           eval_every=1, eval_games=8, warmup=1, device="cpu")
    pred = P.train(pcfg, out_root=str(tmp_path), say=lambda *_: None) / "latest.pt"
    cfg = W.WinConfig(net=NET, name="w", predictor=str(pred), iterations=2, games_per_iter=4,
                      workers=1, eval_every=1, eval_games=8, warmup=1, device="cpu")
    out = W.train(cfg, out_root=str(tmp_path), say=lambda *_: None)
    m = W.eval_checkpoint(out / "latest.pt", games=3, device="cpu")
    assert m["n"] > 0
    s = Session(load_rules(), players=3, probs=True, predictor=str(pred),
                winprob=str(out / "latest.pt"), out=tmp_path, seed=0)
    st = s.state()
    assert st["winmodel"] and abs(sum(se["win"] for se in st["seats"]) - 1) < 1e-4
    s.new(8)  # trained at 2-6: no chances at 8 rather than a guess
    st = s.state()
    assert not st["winmodel"] and all("win" not in se for se in st["seats"])


def test_at_call_rows_are_every_players_view_once_a_game():
    cfg = W.WinConfig(net=NET, predictor=None, players=[3])
    d = P.generate({"cfg": cfg.as_dict(), "seed": 4, "games": 6, "at_call": True})
    called = int((d["caller"] == 0).sum())          # one caller's view per game with a call
    assert called > 0 and len(d["n"]) == 3 * called
    assert (d["caller"] >= 0).all() and set(d["caller"].tolist()) == {0, 1, 2}
    win = W.Win(CambioNet(cfg.net_config()), cfg, None)
    m = W.at_call(win, d, "cpu")
    allv = m["by"][("all views", None)]
    assert m["games"] == called and allv["views"] == len(d["n"])
    assert 1 / 3 <= allv["chance"] < 1 and 0 <= allv["net"] <= 1   # ties: more than one winner
    assert "net picks caller" in W.report_at_call(m)
