"""Card prediction (ROADMAP 3.23): the data, the yardsticks and a tiny training run."""

import json

import numpy as np
import pytest
import torch

from cambio.env.encode import N_TOKENS
from cambio.game import cards
from cambio.nn.model import CambioNet
from cambio.train import predict as P

TINY = {"net": {"d_model": 16, "layers": 1, "heads": 2, "history": 6}, "keep": 0.5}


def _data(games=6, seed=1, **cfg):
    return P.generate({"cfg": P.PredictConfig(**{**TINY, **cfg}).as_dict(), "seed": seed,
                       "games": games})


def test_generate_is_deterministic_and_consistent():
    a, b = _data(), _data()
    for k in a:
        assert np.array_equal(a[k], b[k])
    r = len(a["n"])
    assert r > 0 and set(a["n"].tolist()) == {6}
    assert a["slots"].shape[:2] == a["cards"].shape == (r, N_TOKENS)
    assert np.allclose(a["count"].sum(1), 1, atol=1e-5)


def test_counting_never_rules_out_the_truth():
    """Card counting only removes cards the player has seen, so the true class of every hidden
    card keeps a positive chance."""
    d = _data(games=10)
    b = {k: torch.from_numpy(v) for k, v in d.items()}
    sel = P.hidden(b)
    assert sel.any()
    count = b["count"].unsqueeze(1).expand(-1, sel.shape[1], -1)[sel]
    truth = b["cards"][sel].long()
    assert (count.gather(1, truth[:, None]) > 0).all()


def test_hidden_cards_are_exactly_the_unknown_ones():
    d = _data(games=4)
    b = {k: torch.from_numpy(v) for k, v in d.items()}
    sel = P.hidden(b)
    known = b["slots"][..., P.S_CLS: P.S_CLS + cards.N_CLASSES].amax(-1) > 0
    present = b["cards"] >= 0
    assert not (sel & known).any()
    assert (sel | known | ~present).all()


def test_deck_prior_and_groups():
    prior = P.deck_prior(P.load_rules("standard"))
    assert prior.sum() == pytest.approx(1)
    assert prior[cards.RED_KING_CLASS] == prior[cards.BLACK_KING_CLASS] == pytest.approx(2 / 54)
    d = _data(games=4)
    g = P.groups_of(torch.from_numpy(d["slots"]), 6)
    assert g.shape == d["cards"].shape and set(g.unique().tolist()) <= {0, 1, 2, 3}


def test_a_perfect_predictor_scores_zero_loss():
    """evaluate() grades the net's probability of the truth: a net that puts all its mass on
    the true class scores ~0 nats and 100%; counting and the prior are unaffected."""
    d = _data(games=4)
    cfg = P.PredictConfig(**TINY)
    model = CambioNet(cfg.net_config())
    real = P.card_logits

    def oracle(_m, b):
        out = torch.full((*b["cards"].shape, cards.N_CLASSES), -30.0)
        return out.scatter(2, b["cards"].long().clamp(min=0).unsqueeze(-1), 30.0)

    P.card_logits = oracle
    try:
        m = P.evaluate(model, d, P.deck_prior(P.load_rules("standard")), "cpu", 6)
    finally:
        P.card_logits = real
    assert m["net"] < 1e-6 and m["net_acc"] == 1.0
    assert m["count"] < m["prior"]   # counting helps even with nothing learned
    assert "bits/card" in P.report(m)


@pytest.mark.slow
def test_tiny_training_run(tmp_path):
    cfg = P.PredictConfig(**TINY, name="t", iterations=2, games_per_iter=4, workers=1,
                          eval_every=1, eval_games=8, warmup=1, minibatch=256, device="cpu")
    out = P.train(cfg, out_root=str(tmp_path), say=lambda *_: None)
    recs = [json.loads(x) for x in (out / "metrics.jsonl").read_text().splitlines()]
    assert [r["iteration"] for r in recs] == [1, 2] and "eval" in recs[-1]
    m = P.eval_checkpoint(out / "latest.pt", games=2, device="cpu")
    assert m["cards"] > 0 and 0 < m["net"] < 5


def test_scores_by_table_size():
    cfg = P.PredictConfig(**TINY, players=[2, 8])
    d = P.generate({"cfg": cfg.as_dict(), "seed": 3, "games": 6})
    model = CambioNet(cfg.net_config())
    m = P.evaluate(model, d, P.deck_prior(P.load_rules("standard")), "cpu", 6)
    assert set(m["by_n"]) == set(d["n"].tolist()) <= {2, 8}
    assert sum(v["cards"] for v in m["by_n"].values()) == m["cards"]
    assert "players" in P.report(m) or len(m["by_n"]) == 1
