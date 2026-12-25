"""Belief heads (ROADMAP 3.10): targets from the true game in the slot tokens' layout, recorded
beside each decision, and a loss only on what the player does not know."""

import numpy as np
import torch

from cambio.agents.neural import NeuralAgent
from cambio.env.encode import S_CLS, encode_batch, truth
from cambio.env.runner import play
from cambio.game import Game, cards, load_rules
from cambio.game import actions as A
from cambio.nn.model import CambioNet, NetConfig, load, save
from cambio.train.config import TrainConfig
from cambio.train.ppo import belief_loss, ppo_update
from cambio.train.rollout import _to_batch

RULES = load_rules("standard")


def _games_and_agent(belief=True, n_games=12):
    torch.manual_seed(0)
    net = CambioNet(NetConfig(d_model=16, layers=1, heads=2, belief=belief))
    agent = NeuralAgent(net, RULES.values, record=True, seed=0, targets=belief)
    games = [Game(RULES, 2 + i % 5, seed=i) for i in range(n_games)]
    play(games, [[agent] * g.n for g in games])
    return games, agent


def test_truth_is_laid_out_as_the_slot_tokens_and_agrees_with_what_a_player_knows():
    g = Game(RULES, 4, seed=7)
    for p in range(4):
        classes, totals = truth(g, p, RULES.values)
        slots, *_ = encode_batch([g.view(p)], RULES.values)
        for rs in range(4):
            assert totals[rs] == g.hand_value((p + rs) % 4)
        occupied = classes >= 0
        assert (occupied == (slots[0, :, 0] > 0)).all()          # S_OCC
        known = occupied & (slots[0, :, S_CLS + cards.N_CLASSES] == 0)
        assert known.any()
        assert (slots[0, known, S_CLS:S_CLS + cards.N_CLASSES].argmax(-1) == classes[known]).all()
        assert (totals[4:] == 0).all()


def test_the_learner_records_targets_beside_each_decision():
    games, agent = _games_and_agent()
    batch = _to_batch(agent.buffer, games, 0.95)
    m = len(batch["action"])
    assert batch["cards"].shape == (m, A.MAX_SEATS * A.MAX_SLOTS)
    assert batch["totals"].shape == (m, A.MAX_SEATS)
    assert ((batch["cards"] >= 0) == (batch["slots"][..., 0] > 0)).all()


def test_without_belief_nothing_is_recorded_and_the_net_has_no_heads():
    games, agent = _games_and_agent(belief=False, n_games=3)
    assert "cards" not in agent.buffer[0]
    assert not hasattr(agent.model, "card_head")


def test_the_card_loss_counts_only_cards_the_player_does_not_know():
    games, agent = _games_and_agent()
    b = _to_batch(agent.buffer, games, 0.95)
    t = {k: torch.as_tensor(b[k]) for k in ("slots", "cards", "totals", "n")}
    idx = torch.arange(len(b["action"]))
    n_tok = A.MAX_SEATS * A.MAX_SLOTS
    perfect = torch.full((len(idx), n_tok, cards.N_CLASSES), -50.0)
    unknown = t["slots"][..., S_CLS + cards.N_CLASSES] > 0
    sel = (t["cards"] >= 0) & unknown
    perfect[sel] = perfect[sel].scatter(1, t["cards"][sel].unsqueeze(1), 50.0)
    # known positions get a wrong answer: they must not count
    perfect[(t["cards"] >= 0) & ~unknown, 0] = 100.0
    loss, acc, tot = belief_loss((perfect, t["totals"] / 10), t, idx)
    assert loss.item() < 1e-6 and acc.item() == 1.0 and tot.item() < 1e-9


def test_packing_keeps_the_belief_heads_the_same_function():
    games, agent = _games_and_agent()
    b = [torch.as_tensor(np.concatenate([x[k] for x in agent.buffer]))
         for k in ("slots", "glob", "mask", "n")]
    net = agent.model
    outs = []
    with torch.no_grad():
        for pack in (True, False):
            net.pack = pack
            _, _, (card, tot) = net(*b, return_belief=True)
            occ = b[0][..., 0] > 0
            outs.append((card[occ], tot))
    for x, y in zip(*outs, strict=True):
        torch.testing.assert_close(x, y, rtol=1e-4, atol=1e-5)


def test_an_update_with_the_belief_loss_learns_the_cards():
    games, agent = _games_and_agent(n_games=60)
    b = _to_batch(agent.buffer, games, 0.95)
    model = agent.model
    cfg = TrainConfig(epochs=1, minibatch=512, belief_coef=1.0, lr=3e-3)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    first = ppo_update(model, opt, b, cfg, "cpu")
    for _ in range(15):
        last = ppo_update(model, opt, b, cfg, "cpu")
    assert last["total_loss"] < first["total_loss"]
    assert last["card_loss"] < first["card_loss"]


def test_a_checkpoint_from_before_the_belief_heads_loads_without_them(tmp_path):
    net = CambioNet(NetConfig(d_model=16, layers=1, heads=2))
    cfg = net.config_dict()
    cfg.pop("belief")
    torch.save({"config": cfg, "state": net.state_dict()}, tmp_path / "old.pt")
    assert not load(tmp_path / "old.pt")[0].cfg.belief
    save(CambioNet(NetConfig(d_model=16, layers=1, heads=2, belief=True)), tmp_path / "b.pt")
    assert hasattr(load(tmp_path / "b.pt")[0], "card_head")
