"""The learner's speed options (ROADMAP Phase 2, speed at scale): half precision and
``torch.compile`` change how the update computes, never what the network is: float32 stays the
default, masks stay finite under autocast, a compiled trunk computes what the plain one does and
saves the same checkpoint, and training runs end to end with both on (slow)."""

import json
from dataclasses import replace

import numpy as np
import pytest
import torch

from cambio.env.encode import S_CLS
from cambio.game import cards
from cambio.nn.model import CambioNet, NetConfig
from cambio.train import profile as P
from cambio.train.config import TrainConfig, load_config
from cambio.train.ppo import autocast, ppo_update, prepare, scaler_for

TINY = dict(players=[2, 3], net=NetConfig(d_model=16, layers=1, heads=2, belief=True),
            games_per_iter=8, workers=2, epochs=2, minibatch=64, eval_games=2, eval_every=10,
            device="cpu")
CPU = torch.device("cpu")


@pytest.fixture(autouse=True)
def _one_thread_cpu_kernels():
    """Training compiles on the GPU; these tests compile for the CPU, whose generated kernels
    use OpenMP. With two OpenMP runtimes in the process (torch's bundled libomp and the one the
    kernels link, e.g. under an Anaconda Python) a parallel kernel can deadlock: run them on one
    thread here."""
    import torch._inductor.config as inductor

    with inductor.patch({"cpp.threads": 1}):
        yield


def _setup():
    cfg = TrainConfig(**TINY)
    torch.manual_seed(0)
    model = CambioNet(cfg.net).eval()
    out = P.collect(P._tasks(cfg, model, P.random.Random(0))[0])
    batch = {k: v for k, v in out.items() if k not in ("n_games", "mean_len")}
    return cfg, model, batch


def _update(cfg, model, batch, **opts):
    m = CambioNet(cfg.net)
    m.load_state_dict(P._cpu_state(model))
    run = replace(cfg, **opts)
    prepare(m.eval(), run)
    opt = torch.optim.SGD(m.parameters(), lr=0.01)
    torch.manual_seed(1)
    stats = ppo_update(m, opt, batch, run, CPU)
    return {k: v.numpy() for k, v in P._cpu_state(m).items()}, stats


def test_float32_is_the_default_and_unchanged():
    cfg, model, batch = _setup()
    assert cfg.precision == "fp32" and not cfg.compile
    a, _ = _update(cfg, model, batch, trunk_rows=0)
    b, _ = _update(cfg, model, batch, precision="fp32", trunk_rows=0)
    for k in a:
        np.testing.assert_array_equal(a[k], b[k])
    assert not scaler_for(cfg, CPU).is_enabled()


@pytest.mark.parametrize("precision", ["bf16", "fp16"])
def test_half_precision_update_tracks_float32(precision):
    """Autocast changes the arithmetic, not the update: losses close to float32's, every
    weight finite, the step in the same direction."""
    cfg, model, batch = _setup()
    base, s32 = _update(cfg, model, batch)
    half, s16 = _update(cfg, model, batch, precision=precision)
    start = {k: v.numpy() for k, v in P._cpu_state(model).items()}
    assert all(np.isfinite(v).all() for v in half.values())
    for k in ("pi_loss", "v_loss", "entropy", "card_loss"):
        assert s16[k] == pytest.approx(s32[k], rel=0.05, abs=0.01), k
    d32 = np.concatenate([(base[k] - start[k]).ravel() for k in start])
    d16 = np.concatenate([(half[k] - start[k]).ravel() for k in start])
    assert d32 @ d16 / (np.linalg.norm(d32) * np.linalg.norm(d16)) > 0.9


def test_masks_stay_float32_under_autocast():
    """-1e9 does not fit in float16 (it becomes -inf): the model masks in float32."""
    cfg, model, batch = _setup()
    t = {k: torch.as_tensor(batch[k]) for k in ("slots", "glob", "mask", "n")}
    with autocast(replace(cfg, precision="fp16"), CPU):
        logits, values, (cards, totals) = model(t["slots"], t["glob"], t["mask"], t["n"],
                                                return_belief=True)
    assert {x.dtype for x in (logits, values, cards, totals)} == {torch.float32}
    assert torch.isfinite(logits).all() and (logits[~t["mask"]] == -1e9).all()


def test_trunk_rows_are_the_same_network():
    """Rows run in groups by length: the outputs that are ever read, and every gradient, are
    the whole batch's at once."""
    cfg, model, batch = _setup()
    t = {k: torch.as_tensor(batch[k]) for k in ("slots", "glob", "mask", "n", "cards")}
    lengths = (~model.skipped(t["slots"], t["n"])).sum(1)
    assert lengths.min() < lengths.max()          # rows of different lengths, so groups differ
    known = t["slots"][..., S_CLS + cards.N_CLASSES] == 0   # belief targets: unknown cards
    got = []
    rows = -(-len(lengths) // 3)                     # three groups
    for trunk_rows in (0, rows):
        m = CambioNet(cfg.net)
        m.load_state_dict(model.state_dict())
        prepare(m.train(), replace(cfg, trunk_rows=trunk_rows))
        logits, values, (card, totals) = m(t["slots"], t["glob"], t["mask"], t["n"],
                                           return_belief=True)
        read = (t["cards"] >= 0) & ~known
        loss = (logits[t["mask"]].sum() + values.sum() + card[read].sum() + totals.sum())
        loss.backward()
        got.append((logits[t["mask"]], values, card[read], totals,
                    {k: p.grad.clone() for k, p in m.named_parameters()}))
    for a, b in zip(got[0][:4], got[1][:4], strict=True):
        torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-5)
    for k in got[0][4]:   # sums over thousands of rows, added in another order: rounding
        torch.testing.assert_close(got[0][4][k], got[1][4][k], rtol=1e-4, atol=1e-4)


def test_micro_batches_take_the_same_step():
    """The gradient summed over pieces of a minibatch is the whole minibatch's: the same update,
    up to the order of float sums, belief losses included (their means weighted by terms)."""
    cfg, model, batch = _setup()
    a, sa = _update(cfg, model, batch, trunk_rows=0)
    b, sb = _update(cfg, model, batch, trunk_rows=0, micro_batch=13)
    for k in a:
        np.testing.assert_allclose(a[k], b[k], rtol=1e-4, atol=1e-5)
    for k in ("pi_loss", "v_loss", "card_loss", "total_loss", "card_acc"):
        assert sa[k] == pytest.approx(sb[k], rel=1e-4, abs=1e-6)
    assert sa["minibatches"] == sb["minibatches"]


def test_variants_parse():
    assert P.variant("") == {}
    assert P.variant("precision=fp16, compile=true") == {"precision": "fp16", "compile": True}
    assert P.variant("trunk_rows=1024") == {"trunk_rows": 1024}
    for bad in ("precision=fp8", "compile=yes", "lr=1", "trunk_rows=-1"):
        with pytest.raises(ValueError):
            P.variant(bad)


def test_a_variant_that_fails_is_reported_not_fatal(monkeypatch):
    cfg, model, batch = _setup()
    real = P.prepare

    def picky(m, run):
        if run.precision == "bf16":
            raise RuntimeError("not on this device")
        return real(m, run)

    monkeypatch.setattr(P, "prepare", picky)
    rows = P.profile_update(cfg, model, batch, ["cpu"], [64], repeats=1,
                            variants=["", "precision=bf16"])
    assert "wall_s" in rows[0] and rows[1]["error"] == "RuntimeError: not on this device"


def test_unknown_precision_is_refused():
    with pytest.raises(ValueError, match="precision"):
        load_config(None, precision="fp8")


@pytest.mark.slow
def test_compiled_trunk_is_the_same_network():
    cfg, model, batch = _setup()
    t = {k: torch.as_tensor(batch[k]) for k in ("slots", "glob", "mask", "n")}
    compiled = CambioNet(cfg.net)
    compiled.load_state_dict(model.state_dict())
    prepare(compiled.eval(), replace(cfg, compile=True))
    assert compiled.state_dict().keys() == model.state_dict().keys()
    with torch.no_grad():
        want = model(t["slots"], t["glob"], t["mask"], t["n"])
        got = compiled(t["slots"], t["glob"], t["mask"], t["n"])
    for w, g in zip(want, got, strict=True):
        torch.testing.assert_close(g, w, rtol=1e-4, atol=1e-4)


@pytest.mark.slow
def test_training_runs_with_compile_and_half_precision(tmp_path):
    from cambio.nn.model import load
    from cambio.train.ppo import train

    cfg = load_config("configs/train/smoke.yml", out_dir=str(tmp_path), iterations=2, workers=1,
                      games_per_iter=8, eval_games=4, device="cpu", precision="bf16",
                      compile=True)
    train(cfg)
    recs = [json.loads(x) for x in (tmp_path / "smoke" / "metrics.jsonl").read_text().splitlines()]
    assert [r["iter"] for r in recs] == [1, 2]
    assert all(np.isfinite(r["pi_loss"]) and np.isfinite(r["v_loss"]) for r in recs)
    fresh, _ = load(tmp_path / "smoke" / "latest.pt")       # loads as a plain network
    assert fresh.state_dict().keys() == CambioNet(fresh.cfg).state_dict().keys()
