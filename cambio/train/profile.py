"""Where a training iteration's time goes (ROADMAP 2.1): ``cambio profile``.

Times the three parts of an iteration as ``train`` runs them, and splits each:

- **rollouts**: the whole worker pool, as training calls it (wall time and decisions/s), and one
  worker's share replayed in this process on one thread (as a worker runs), split into engine
  steps, ``view`` (including legal actions), encoding, the network's forward pass, the rest of
  the agent's batch (sampling, recording) and the runner's own loop, plus GAE.
- **the PPO update**: on each device asked for, per minibatch: moving the batch to the device,
  forward, backward, the optimizer step, and the ``.item()`` reads of the statistics, each
  section synchronized so its time is its own; and the unsynchronized update as training runs it.
- **where the update's arithmetic goes**: the share of the trunk's tokens that are padding
  (``padding``), and one encoder layer timed in parts, attention against feed-forward
  (``profile_layer``).
- **the in-training evaluation**: ``evaluate`` against ``eval_opponent``, split into the
  opponent's decisions, the network's, the engine's and the rest.

Each section is timed by wrapping the real function for the duration of the profile (``_timed``),
so the profile runs the code training runs, not a copy of it.
"""

from __future__ import annotations

import copy
import random
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack, contextmanager
from dataclasses import replace
from multiprocessing import get_context

import numpy as np
import torch

import cambio.agents.neural as neural_mod
import cambio.eval.arena as arena_mod
import cambio.train.rollout as rollout_mod
from cambio.agents.neural import NeuralAgent
from cambio.agents.specs import make_agent
from cambio.game import Game, load_rules
from cambio.nn.model import CambioNet, load
from cambio.train.config import PRECISIONS, TrainConfig
from cambio.train.ppo import _cpu_state, _device, ppo_update, prepare, scaler_for
from cambio.train.rollout import _init_worker, collect


@contextmanager
def _timed(clock: dict, owner, attr: str, key: str):
    """Add the time spent in ``owner.attr`` to ``clock[key]`` while the block runs."""
    orig = getattr(owner, attr)
    own = attr in vars(owner)  # else inherited: delete the wrapper after, don't pin the parent's

    def wrapper(*args, **kwargs):
        t = time.perf_counter()
        try:
            return orig(*args, **kwargs)
        finally:
            clock[key] += time.perf_counter() - t

    setattr(owner, attr, wrapper)
    try:
        yield
    finally:
        if own:
            setattr(owner, attr, orig)
        else:
            delattr(owner, attr)


def _sync(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def _model(cfg: TrainConfig, checkpoint: str | None) -> CambioNet:
    if checkpoint:
        return load(checkpoint)[0]
    torch.manual_seed(cfg.seed)
    return CambioNet(cfg.net).eval()


def _tasks(cfg: TrainConfig, model: CambioNet, rng: random.Random) -> list[dict]:
    task_cfg = cfg.as_dict()
    task_cfg["net"] = model.config_dict()
    weights = _cpu_state(model)
    return [{"cfg": task_cfg, "weights": weights, "games": cfg.games_per_iter // cfg.workers,
             "seed": rng.getrandbits(48), "opponent": None} for _ in range(cfg.workers)]


def profile_pool(cfg: TrainConfig, model: CambioNet, iterations: int, seed: int = 0):
    """The worker pool as ``train`` runs it, after one warm-up iteration (process spawn and
    imports): -> (per-iteration rows, the last iteration's batch, for the update)."""
    rng = random.Random(seed)
    ex = ProcessPoolExecutor(max_workers=cfg.workers, mp_context=get_context("spawn"),
                             initializer=_init_worker)
    rows, batch = [], None
    try:
        t = time.perf_counter()
        list(ex.map(collect, _tasks(cfg, model, rng)))
        warmup = time.perf_counter() - t
        for _ in range(iterations):
            t = time.perf_counter()
            parts = list(ex.map(collect, _tasks(cfg, model, rng)))
            dt = time.perf_counter() - t
            batch = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
            rows.append({"wall_s": dt, "decisions": len(batch["action"])})
    finally:
        ex.shutdown()
    return {"warmup_s": warmup, "iterations": rows}, batch


def profile_worker(cfg: TrainConfig, model: CambioNet, seed: int = 0) -> dict:
    """One worker's share of an iteration, in this process on one thread, split by section."""
    task = _tasks(cfg, model, random.Random(seed))[0]
    clock: dict[str, float] = defaultdict(float)
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with ExitStack() as stack:
            for owner, attr, key in [
                (Game, "step", "engine step"),
                (Game, "view", "view + legal actions"),
                (neural_mod, "encode_batch", "encode"),
                (CambioNet, "forward", "forward"),
                (NeuralAgent, "act_batch", "_act_batch"),
                (rollout_mod, "play", "_play"),
                (rollout_mod, "_to_batch", "GAE + batch"),
            ]:
                stack.enter_context(_timed(clock, owner, attr, key))
            t = time.perf_counter()
            out = collect(task)
            total = time.perf_counter() - t
    finally:
        torch.set_num_threads(threads)
    act, play = clock.pop("_act_batch"), clock.pop("_play")
    clock["sample + record"] = act - clock["encode"] - clock["forward"]
    clock["runner loop"] = play - act - clock["engine step"] - clock["view + legal actions"]
    clock["setup (weights, games)"] = total - play - clock["GAE + batch"]
    return {"total_s": total, "decisions": len(out["action"]), "games": task["games"],
            "sections": dict(clock)}


def variant(spec: str) -> dict:
    """``"precision=fp16,compile=true,buckets=4"`` -> the learner options it sets ("" sets
    none)."""
    out: dict = {}
    for part in filter(None, (p.strip() for p in spec.split(","))):
        key, _, value = part.partition("=")
        if key == "precision" and value in PRECISIONS:
            out[key] = value
        elif key == "compile" and value in ("true", "false"):
            out[key] = value == "true"
        elif key == "buckets" and value.isdigit() and int(value) >= 1:
            out[key] = int(value)
        else:
            raise ValueError(f"bad variant {part!r}: precision={'|'.join(PRECISIONS)}, "
                             "compile=true|false, buckets=N")
    return out


def profile_update(cfg: TrainConfig, model: CambioNet, batch: dict, devices: list[str],
                   minibatches: list[int], repeats: int = 2,
                   variants: list[str] | None = None) -> list[dict]:
    """The PPO update on each device, minibatch size and variant of the learner's options
    (``variant``; "" is the config as it is): the update as training runs it (unsynchronized
    wall time, best of ``repeats``, after a warm-up that also compiles), then one synchronized
    pass split by section. Each run starts from the same weights; nothing here changes
    ``model``."""
    rows = []
    state = _cpu_state(model)
    combos = [(d, mb, v) for d in dict.fromkeys(_device(d) for d in devices)
              for mb in minibatches for v in (variants or [""])]
    for dev_name, mb, spec in combos:
        device = torch.device(dev_name)
        run_cfg = replace(cfg, minibatch=mb, **variant(spec))
        m = CambioNet(model.cfg)
        m.load_state_dict(state)
        opt = torch.optim.AdamW(m.parameters(), lr=run_cfg.lr)
        scaler = scaler_for(run_cfg, device)  # one across the runs, as training keeps it
        row = {"device": device.type, "minibatch": mb, "variant": spec}
        try:
            prepare(m.to(device).eval(), run_cfg)
            ppo_update(m, opt, batch, run_cfg, device, scaler=scaler)  # warm-up (and compile)
            _sync(device)
            walls = []
            for _ in range(repeats):
                t = time.perf_counter()
                ppo_update(m, opt, batch, run_cfg, device, scaler=scaler)
                _sync(device)
                walls.append(time.perf_counter() - t)
            sections, steps = _update_sections(m, opt, batch, run_cfg, device, scaler)
        except Exception as e:  # noqa: BLE001 (a variant this device cannot run: say so, go on)
            rows.append({**row, "error": f"{type(e).__name__}: {str(e).splitlines()[0][:200]}"})
            continue
        rows.append({**row, "wall_s": min(walls), "minibatches": steps, "sections": sections})
    return rows


def _update_sections(model, opt, batch: dict, cfg: TrainConfig, device,
                     scaler=None) -> tuple[dict, int]:
    """One ``ppo_update`` with a synchronize at the end of each section, timed."""
    clock: dict[str, float] = defaultdict(float)
    last = [time.perf_counter()]

    def lap(key: str) -> None:
        _sync(device)
        now = time.perf_counter()
        clock[key] += now - last[0]
        last[0] = now

    out = ppo_update(model, opt, batch, cfg, device, lap=lap, scaler=scaler)
    return dict(clock), out["minibatches"]


def padding(model: CambioNet, batch: dict, minibatch: int, seed: int = 0) -> dict:
    """How much of the trunk's work is padding: each minibatch is packed to its longest row
    (``skip_empty``), so a row shorter than that carries empty tokens. Minibatches drawn as
    the update draws them (a random permutation); lengths count the global token."""
    with torch.no_grad():
        kept = (~model.skipped(torch.as_tensor(batch["slots"]), torch.as_tensor(batch["n"])))
        lengths = kept.sum(1).numpy() + 1
    perm = np.random.default_rng(seed).permutation(len(lengths))
    used = padded = 0
    longest = []
    for i in range(0, len(perm), minibatch):
        rows = lengths[perm[i: i + minibatch]]
        used += int(rows.sum())
        padded += int(rows.max()) * len(rows)
        longest.append(int(rows.max()))
    return {"mean_length": float(lengths.mean()), "max_length": int(lengths.max()),
            "mean_longest": float(np.mean(longest)), "padding_share": 1 - used / padded}


def attention_block(layer, x, pad):
    """A ``norm_first`` encoder layer's first half: x + attention(norm1(x))."""
    y = layer.norm1(x)
    return x + layer.dropout1(layer.self_attn(y, y, y, key_padding_mask=pad,
                                              need_weights=False)[0])


def feed_forward_block(layer, x):
    """Its second half: x + feed-forward(norm2(x))."""
    y = layer.linear2(layer.dropout(layer.activation(layer.linear1(layer.norm2(x)))))
    return x + layer.dropout2(y)


def profile_layer(model: CambioNet, batch: dict, device_name: str, minibatch: int,
                  repeats: int = 5, seed: int = 0) -> dict:
    """One encoder layer's forward + backward at the update's shapes, split into its attention
    block (pre-norm, projections, attention, residual), the attention core alone
    (``scaled_dot_product_attention`` on the heads) and its feed-forward block. Runs the
    model's own first layer, its parts called as ``norm_first`` layers call them; the input is
    random, with the padding of a real minibatch (its rows' lengths, packed to the longest)."""
    device = torch.device(_device(device_name))
    layer = copy.deepcopy(model.trunk.layers[0]).to(device).train()
    d, heads = layer.self_attn.embed_dim, layer.self_attn.num_heads
    with torch.no_grad():
        kept = (~model.skipped(torch.as_tensor(batch["slots"]), torch.as_tensor(batch["n"])))
        lengths = kept.sum(1) + 1
    g = torch.Generator().manual_seed(seed)
    rows = lengths[torch.randperm(len(lengths), generator=g)[:minibatch]]
    b, length = len(rows), int(rows.max())
    pad = (torch.arange(length).unsqueeze(0) >= rows.unsqueeze(1)).to(device)
    x = torch.randn(b, length, d, generator=g).to(device).requires_grad_()
    q = torch.randn(b, heads, length, d // heads, generator=g).to(device).requires_grad_()
    k, v = (t.detach().clone().requires_grad_() for t in (q, q))
    keep = (~pad)[:, None, None, :]           # sdpa's boolean mask: True attends

    def core():
        return torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=keep)

    out = {}
    for name, fn in [("attention block", lambda: attention_block(layer, x, pad)),
                     ("attention core", core),
                     ("feed-forward block", lambda: feed_forward_block(layer, x))]:
        fn().sum().backward()                 # warm-up
        _sync(device)
        walls = []
        for _ in range(repeats):
            t = time.perf_counter()
            fn().sum().backward()
            _sync(device)
            walls.append(time.perf_counter() - t)
        out[name] = min(walls)
    return {"device": device.type, "minibatch": b, "length": length, "d_model": d,
            "heads": heads, "sections": out}


def profile_eval(cfg: TrainConfig, model: CambioNet) -> dict:
    """The in-training evaluation, as ``train`` calls it, split by section."""
    rules = load_rules(cfg.rules, **cfg.rules_overrides)
    opp = make_agent(cfg.eval_opponent, rules, seed=cfg.seed + 1)
    agent = NeuralAgent(model.cpu(), rules.values, discard_counts=cfg.discard_counts, seed=0)
    clock: dict[str, float] = defaultdict(float)
    decisions = [0]
    step = Game.step

    with ExitStack() as stack:
        stack.enter_context(_timed(clock, type(opp), "act_batch", f"{cfg.eval_opponent} decides"))
        stack.enter_context(_timed(clock, NeuralAgent, "act_batch", "network decides"))
        stack.enter_context(_timed(clock, Game, "view", "view + legal actions"))
        stack.enter_context(_timed(clock, arena_mod, "play", "_play"))

        def counted(self, a):
            decisions[0] += 1
            return step(self, a)

        Game.step = counted
        stack.callback(setattr, Game, "step", step)
        stack.enter_context(_timed(clock, Game, "step", "engine step"))
        t = time.perf_counter()
        arena_mod.evaluate(agent, opp, rules, games_per_size=cfg.eval_games, memory=cfg.memory[0],
                 opp_memory=cfg.memory[0])
        total = time.perf_counter() - t
    play = clock.pop("_play")
    clock["runner loop"] = play - sum(clock.values())
    clock["setup + scoring"] = total - play
    return {"total_s": total, "decisions": decisions[0], "games": cfg.eval_games * len(
        cfg.players), "sections": dict(clock)}


def profile(cfg: TrainConfig, checkpoint: str | None = None, iterations: int = 3,
            devices: list[str] | None = None, minibatches: list[int] | None = None,
            skip_eval: bool = False, variants: list[str] | None = None) -> dict:
    model = _model(cfg, checkpoint)
    pool, batch = profile_pool(cfg, model, iterations, seed=cfg.seed)
    worker = profile_worker(cfg, model, seed=cfg.seed)
    devices = devices or ["cpu", "auto"]
    update = profile_update(cfg, model, batch, devices, minibatches or [cfg.minibatch],
                            variants=variants)
    pads = padding(model, batch, cfg.minibatch, seed=cfg.seed)
    layer = profile_layer(model, batch, devices[-1], cfg.minibatch, seed=cfg.seed)
    ev = None if skip_eval else profile_eval(cfg, model)
    return {"checkpoint": checkpoint, "pool": pool, "worker": worker, "update": update,
            "padding": pads, "layer": layer, "layers": model.cfg.layers,
            "eval": ev, "eval_every": cfg.eval_every, "workers": cfg.workers}


def report(p: dict) -> str:
    def pct(rows: dict, total: float) -> list[str]:
        out = []
        for k, v in sorted(rows.items(), key=lambda kv: -kv[1]):
            out.append(f"    {k:26s} {v:8.3f} s  {100 * v / total:5.1f}%")
        return out

    lines = [f"profile of one training iteration ({p['checkpoint'] or 'fresh weights'})", ""]
    its = p["pool"]["iterations"]
    roll = sum(r["wall_s"] for r in its) / len(its)
    dec = sum(r["decisions"] for r in its) / len(its)
    lines.append(f"rollouts, {p['workers']} worker processes: {roll:.2f} s per iteration, "
                 f"{dec:,.0f} decisions, {dec / roll:,.0f}/s "
                 f"(first iteration with process spawn: {p['pool']['warmup_s']:.1f} s)")
    w = p["worker"]
    lines.append(f"  one worker's share on one thread: {w['total_s']:.2f} s, "
                 f"{w['decisions']:,} decisions ({w['decisions'] / w['total_s']:,.0f}/s), "
                 f"{w['games']} games")
    lines += pct(w["sections"], w["total_s"])
    lines.append("")
    lines.append("PPO update (the whole update as training runs it; then one synchronized pass "
                 "by section):")
    for r in p["update"]:
        label = f" [{r['variant']}]" if r.get("variant") else ""
        if "error" in r:
            lines.append(f"  {r['device']:4s} minibatch {r['minibatch']:6d}{label}: failed "
                         f"({r['error']})")
            continue
        lines.append(f"  {r['device']:4s} minibatch {r['minibatch']:6d}{label}: "
                     f"{r['wall_s']:.2f} s "
                     f"({r['minibatches']} minibatches, "
                     f"{1000 * r['wall_s'] / max(r['minibatches'], 1):.0f} ms each)")
        total = sum(r["sections"].values())
        lines += pct(r["sections"], total)
    if p.get("padding"):
        pd = p["padding"]
        lines.append(f"  tokens per row (with the global token): mean {pd['mean_length']:.1f}, "
                     f"longest {pd['max_length']}; packed to a minibatch's longest, on average "
                     f"{pd['mean_longest']:.1f}: {100 * pd['padding_share']:.0f}% of the "
                     f"trunk's tokens are padding")
    if p.get("layer"):
        ly = p["layer"]
        lines.append(f"  one encoder layer, forward + backward ({ly['device']}, "
                     f"{ly['minibatch']} rows x {ly['length']} tokens, d_model {ly['d_model']}, "
                     f"{ly['heads']} heads; x {p['layers']} layers in the trunk):")
        sec = ly["sections"]
        whole = sec["attention block"] + sec["feed-forward block"]
        for k in ("attention block", "attention core", "feed-forward block"):
            note = "  (part of the attention block)" if k == "attention core" else ""
            lines.append(f"    {k:26s} {1000 * sec[k]:8.1f} ms  {100 * sec[k] / whole:5.1f}%{note}")
    if p["eval"]:
        e = p["eval"]
        lines.append("")
        lines.append(f"in-training evaluation: {e['total_s']:.2f} s, {e['games']} games, "
                     f"{e['decisions']:,} decisions; every {p['eval_every']} iterations = "
                     f"{e['total_s'] / p['eval_every']:.2f} s per iteration")
        lines += pct(e["sections"], e["total_s"])
    lines.append("")
    ran = [r for r in p["update"] if "error" not in r]
    upd = min((r for r in ran if r["minibatch"] == ran[0]["minibatch"]), key=lambda r: r["wall_s"])
    ev = p["eval"]["total_s"] / p["eval_every"] if p["eval"] else 0.0
    full = roll + upd["wall_s"] + ev
    lines.append(f"per iteration (best update device, {upd['device']}): rollouts {roll:.2f} s "
                 f"({100 * roll / full:.0f}%), update {upd['wall_s']:.2f} s "
                 f"({100 * upd['wall_s'] / full:.0f}%), evaluation {ev:.2f} s "
                 f"({100 * ev / full:.0f}%)")
    return "\n".join(lines)
