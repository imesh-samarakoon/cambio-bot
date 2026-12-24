"""Where a training iteration's time goes (ROADMAP 2.1): ``cambio profile``.

Times the three parts of an iteration as ``train`` runs them, and splits each:

- **rollouts**: the whole worker pool, as training calls it (wall time and decisions/s), and one
  worker's share replayed in this process on one thread (as a worker runs), split into engine
  steps, ``view`` (including legal actions), encoding, the network's forward pass, the rest of
  the agent's batch (sampling, recording) and the runner's own loop, plus GAE.
- **the PPO update**: on each device asked for, per minibatch: moving the batch to the device,
  forward, backward, the optimizer step, and the ``.item()`` reads of the statistics, each
  section synchronized so its time is its own; and the unsynchronized update as training runs it.
- **the in-training evaluation**: ``evaluate`` against ``eval_opponent``, split into the
  opponent's decisions, the network's, the engine's and the rest.

Each section is timed by wrapping the real function for the duration of the profile (``_timed``),
so the profile runs the code training runs, not a copy of it.
"""

from __future__ import annotations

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
from cambio.train.config import TrainConfig
from cambio.train.ppo import _cpu_state, _device, ppo_update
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


def profile_update(cfg: TrainConfig, model: CambioNet, batch: dict, devices: list[str],
                   minibatches: list[int], repeats: int = 2) -> list[dict]:
    """The PPO update on each device and minibatch size: the update as training runs it
    (unsynchronized wall time, best of ``repeats``), then one synchronized pass split by
    section. Each run starts from the same weights; nothing here changes ``model``."""
    rows = []
    state = _cpu_state(model)
    for dev_name in dict.fromkeys(_device(d) for d in devices):
        device = torch.device(dev_name)
        for mb in minibatches:
            run_cfg = replace(cfg, minibatch=mb)
            m = CambioNet(model.cfg)
            m.load_state_dict(state)
            m.to(device).eval()
            opt = torch.optim.AdamW(m.parameters(), lr=run_cfg.lr)
            ppo_update(m, opt, batch, run_cfg, device)  # warm-up: kernels, allocator
            _sync(device)
            walls = []
            for _ in range(repeats):
                t = time.perf_counter()
                ppo_update(m, opt, batch, run_cfg, device)
                _sync(device)
                walls.append(time.perf_counter() - t)
            sections, steps = _update_sections(m, opt, batch, run_cfg, device)
            rows.append({"device": device.type, "minibatch": mb, "wall_s": min(walls),
                         "minibatches": steps, "sections": sections})
    return rows


def _update_sections(model, opt, batch: dict, cfg: TrainConfig, device) -> tuple[dict, int]:
    """One pass of ``ppo_update``'s arithmetic with a synchronize after each section. Mirrors
    ppo_update line for line; ``test_profile`` checks it reaches the same loss."""
    clock: dict[str, float] = defaultdict(float)

    def lap(key: str, t: float) -> float:
        _sync(device)
        now = time.perf_counter()
        clock[key] += now - t
        return now

    t = time.perf_counter()
    tb = {k: torch.as_tensor(batch[k]).to(device) for k in
          ("slots", "glob", "mask", "n", "action", "logp", "adv", "shares")}
    adv = tb["adv"]
    tb["adv"] = (adv - adv.mean()) / (adv.std() + 1e-8)
    t = lap("to device", t)
    m, steps = len(adv), 0
    model.train()
    for _ in range(cfg.epochs):
        perm = torch.randperm(m, device=device)
        for start in range(0, m, cfg.minibatch):
            idx = perm[start : start + cfg.minibatch]
            logits, vlogits = model(tb["slots"][idx], tb["glob"][idx], tb["mask"][idx],
                                    tb["n"][idx])
            logp_all = torch.log_softmax(logits, -1)
            logp = logp_all.gather(1, tb["action"][idx].unsqueeze(1)).squeeze(1)
            ratio = torch.exp(logp - tb["logp"][idx])
            a = tb["adv"][idx]
            pi_loss = -torch.min(ratio * a, ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * a).mean()
            probs = logp_all.exp()
            entropy = -(probs * logp_all.clamp(min=-30)).sum(-1).mean()
            v_loss = -(tb["shares"][idx] * torch.log_softmax(vlogits, -1).clamp(min=-30)).sum(
                -1
            ).mean()
            loss = pi_loss + cfg.value_coef * v_loss - cfg.entropy * entropy
            t = lap("forward + loss", t)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            t = lap("backward", t)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
            opt.step()
            t = lap("clip + optimizer step", t)
            with torch.no_grad():
                for x in (pi_loss, v_loss, entropy, (tb["logp"][idx] - logp).mean(),
                          ((ratio - 1).abs() > cfg.clip).float().mean()):
                    x.item()
            t = lap("stats (.item)", t)
            steps += 1
    model.eval()
    clock["last loss"] = float(loss.item())
    return dict(clock), steps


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
            skip_eval: bool = False) -> dict:
    model = _model(cfg, checkpoint)
    pool, batch = profile_pool(cfg, model, iterations, seed=cfg.seed)
    worker = profile_worker(cfg, model, seed=cfg.seed)
    update = profile_update(cfg, model, batch, devices or ["cpu", "auto"],
                            minibatches or [cfg.minibatch])
    ev = None if skip_eval else profile_eval(cfg, model)
    return {"checkpoint": checkpoint, "pool": pool, "worker": worker, "update": update,
            "eval": ev, "eval_every": cfg.eval_every, "workers": cfg.workers}


def report(p: dict) -> str:
    def pct(rows: dict, total: float) -> list[str]:
        out = []
        for k, v in sorted(rows.items(), key=lambda kv: -kv[1]):
            if k == "last loss":
                continue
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
        lines.append(f"  {r['device']:4s} minibatch {r['minibatch']:6d}: {r['wall_s']:.2f} s "
                     f"({r['minibatches']} minibatches, "
                     f"{1000 * r['wall_s'] / max(r['minibatches'], 1):.0f} ms each)")
        total = sum(v for k, v in r["sections"].items() if k != "last loss")
        lines += pct(r["sections"], total)
    if p["eval"]:
        e = p["eval"]
        lines.append("")
        lines.append(f"in-training evaluation: {e['total_s']:.2f} s, {e['games']} games, "
                     f"{e['decisions']:,} decisions; every {p['eval_every']} iterations = "
                     f"{e['total_s'] / p['eval_every']:.2f} s per iteration")
        lines += pct(e["sections"], e["total_s"])
    lines.append("")
    upd = min((r for r in p["update"] if r["minibatch"] == p["update"][0]["minibatch"]),
              key=lambda r: r["wall_s"])
    ev = p["eval"]["total_s"] / p["eval_every"] if p["eval"] else 0.0
    full = roll + upd["wall_s"] + ev
    lines.append(f"per iteration (best update device, {upd['device']}): rollouts {roll:.2f} s "
                 f"({100 * roll / full:.0f}%), update {upd['wall_s']:.2f} s "
                 f"({100 * upd['wall_s'] / full:.0f}%), evaluation {ev:.2f} s "
                 f"({100 * ev / full:.0f}%)")
    return "\n".join(lines)
