"""PPO self-play training with a league of past snapshots.

Loop: workers play ``games_per_iter`` games with the current weights (``rollout.collect``), the
learner takes ``epochs`` passes of decoupled PPO over the decisions, every ``snapshot_every``
iterations the weights join the opponent pool, every ``eval_every`` they are scored against a
field of ``eval_opponent`` (default careful) at every table size. With ``overlap`` the workers
play the next iteration's games while the learner updates (one update of policy lag); the
evaluation runs in the worker pool too, queued behind those games. Metrics go to
``<out>/metrics.jsonl`` (``vs_<opponent>_rel_n2`` ...), checkpoints beside them.
"""

from __future__ import annotations

import json
import random
import time
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from dataclasses import replace
from multiprocessing import get_context

import numpy as np
import torch

from cambio.agents.neural import NeuralAgent
from cambio.agents.specs import make_agent
from cambio.env.encode import S_CLS
from cambio.eval.arena import EvalResult, SizeResult, evaluate
from cambio.eval.samples import sample_game, save_game
from cambio.game import actions as A
from cambio.game import cards, load_rules
from cambio.nn.model import CambioNet, NetConfig, load, load_state, save
from cambio.stamp import stamp
from cambio.train.config import TrainConfig
from cambio.train.curriculum import SizeCurriculum
from cambio.train.league import League
from cambio.train.rollout import _init_worker, collect


def _device(name: str) -> str:
    if name != "auto":
        return name
    if torch.backends.mps.is_available():
        return "mps"
    return "cuda" if torch.cuda.is_available() else "cpu"


def sample_generations(start: int, iterations: int, k: int) -> set[int]:
    """k evenly spaced generations ending at the last: 200 iterations, k=10 -> 20, 40, ... 200."""
    if k <= 0 or iterations <= 0:
        return set()
    step = iterations / min(k, iterations)
    return {start + round(step * (i + 1)) for i in range(min(k, iterations))}


def eval_size(task: dict) -> tuple[SizeResult, float]:
    """One table size of the in-training evaluation, in a worker: the weights against a field
    of ``opponent``, as ``evaluate`` scores it. -> (result, seconds it took)."""
    t0 = time.perf_counter()
    cfg = task["cfg"]
    rules = load_rules(cfg["rules"], **cfg["rules_overrides"])
    net = CambioNet(NetConfig(**cfg["net"]))
    net.load_state_dict(task["weights"])
    net.eval()
    agent = NeuralAgent(net, rules.values, discard_counts=cfg["discard_counts"], seed=task["seed"])
    opp = make_agent(task["opponent"], rules, seed=task["opp_seed"])
    ev = evaluate(agent, opp, rules, sizes=(task["n"],), games_per_size=cfg["eval_games"],
                  memory=cfg["memory"][0], opp_memory=cfg["memory"][0])
    return ev.by_n[task["n"]], time.perf_counter() - t0


def _cpu_state(model) -> dict:
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def _nolap(key: str) -> None:
    pass


def prepare(model, cfg: TrainConfig):
    """The learner as ``cfg`` runs it: its trunk on at most ``trunk_rows`` rows at a time;
    with ``compile``, the trunk compiled in place (the trunk is where the arithmetic is; packing
    makes its length vary, hence ``dynamic``). The weights and the checkpoint keys are
    unchanged."""
    model.trunk_rows = cfg.trunk_rows
    if cfg.compile:
        model.trunk.compile(dynamic=True)
    return model


def autocast(cfg: TrainConfig, device):
    """The update's forward passes and losses in ``cfg.precision`` (torch.autocast: matrix
    products in half precision, reductions and the softmaxes in float32)."""
    if cfg.precision == "fp32":
        return nullcontext()
    dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}[cfg.precision]
    return torch.autocast(torch.device(device).type, dtype=dtype)


def scaler_for(cfg: TrainConfig, device) -> torch.amp.GradScaler:
    """float16 gradients underflow without loss scaling; the scaler is a pass-through
    otherwise. Kept across updates, so its scale settles."""
    return torch.amp.GradScaler(torch.device(device).type, enabled=cfg.precision == "fp16")


def _rows(t: dict, idx, device) -> dict:
    """Rows ``idx`` of every tensor in ``t``, on ``device`` (a no-op copy if already there)."""
    return {k: v[idx].to(device, non_blocking=True) for k, v in t.items()}


def _logp(model, t: dict, idx) -> torch.Tensor:
    logits, _ = model(t["slots"][idx], t["glob"][idx], t["mask"][idx], t["n"][idx])
    return torch.log_softmax(logits, -1).gather(1, t["action"][idx].unsqueeze(1)).squeeze(1)


def belief_loss(pred, t: dict, idx):
    """The belief heads' loss (ROADMAP 3.10): cross-entropy of each card's class at the
    positions whose card the player does not know (known ones are in its input already), with
    the accuracy there, and the squared error of every present seat's total / 10."""
    card_logits, totals = pred
    target = t["cards"][idx]                                         # [B, N] (-1: none)
    unknown = t["slots"][idx][..., S_CLS + cards.N_CLASSES] > 0      # the "unknown" class flag
    sel = (target >= 0) & unknown
    if sel.any():
        lg = card_logits[sel]
        card_loss = torch.nn.functional.cross_entropy(lg, target[sel])
        card_acc = (lg.argmax(-1) == target[sel]).float().mean()
    else:
        card_loss = card_acc = card_logits.sum() * 0
    present = (torch.arange(A.MAX_SEATS, device=totals.device).unsqueeze(0)
               < t["n"][idx].unsqueeze(1))
    total_loss = ((totals - t["totals"][idx] / 10) ** 2)[present].mean()
    return card_loss, card_acc, total_loss


def _belief_counts(t: dict, idx) -> tuple[int, int]:
    """How many terms belief_loss averages over rows ``idx``: (hidden card positions, seats)."""
    unknown = t["slots"][idx][..., S_CLS + cards.N_CLASSES] > 0
    return int(((t["cards"][idx] >= 0) & unknown).sum()), int(t["n"][idx].sum())


def _loss(model, t: dict, idx, cfg: TrainConfig, belief: bool, w=(1.0, 1.0, 1.0)):
    """The PPO loss over rows ``idx`` -> (loss, its parts as tensors). Each part is a mean over
    the rows, or for the belief heads over their hidden cards and seats; ``w`` weights those
    three kinds of mean by this piece's share of the minibatch's terms, so the pieces' losses
    add up to the minibatch's."""
    out = model(t["slots"][idx], t["glob"][idx], t["mask"][idx], t["n"][idx],
                return_belief=belief)
    logits, vlogits = out[0], out[1]
    logp_all = torch.log_softmax(logits, -1)
    logp = logp_all.gather(1, t["action"][idx].unsqueeze(1)).squeeze(1)
    ratio = torch.exp(logp - t["logp"][idx])
    a = t["adv"][idx]
    surr = torch.min(ratio * a, ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * a)
    pi_loss = -(surr * t["w"][idx]).mean() if "w" in t else -surr.mean()
    probs = logp_all.exp()
    entropy = -(probs * logp_all.clamp(min=-30)).sum(-1).mean()
    v_loss = -(t["shares"][idx] * torch.log_softmax(vlogits, -1).clamp(min=-30)).sum(-1).mean()
    loss = w[0] * (pi_loss + cfg.value_coef * v_loss - cfg.entropy * entropy)
    parts = {"pi_loss": (pi_loss, w[0]), "v_loss": (v_loss, w[0]), "entropy": (entropy, w[0]),
             "kl": ((t["logp"][idx] - logp).detach().mean(), w[0]),
             "clipfrac": (((ratio - 1).abs() > cfg.clip).float().mean(), w[0])}
    if belief:
        card_loss, card_acc, total_loss = belief_loss(out[2], t, idx)
        loss = loss + cfg.belief_coef * (w[1] * card_loss + w[2] * total_loss)
        parts.update(card_loss=(card_loss, w[1]), card_acc=(card_acc, w[1]),
                     total_loss=(total_loss, w[2]))
    return loss, parts


def kind_weights(kind: torch.Tensor, cfg: TrainConfig) -> torch.Tensor:
    """Each decision's policy-loss weight by its kind (ROADMAP 3.21b): (the kind's share of the
    batch) ** -kind_weight, normalised to mean 1 over the batch, then capped at
    kind_weight_max."""
    counts = torch.bincount(kind, minlength=int(kind.max()) + 1).float()
    w = (counts[kind] / len(kind)) ** -cfg.kind_weight
    return (w / w.mean()).clamp(max=cfg.kind_weight_max)


def critic_loss(critic, t: dict, idx) -> torch.Tensor:
    """A privileged critic's value loss over rows ``idx``: the cross-entropy of its win shares,
    from the player's inputs and the true cards, against what each seat earned."""
    _, vlogits = critic(t["slots"][idx], t["glob"][idx], t["mask"][idx], t["n"][idx],
                        true_cards=t["cards"][idx])
    return -(t["shares"][idx] * torch.log_softmax(vlogits, -1).clamp(min=-30)).sum(-1).mean()


def ppo_update(model, opt, batch: dict, cfg: TrainConfig, device, lap=_nolap,
               scaler: torch.amp.GradScaler | None = None, critic=None, critic_opt=None) -> dict:
    """Clipped PPO over ``batch``. ``lap(section)`` is called as each section of a minibatch ends
    (``cambio profile`` times them; training passes nothing). ``scaler``: the loss scaler for
    ``cfg.precision`` fp16, kept across updates by training (a fresh one if none). ``critic``
    (with ``critic_opt``): a privileged critic (ROADMAP 3.20), fitted to the same minibatches
    beside the network (``critic_v_loss``); the batch's advantages already come from it.

    With ``cfg.decoupled`` (decoupled PPO, Hilton et al. 2021) the trust region is measured from
    the weights at the start of this update (the proximal policy), not from the weights that
    played the games (the behaviour policy): with overlap those are one update older. The
    advantage is reweighted by pi_prox / pi_behav, truncated at ``cfg.max_is_weight``."""
    belief = getattr(model.cfg, "belief", False) and cfg.belief_coef > 0
    if critic is not None and cfg.precision == "fp16":
        raise ValueError("a privileged critic trains in fp32 or bf16")
    # with micro_batch the batch stays in host memory and each piece goes to the device as it
    # is used: a big batch (3,072 games: ~2.8 GB) does not fit beside the model on MPS
    store = torch.device("cpu") if cfg.micro_batch else device
    t = {k: torch.as_tensor(batch[k]).to(store) for k in
         ("slots", "glob", "mask", "n", "action", "logp", "adv", "shares")
         + (("cards", "totals") if belief or critic is not None else ())}
    adv = t["adv"]
    t["adv"] = (adv - adv.mean()) / (adv.std() + 1e-8)
    if cfg.kind_weight:
        t["w"] = kind_weights(torch.as_tensor(batch["kind"]), cfg).to(store)
    m = len(adv)
    stats = {"pi_loss": 0.0, "v_loss": 0.0, "entropy": 0.0, "kl": 0.0, "clipfrac": 0.0}
    if belief:
        stats.update(card_loss=0.0, card_acc=0.0, total_loss=0.0)
    if critic is not None:
        stats["critic_v_loss"] = 0.0
        critic.train()
    scaler = scaler or scaler_for(cfg, device)
    lap("to device")
    if cfg.decoupled:
        with torch.no_grad(), autocast(cfg, device):
            step = cfg.micro_batch or cfg.minibatch
            prox = torch.cat([_logp(model, _rows(t, slice(i, i + step), device), slice(None))
                              .to(store) for i in range(0, m, step)])
            stats["lag_kl"] = (t["logp"] - prox).mean().item()
            t["adv"] = t["adv"] * torch.exp(prox - t["logp"]).clamp(max=cfg.max_is_weight)
            t["logp"] = prox
        lap("proximal policy")
    steps = 0
    piece = cfg.micro_batch or cfg.minibatch
    model.train()
    for _ in range(cfg.epochs):
        perm = torch.randperm(m, device=store)
        for start in range(0, m, cfg.minibatch):
            idx = perm[start : start + cfg.minibatch]
            opt.zero_grad(set_to_none=True)
            if critic is not None:
                critic_opt.zero_grad(set_to_none=True)
            # one optimizer step over the minibatch, its gradient summed over pieces of at most
            # ``micro_batch`` rows (each piece's means weighted by its share of the terms):
            # the same step in less memory
            pieces = idx.split(piece)
            whole = ((len(idx),) + _belief_counts(t, idx)) if belief else (len(idx), 1, 1)
            for part in pieces:
                if len(pieces) == 1:
                    w = (1.0, 1.0, 1.0)
                else:
                    own = ((len(part),) + _belief_counts(t, part)) if belief else (len(part), 1, 1)
                    w = tuple(o / max(a, 1) for o, a in zip(own, whole, strict=True))
                with autocast(cfg, device):
                    loss, parts = _loss(model, _rows(t, part, device), slice(None), cfg, belief, w)
                lap("forward + loss")
                scaler.scale(loss).backward()
                lap("backward")
                with torch.no_grad():
                    for k, (v, wk) in parts.items():
                        stats[k] += wk * v.item()
                lap("stats (.item)")
                if critic is not None:
                    with autocast(cfg, device):
                        cl = critic_loss(critic, _rows(t, part, device), slice(None))
                    (w[0] * cfg.value_coef * cl).backward()
                    stats["critic_v_loss"] += w[0] * cl.item()
                    lap("critic")
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
            scaler.step(opt)
            scaler.update()
            if critic is not None:
                torch.nn.utils.clip_grad_norm_(critic.parameters(), cfg.max_grad_norm)
                critic_opt.step()
            lap("clip + optimizer step")
            steps += 1
    model.eval()
    if critic is not None:
        critic.eval()
    out = {k: v / max(steps, 1) for k, v in stats.items() if k != "lag_kl"}
    if "lag_kl" in stats:
        out["lag_kl"] = stats["lag_kl"]
    out["minibatches"] = steps
    return out


def train(cfg: TrainConfig, resume: str | None = None, init: str | None = None) -> CambioNet:
    """Train from scratch; from a checkpoint's weights at iteration 0 (``init``: a warm start,
    e.g. a best response that begins as its target); or on from a checkpoint (``resume``)."""
    torch.manual_seed(cfg.seed)
    rng = random.Random(cfg.seed)
    device = torch.device(_device(cfg.device))
    rules = load_rules(cfg.rules, **cfg.rules_overrides)
    out = cfg.out
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(cfg.as_dict(), indent=2, default=str))

    start_iter = 0
    ckpt = {}
    if resume:
        model, ckpt = load(resume)
        start_iter = ckpt.get("iteration", 0)
    elif init:
        model, _ = load(init)
    else:
        model = CambioNet(cfg.net)
    run_stamp = _stamp_run(out, rules, cfg, start_iter, resume, init)
    prepare(model.to(device).eval(), cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr)
    scaler = scaler_for(cfg, device)
    # a privileged critic (ROADMAP 3.20): the baseline, from the true game; kept in the
    # checkpoints so a resume goes on with it, never read in play
    critic = critic_opt = None
    if cfg.critic == "privileged":
        critic = CambioNet(cfg.critic_net())
        if "critic" in ckpt:
            load_state(critic, ckpt["critic"])
        prepare(critic.to(device).eval(), cfg)
        critic_opt = torch.optim.AdamW(critic.parameters(), lr=cfg.lr)
    league = League(cfg.pool_size, cfg.pfsp)
    # the exploiter (ROADMAP 3.3): a second network trained only to beat the learner, from the
    # learner's weights; every exploiter_every iterations it joins the pool and starts again
    exploiter = exploiter_opt = None
    if cfg.exploiter_frac:
        exploiter = CambioNet(NetConfig(**model.config_dict()))
        exploiter.load_state_dict(model.state_dict())
        prepare(exploiter.to(device).eval(), cfg)
        exploiter_opt = torch.optim.AdamW(exploiter.parameters(), lr=cfg.lr)
        exploiter_scaler = scaler_for(cfg, device)
    curriculum = SizeCurriculum(cfg.players, cfg.size_curriculum, cfg.curriculum_ema)
    task_cfg = cfg.as_dict()
    task_cfg["net"] = model.config_dict()
    if critic is not None:
        task_cfg["critic_net"] = critic.config_dict()
    eval_key = "vs_" + cfg.eval_opponent.split(":")[0].replace(".pt", "").replace("/", "_")
    samples_at = sample_generations(start_iter, cfg.iterations, cfg.sample_games)
    sample_rng = random.Random(cfg.seed + 7919)
    same_deal_seed = sample_rng.getrandbits(48)

    pool_ex = ProcessPoolExecutor(
        max_workers=cfg.workers, mp_context=get_context("spawn"), initializer=_init_worker
    )
    log = open(out / "metrics.jsonl", "a")  # noqa: SIM115 (closed in finally, with the pool)
    try:
        def submit(at: int):  # iteration ``at``'s games, with the weights the model has now
            weights = _cpu_state(model)
            shaping = cfg.scheduled((at - start_iter) / max(cfg.iterations - 1, 1))["shaping"]
            run_cfg = {**task_cfg, "shaping": shaping}
            cw = _cpu_state(critic) if critic is not None else None
            picks = [None if cfg.train_vs else league.pick(rng) for _ in range(cfg.workers)]
            main = [pool_ex.submit(collect, {
                "cfg": {**run_cfg, "league_frac": 1.0} if cfg.train_vs else run_cfg,
                "weights": weights, "games": cfg.games_per_iter // cfg.workers,
                "seed": rng.getrandbits(48),
                "opponent": cfg.train_vs or (e.weights if e else None),
                "size_weights": curriculum.weights() if cfg.size_curriculum else None,
                "critic": cw,
            }) for e in picks]
            expl = []
            if exploiter is not None:   # the exploiter takes one seat, the learner the rest
                ew, per = _cpu_state(exploiter), round(cfg.games_per_iter * cfg.exploiter_frac)
                expl = [pool_ex.submit(collect, {
                    "cfg": {**run_cfg, "league_frac": 1.0}, "weights": ew,
                    "games": max(per // cfg.workers, 1), "seed": rng.getrandbits(48),
                    "opponent": weights,
                    "size_weights": curriculum.weights() if cfg.size_curriculum else None,
                }) for _ in range(cfg.workers)]
            return main, [e.id if e else None for e in picks], expl

        def write(rec: dict, evals) -> None:
            if evals is not None:
                ev = EvalResult({r.n: r for r, _ in (f.result() for f in evals)})
                rec.update({f"{eval_key}_{k}": round(v, 3) for k, v in ev.as_dict().items()})
                rec["eval_s"] = round(max(dt for _, dt in (f.result() for f in evals)), 2)
                if cfg.size_curriculum:   # the games submitted from now on sample by the new gaps
                    curriculum.update({n: r.relative for n, r in ev.by_n.items()})
                    weights = zip(curriculum.sizes, curriculum.weights(), strict=True)
                    rec.update({f"size_w_n{n}": round(w, 3) for n, w in weights})
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(_line(rec), flush=True)

        last = start_iter + cfg.iterations - 1
        pending = held = None
        for it in range(start_iter, start_iter + cfg.iterations):
            t0 = time.time()
            if pending is None:
                pending = submit(it)
            main_f, picked, expl_f = pending
            parts = [f.result() for f in main_f]
            batch = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
            for id_, p in zip(picked, parts, strict=True):
                if id_ is not None:
                    league.record(id_, float(p["league_x"][0]), int(p["league_games"][0]))
            eparts = [f.result() for f in expl_f]
            # overlap: the workers play the next batch with these weights while the learner
            # updates them (one update of policy lag; PPO's ratio uses the recorded logp)
            pending = submit(it + 1) if cfg.overlap and it < last else None
            t1 = time.time()
            now = cfg.scheduled((it - start_iter) / max(cfg.iterations - 1, 1))
            for group in opt.param_groups + (critic_opt.param_groups if critic_opt else []):
                group["lr"] = now["lr"]
            stats = ppo_update(model, opt, batch, replace(cfg, entropy=now["entropy"]), device,
                               scaler=scaler, critic=critic, critic_opt=critic_opt)
            if device.type == "mps":   # hand cached blocks back: the next batch is as large
                torch.mps.empty_cache()
            if eparts:
                for group in exploiter_opt.param_groups:
                    group["lr"] = now["lr"]
                ebatch = {k: np.concatenate([p[k] for p in eparts]) for k in eparts[0]}
                estats = ppo_update(exploiter, exploiter_opt, ebatch,
                                    replace(cfg, entropy=now["entropy"]), device,
                                    scaler=exploiter_scaler)
                g = ebatch["league_games"]
                x = float((ebatch["league_x"] * g).sum() / max(g.sum(), 1))
                stats["exploiter_x"] = round(x, 3)   # its head-to-head chance against the learner
                stats["exploiter_v_loss"] = estats["v_loss"]
            t2 = time.time()
            n_dec = len(batch["action"])
            play_s = float(batch["play_s"].max())  # the slowest worker's own time
            rec = {
                "iter": it + 1, "decisions": n_dec, "games": int(batch["n_games"].sum()),
                "decisions_per_game": float(batch["mean_len"].mean()),
                "rollout_s": round(play_s, 2), "wait_s": round(t1 - t0, 2),
                "update_s": round(t2 - t1, 2),
                "decisions_per_s": round(n_dec / max(play_s, 1e-9)), **stats,
                **({"lr": now["lr"]} if cfg.lr_final is not None else {}),
                **({"entropy_coef": now["entropy"]} if cfg.entropy_final is not None else {}),
                **({"shaping": now["shaping"]} if cfg.shaping else {}),
            }
            rec.update(league.summary())
            keep = {"critic": _cpu_state(critic)} if critic is not None else {}
            if cfg.train_vs:   # the opponent's results: how far this run has got against it
                g = batch["league_games"]
                rec["train_vs_x"] = round(float((batch["league_x"] * g).sum() / max(g.sum(), 1)), 3)
            elif (it + 1) % cfg.snapshot_every == 0:
                league.add(f"main@{it + 1}", _cpu_state(model))
            if exploiter is not None and (it + 1) % cfg.exploiter_every == 0:
                league.add(f"exploiter@{it + 1}", _cpu_state(exploiter))
                exploiter.load_state_dict(model.state_dict())
                exploiter_opt = torch.optim.AdamW(exploiter.parameters(), lr=cfg.lr)
            if (it + 1) % cfg.eval_every == 0:
                # scored in the worker pool, one table size per task, queued behind the next
                # rollouts: it plays while the learner updates. The record waits for it.
                weights = _cpu_state(model)
                evals = [pool_ex.submit(eval_size, {
                    "cfg": task_cfg, "weights": weights, "n": n, "seed": it,
                    "opponent": cfg.eval_opponent, "opp_seed": cfg.seed + 1,
                }) for n in sorted(set(cfg.players))]   # the sizes it trains at
                save(model, out / f"ckpt_{it + 1:05d}.pt", iteration=it + 1, stamp=run_stamp,
                     **keep)
            else:
                evals = None
            if it + 1 in samples_at:
                seed = same_deal_seed if cfg.sample_same_deal else sample_rng.getrandbits(48)
                rec_game = sample_game(model.cpu(), rules, cfg.players, cfg.memory, seed,
                                       generation=it + 1, discard_counts=cfg.discard_counts)
                model.to(device)
                save_game(rec_game, out / "games" / f"gen_{it + 1:05d}.json")
            save(model, out / "latest.pt", iteration=it + 1, stamp=run_stamp, **keep)
            rec["iter_s"] = round(time.time() - t0, 2)
            if held is not None:
                write(*held)
            held = (rec, evals)
        if held is not None:
            write(*held)
    finally:
        log.close()
        pool_ex.shutdown(cancel_futures=True)
    return model


def _stamp_run(out, rules, cfg: TrainConfig, start_iter: int, resume: str | None,
               init: str | None = None) -> dict:
    """Append this start's stamp to ``run.json`` (a resumed run gets one per start, since the
    code may have changed in between) and return it, for the checkpoints."""
    s = stamp(rules, json.loads(json.dumps(cfg.as_dict(), default=str)),
              start_iteration=start_iter, resumed_from=str(resume) if resume else None,
              initialized_from=str(init) if init else None)
    path = out / "run.json"
    runs = json.loads(path.read_text())["stamps"] if path.exists() else []
    path.write_text(json.dumps({"stamps": [*runs, s]}, indent=2))
    return s


def _line(rec: dict) -> str:
    s = (f"it {rec['iter']:4d}  dec {rec['decisions']:6d}  {rec['decisions_per_s']:6d}/s  "
         f"len {rec['decisions_per_game']:5.1f}  pi {rec['pi_loss']:+.3f}  v {rec['v_loss']:.3f}  "
         f"ent {rec['entropy']:.3f}  kl {rec['kl']:+.4f}")
    if "critic_v_loss" in rec:
        s += f" (critic {rec['critic_v_loss']:.3f})"
    if "card_acc" in rec:
        s += f"  belief acc {rec['card_acc']:.3f} tot {rec['total_loss']:.4f}"
    for k, v in rec.items():
        if k.startswith("vs_") and k.endswith("_rel_mean"):
            s += f"  | {k[3:-9]} rel {v:.3f}"
            worst = rec.get(k[:-4] + "worst")
            if worst is not None:
                s += f" (worst {worst:.3f})"
    return s
