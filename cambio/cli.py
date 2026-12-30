"""Command line: ``cambio bench | play | eval | ladder | train | predict | winprob | exploit |
sample | review | plot | info``."""

from __future__ import annotations

import argparse
import contextlib
import random
import time

from cambio.agents.base import RandomAgent
from cambio.agents.specs import make_agent
from cambio.game import Game, Rules, cards, load_rules
from cambio.game import actions as A

SIZES = ",".join(map(str, A.TABLE_SIZES))  # default --sizes


def _rules(args) -> Rules:
    overrides = {}
    for kv in args.rule or []:
        k, v = kv.split("=", 1)
        parsed = int(v) if v.lstrip("-").isdigit() else v
        overrides[k] = {"true": True, "false": False}.get(v.lower(), parsed)
    return load_rules(args.rules, **overrides)


def _mem(s: str | None):
    return None if s in (None, "none", "inf") else int(s)


def cmd_bench(args):
    rules = _rules(args)
    agent = RandomAgent(0)
    t, steps, games = time.time(), 0, 0
    while time.time() - t < args.seconds:
        g = Game(rules, 2 + games % 5, seed=games)
        while not g.over:
            g.step(agent.act(g.view(g.actor)))
            steps += 1
        games += 1
    dt = time.time() - t
    print(f"{games / dt:,.0f} games/s, {steps / dt:,.0f} decisions/s (one core, random agent)")


def _hand(g: Game, p: int) -> str:
    shown = g.hands[p][: g.rules.hand_size] + [c for c in g.hands[p][g.rules.hand_size:] if c >= 0]
    return " ".join(cards.name(c) if c >= 0 else "--" for c in shown)


def cmd_play(args):
    rules = _rules(args)
    agents = [make_agent(s, rules, i) for i, s in enumerate(args.agents)]
    n = len(agents)
    g = Game(rules, n, seed=args.seed, memory=_mem(args.memory))
    last_turn = -1
    while not g.over:
        if g.turns != last_turn and g.phase.name == "TURN_START":
            last_turn = g.turns
            print(f"\n-- turn {g.turns}  player {g.current}  discard "
                  f"{cards.name(g.discard[-1]) if g.discard else '--'}")
            for p in range(n):
                print(f"   p{p} [{agents[p].name:9s}] {_hand(g, p)}  = {g.hand_value(p)}")
        actor, phase = g.actor, g.phase.name
        a = agents[actor].act(g.view(actor, getattr(agents[actor], "history", False)))
        held = f" (holding {cards.name(g.held)})" if g.held >= 0 else ""
        print(f"   p{actor} {phase.lower():11s} {A.name(a)}{held}")
        g.step(a)
    caller = f"  caller p{g.caller}" if g.caller >= 0 else ""
    print(f"\nfinal scores {g.scores}  win shares {g.shares}{caller}")


def cmd_eval(args):
    from cambio.eval.arena import evaluate

    rules = _rules(args)
    cand = make_agent(args.candidate, rules, 1)
    opp = make_agent(args.opponent, rules, 2)
    sizes = [int(x) for x in args.sizes.split(",")]
    res = evaluate(cand, opp, rules, sizes=sizes, games_per_size=args.games,
                   memory=_mem(args.memory), opp_memory=_mem(args.opp_memory))
    print(f"{args.candidate} vs {args.opponent}")
    print(res.table())


def cmd_duplicate(args):
    from cambio.eval.duplicate import duplicate

    rules = _rules(args)
    cand = make_agent(args.candidate, rules, 1)
    opp = make_agent(args.opponent, rules, 2)
    sizes = [int(x) for x in args.sizes.split(",")]
    res = duplicate(cand, opp, rules, sizes=sizes, deals=args.deals,
                    memory=_mem(args.memory), opp_memory=_mem(args.opp_memory))
    print(f"{args.candidate} vs {args.opponent}, every deal with the candidate in every seat")
    print(res.table())


def cmd_keep(args):
    from cambio.eval.behaviour import format_keep, keep_check

    rules = _rules(args)
    opp = make_agent(args.opponent, rules, 2)
    sizes = [int(x) for x in args.sizes.split(",")]
    for spec in args.agents:
        rec = keep_check(make_agent(spec, rules, 1), opp, rules, sizes=sizes,
                         games_per_size=args.games)
        print(format_keep(spec, rec))
        print()


def cmd_slams(args):
    from cambio.eval.behaviour import format_slams, slam_check

    rules = _rules(args)
    opp = make_agent(args.opponent, rules, 2)
    sizes = [int(x) for x in args.sizes.split(",")]
    for spec in args.agents:
        rec = slam_check(make_agent(spec, rules, 1), opp, rules, sizes=sizes,
                         games_per_size=args.games)
        print(format_slams(spec, rec))
        print()


def cmd_human(args):
    from cambio.human import session

    session(_rules(args), args.opponent, games=args.games, seed=args.seed,
            rated=not args.no_elo, probs=args.probs)


def cmd_table(args):
    from cambio.table import Session, serve

    session = Session(_rules(args), args.opponent, args.players, args.probs,
                      predictor=args.predictor, winprob=args.winprob, seed=args.seed)
    serve(session, args.port, open_browser=not args.no_browser)


def cmd_kings(args):
    import json

    from cambio.eval.kings import collect, format_report, report

    rules = _rules(args)
    net = make_agent(args.checkpoint, rules, 1)
    opp = make_agent(args.opponent, rules, 2)
    sizes = [int(x) for x in args.sizes.split(",")]
    rec, rel = collect(net, opp, rules, sizes=sizes, games_per_size=args.games,
                       policy=args.policy)
    r = report(rec)
    r["rel"] = rel
    print(f"{args.checkpoint} vs {args.opponent}"
          + (f", king decisions by {args.policy}" if args.policy else ""))
    print("  relative win rate: " + ", ".join(f"n={n} {v:.3f}" for n, v in rel.items())
          + f"; mean {sum(rel.values()) / len(rel):.3f}")
    print(format_report(r))
    if args.json:
        with open(args.json, "w") as f:
            json.dump(r, f, indent=1)


def cmd_train(args):
    from cambio.train.config import load_config
    from cambio.train.ppo import train

    overrides = {}
    if args.name:
        overrides["name"] = args.name
    if args.iterations:
        overrides["iterations"] = args.iterations
    cfg = load_config(args.config, **overrides)
    train(cfg, resume=args.resume)


def cmd_exploit(args):
    """ROADMAP 3.4: train a fresh best response to a frozen agent, then score it against that
    agent. Its relative win rate is the exploitability proxy: 1.0 = no better than parity.

    The best response starts from the target's own weights when the target is a checkpoint
    (so it begins at exactly 1.0 and every gain is something it found), from ``--init`` if
    given, or fresh with ``--fresh``. A fresh one trains only its own seat, about a quarter of
    the data a self-play run gets per iteration, and stays below parity at any affordable
    budget (docs/experiments.md)."""
    import json
    from pathlib import Path

    from cambio.agents.neural import NeuralAgent
    from cambio.eval.arena import evaluate
    from cambio.train.config import load_config
    from cambio.train.ppo import train

    target = args.target
    p = Path(target)
    label = f"{p.parent.name}-{p.stem}" if target.endswith(".pt") else target.replace(":", "-")
    overrides = {"name": args.name or f"exploit-{label}", "train_vs": target,
                 "eval_opponent": target, "seed": args.seed}
    if args.iterations:
        overrides["iterations"] = args.iterations
    cfg = load_config(args.config, **overrides)
    init = None if args.fresh else args.init or (target if target.endswith(".pt") else None)
    model = train(cfg, init=init)
    rules = load_rules(cfg.rules, **cfg.rules_overrides)
    br = NeuralAgent(model.cpu().eval(), rules.values, discard_counts=cfg.discard_counts, seed=1)
    ev = evaluate(br, make_agent(target, rules, seed=2), rules, games_per_size=args.games)
    print(f"\nbest response ({cfg.iterations} iterations) vs a field of {target}:")
    print(ev.table())
    out = cfg.out / "exploit.json"
    out.write_text(json.dumps({"target": target, "init": init, "iterations": cfg.iterations,
                               "games_per_size": args.games, **ev.as_dict()}, indent=2))
    print(f"wrote {out}")


def cmd_profile(args):
    import json

    from cambio.train.config import load_config
    from cambio.train.profile import profile, report

    cfg = load_config(args.config)
    p = profile(cfg, checkpoint=args.checkpoint, iterations=args.iterations,
                devices=args.devices.split(","),
                minibatches=[int(x) for x in args.minibatch.split(",")] if args.minibatch
                else None, skip_eval=args.no_eval,
                variants=[v.strip() for v in args.variants.split(";")] if args.variants else None)
    print(report(p))
    if args.json:
        with open(args.json, "w") as f:
            json.dump(p, f, indent=2)


def _checkpoints(run, count: int | None):
    """A run's checkpoints, oldest first; at most ``count``, evenly spaced, ending at the last."""
    from pathlib import Path

    ckpts = sorted(Path(run).glob("ckpt_*.pt"))
    if count and len(ckpts) > count:
        step = len(ckpts) / count
        ckpts = [ckpts[round(step * (i + 1)) - 1] for i in range(count)]
    return ckpts


def cmd_ladder(args):
    import re
    from pathlib import Path

    from cambio.eval import ladder as L

    rules = _rules(args)
    sizes = [int(x) for x in args.sizes.split(",")]
    g = L.Gauntlet.load(args.gauntlet)
    agents = L.gauntlet_agents(g, rules)
    mem = _mem(args.memory)
    print(f"calibrating the gauntlet ({len(g.names)} players, {args.calibration_games} "
          f"games per size)...", flush=True)
    g_ratings, thetas = L.calibrate(g, agents, rules, sizes, args.calibration_games, memory=mem)
    print(L.table(list(g_ratings.items()), sizes))
    candidates = []
    for target in args.targets:
        path = Path(target)
        if path.is_dir():
            run = path.name
            for ck in _checkpoints(path, args.count):
                it = int(re.findall(r"\d+", ck.stem)[-1])
                candidates.append((f"{run}@{it}", ck))
        else:
            # a file is named by its run folder too: runs/a/latest.pt and runs/b/latest.pt are
            # two candidates, not one (a name is the results' key)
            candidates.append((f"{path.parent.name}/{path.stem}" if path.parent.name else path.stem,
                               path))
    seen: dict[str, int] = {}
    for i, (name, ck) in enumerate(candidates):
        seen[name] = seen.get(name, 0) + 1
        if seen[name] > 1:
            candidates[i] = (f"{name} ({seen[name]})", ck)
    rows = []
    if candidates:
        print(f"\nrating {len(candidates)} checkpoint(s), {args.games} games per size each...",
              flush=True)
    stamps = {}
    for name, ck in candidates:
        agent = make_agent(str(ck), rules, seed=1)
        stamps[name] = _ckpt_line(ck)
        rows.append((name, L.rate(agent, g, agents, thetas, rules, sizes, args.games, memory=mem)))
        print(f"  {name}: {rows[-1][1].mean:.0f} ± {rows[-1][1].mean_se:.0f}", flush=True)
    if rows:
        print()
        print(L.table(rows, sizes))
        for warning in L.regressions(rows):
            print(f"  regression: {warning}")
    settings = {"sizes": sizes, "games": args.games, "calibration_games": args.calibration_games,
                "memory": mem, "rules": args.rules, "rule_overrides": args.rule or []}
    out = args.out
    if out is None and len(args.targets) == 1 and Path(args.targets[0]).is_dir():
        out = Path(args.targets[0]) / "ladder.json"
    if out:
        L.save(out, g, settings, g_ratings, rows, rules=rules, candidate_stamps=stamps)
        print(f"wrote {out}")


def _ckpt_line(path) -> str:
    import torch

    from cambio.stamp import describe

    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    it = ckpt.get("iteration")
    return (f"iteration {it}, " if it is not None else "") + describe(ckpt.get("stamp"))


def cmd_info(args):
    """What produced a checkpoint or a run: commit, rules, config."""
    import json
    from pathlib import Path

    from cambio.stamp import describe, mismatches, rules_hash

    rules = _rules(args)
    for target in args.targets:
        path = Path(target)
        if path.is_dir():
            run = path / "run.json"
            if not run.exists():
                print(f"{path}: no run.json (trained before run metadata existed)")
                continue
            for s in json.loads(run.read_text())["stamps"]:
                print(f"{path}: from iteration {s.get('start_iteration', 0)}: {describe(s)}")
            continue
        import torch

        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        print(f"{path}: {_ckpt_line(path)}")
        print(f"  net {ckpt['config']}")
        s = ckpt.get("stamp")
        if s and args.config:
            print(json.dumps(s.get("config"), indent=2))
        for why in mismatches(s, rules):
            print(f"  note: {why}; the current rules hash to {rules_hash(rules)}")


def cmd_sample(args):
    """Sample games from saved checkpoints: one per checkpoint, oldest first."""
    import re
    from pathlib import Path

    from cambio.eval.samples import sample_game, save_game
    from cambio.nn.model import load

    rules = _rules(args)
    run = Path(args.run)
    ckpts = _checkpoints(run, args.count)
    players = [int(x) for x in args.players.split(",")]
    rng = random.Random(args.seed)
    same = rng.getrandbits(48)
    for ck in ckpts:
        gen = int(re.findall(r"\d+", ck.stem)[-1])
        model, _ = load(ck)
        seed = same if args.same_deal else rng.getrandbits(48)
        rec = sample_game(model, rules, players, [_mem(args.memory)], seed, generation=gen)
        save_game(rec, run / "games" / f"gen_{gen:05d}.json")
        print(f"generation {gen}: {rec['n']} players, {len(rec['steps'])} decisions")
    print(f"review with: cambio review {run}")


def cmd_review(args):
    from cambio.eval.review import review

    with contextlib.suppress(BrokenPipeError, KeyboardInterrupt, EOFError):
        review(args.path, interactive=False if args.print else None, game=args.game,
               color=False if args.no_color else None)


def cmd_predict(args):
    from cambio.train import predict as P

    if args.action == "train":
        cfg = P.load_config(args.config, name=args.name, iterations=args.iterations)
        P.train(cfg, resume=args.resume)
    elif args.action == "eval":
        agents = args.agents.split(",") if args.agents else None
        players = [int(x) for x in args.players.split(",")] if args.players else None
        print(P.report(P.eval_checkpoint(args.target, args.games, args.seed, agents=agents,
                                         players=players)))
    else:
        P.show(args.target, seed=args.seed, seat=args.seat)


def cmd_winprob(args):
    from cambio.train import winprob as W

    if args.action == "train":
        cfg = W.load_config(args.config, name=args.name, iterations=args.iterations)
        W.train(cfg, resume=args.resume)
    else:
        players = [int(x) for x in args.players.split(",")] if args.players else None
        if args.action == "call":
            print(W.report_at_call(W.eval_at_call(args.target, args.games, args.seed,
                                                  players=players)))
        else:
            print(W.report(W.eval_checkpoint(args.target, args.games, args.seed,
                                             players=players)))


def cmd_plot(args):
    from cambio.eval.curves import load_curves, plot

    out = plot(args.runs, out=args.out, window=args.window)
    for run in args.runs:
        c = load_curves(run)
        it, best = c.best()
        last = c.rel_mean[-1] if c.rel_mean else float("nan")
        print(f"{c.name}: {c.iters[-1] if c.iters else 0} iterations, vs {c.opponent} "
              f"last {last:.3f}, best {best:.3f} (iteration {it})")
    print(f"wrote {out}")


def main(argv=None):
    p = argparse.ArgumentParser(prog="cambio")
    p.add_argument("--rules", default="standard", help="preset name or YAML path")
    p.add_argument("--rule", action="append", help="override one rule, e.g. snap_others=true")
    sub = p.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("bench", help="engine speed")
    b.add_argument("--seconds", type=float, default=5)
    b.set_defaults(fn=cmd_bench)

    pl = sub.add_parser("play", help="print one game")
    pl.add_argument("agents", nargs="+",
                    help="random | heuristic[:call_threshold=4] | ckpt.pt, one per seat")
    pl.add_argument("--seed", type=int, default=0)
    pl.add_argument("--memory", default=None)
    pl.set_defaults(fn=cmd_play)

    e = sub.add_parser("eval", help="candidate vs a field of opponents, by table size")
    e.add_argument("candidate")
    e.add_argument("opponent")
    e.add_argument("--games", type=int, default=200, help="per table size")
    e.add_argument("--sizes", default=SIZES)
    e.add_argument("--memory", default=None)
    e.add_argument("--opp-memory", default=None)
    e.set_defaults(fn=cmd_eval)

    du = sub.add_parser("duplicate", help="duplicate deals: how much the deal decides; a "
                        "sharper eval (each deal with the candidate in every seat)")
    du.add_argument("candidate")
    du.add_argument("opponent")
    du.add_argument("--deals", type=int, default=1000, help="per table size (n games each)")
    du.add_argument("--sizes", default=SIZES)
    du.add_argument("--memory", default=None)
    du.add_argument("--opp-memory", default=None)
    du.set_defaults(fn=cmd_duplicate)

    kp = sub.add_parser("keep", help="behaviour check: does it keep a card it could slam later?")
    kp.add_argument("agents", nargs="+")
    kp.add_argument("--opponent", default="careful")
    kp.add_argument("--games", type=int, default=1000, help="per table size")
    kp.add_argument("--sizes", default=SIZES)
    kp.set_defaults(fn=cmd_keep)
    sl = sub.add_parser("slams", help="behaviour check: what it does with its slam windows")
    sl.add_argument("agents", nargs="+")
    sl.add_argument("--opponent", default="careful")
    sl.add_argument("--games", type=int, default=1000, help="per table size")
    sl.add_argument("--sizes", default=SIZES)
    sl.set_defaults(fn=cmd_slams)
    hu = sub.add_parser("human", help="play against careful (or any agent) yourself, in the "
                        "terminal; your record and Elo are kept in runs/human/")
    hu.add_argument("--opponent", default="careful", help="careful | heuristic | ckpt.pt | ...")
    hu.add_argument("--games", type=int, default=None, help="stop after this many (default: ask)")
    hu.add_argument("--probs", action="store_true", help="start with probabilities on (p toggles)")
    hu.add_argument("--no-elo", action="store_true", help="skip rating the opponent")
    hu.add_argument("--seed", type=int, default=None)
    hu.set_defaults(fn=cmd_human)
    tb = sub.add_parser("table", help="play 2-8 player games in the browser against careful "
                        "(or any agent), with hover-over card probabilities")
    tb.add_argument("--players", type=int, default=4)
    tb.add_argument("--opponent", default="careful")
    tb.add_argument("--probs", action="store_true", help="start with probabilities on")
    tb.add_argument("--predictor", default="auto",
                    help="card predictor checkpoint (auto: runs/predict-2to8, else "
                    "runs/predict-6p; missing: card counting)")
    tb.add_argument("--winprob", default="auto",
                    help="win model checkpoint (auto: runs/winprob-2to8, else runs/winprob; "
                    "missing: no win chances)")
    tb.add_argument("--port", type=int, default=8765)
    tb.add_argument("--seed", type=int)
    tb.add_argument("--no-browser", action="store_true")
    tb.set_defaults(fn=cmd_table)

    ki = sub.add_parser("kings", help="king-decision diagnostic: swap rate, probes, value head")
    ki.add_argument("checkpoint")
    ki.add_argument("--opponent", default="careful")
    ki.add_argument("--games", type=int, default=1500, help="per table size")
    ki.add_argument("--sizes", default=SIZES)
    ki.add_argument("--policy", choices=["lower", "value"], default=None,
                    help="override the king's decision: swap only for a lower card, or by the "
                         "value head's comparison")
    ki.add_argument("--json", default=None, help="write the report here")
    ki.set_defaults(fn=cmd_kings)

    la = sub.add_parser("ladder", help="rate checkpoints against a fixed gauntlet, by table size")
    la.add_argument("targets", nargs="*", help="run directories and/or checkpoint files")
    la.add_argument("--gauntlet", default="configs/ladder.yml")
    la.add_argument("--count", type=int, default=10, help="checkpoints per run, evenly spaced")
    la.add_argument("--games", type=int, default=1000, help="per table size, per checkpoint")
    la.add_argument("--calibration-games", type=int, default=3000,
                    help="per table size, gauntlet only")
    la.add_argument("--sizes", default=SIZES)
    la.add_argument("--memory", default=None)
    la.add_argument("--out", help="JSON results (default: <run>/ladder.json for one run)")
    la.set_defaults(fn=cmd_ladder)

    pd = sub.add_parser("predict", help="card prediction (3.23): train a net that only "
                        "predicts hidden cards, score it against card counting, or show a game")
    pd.add_argument("action", choices=["train", "eval", "show"])
    pd.add_argument("target", nargs="?", help="eval/show: a checkpoint")
    pd.add_argument("--config", default="configs/predict/base.yml")
    pd.add_argument("--name")
    pd.add_argument("--iterations", type=int)
    pd.add_argument("--resume")
    pd.add_argument("--games", type=int, default=400)
    pd.add_argument("--agents", help="eval: who plays the games, comma-separated (default: as "
                    "trained)")
    pd.add_argument("--players", help="eval: table sizes, comma-separated (default: as trained)")
    pd.add_argument("--seed", type=int, default=12345)
    pd.add_argument("--seat", type=int, default=0)
    pd.set_defaults(fn=cmd_predict)

    wp = sub.add_parser("winprob", help="win model (3.25): train a net that predicts each "
                        "player's chance of winning from what one player knows, or score one")
    wp.add_argument("action", choices=["train", "eval", "call"])
    wp.add_argument("target", nargs="?", help="eval/call: a checkpoint (call: scored only at "
                    "the moment Cambio is called)")
    wp.add_argument("--config", default="configs/winprob/base.yml")
    wp.add_argument("--name")
    wp.add_argument("--iterations", type=int)
    wp.add_argument("--resume")
    wp.add_argument("--games", type=int, default=400)
    wp.add_argument("--players", help="eval: table sizes, comma-separated (default: as trained)")
    wp.add_argument("--seed", type=int, default=12345)
    wp.set_defaults(fn=cmd_winprob)

    t = sub.add_parser("train", help="PPO self-play")
    t.add_argument("--config", default="configs/train/base.yml")
    t.add_argument("--name")
    t.add_argument("--iterations", type=int)
    t.add_argument("--resume")
    t.set_defaults(fn=cmd_train)

    ex = sub.add_parser("exploit", help="exploitability proxy: train a best response to a frozen "
                        "agent and score it against that agent")
    ex.add_argument("target", help="the frozen agent: a checkpoint, or careful, heuristic, ...")
    ex.add_argument("--config", default="configs/train/base.yml")
    ex.add_argument("--iterations", type=int, default=200)
    ex.add_argument("--games", type=int, default=1000, help="final evaluation, per table size")
    ex.add_argument("--seed", type=int, default=0)
    ex.add_argument("--name")
    ex.add_argument("--init", help="weights to start from (default: the target, if a checkpoint)")
    ex.add_argument("--fresh", action="store_true", help="start from random weights")
    ex.set_defaults(fn=cmd_exploit)

    pr = sub.add_parser("profile", help="where a training iteration's time goes")
    pr.add_argument("--config", default="configs/train/base.yml")
    pr.add_argument("--checkpoint", help="weights to play with (default: fresh); games get "
                    "longer as a model learns, so profile a trained one too")
    pr.add_argument("--iterations", type=int, default=3, help="pool rollouts to average")
    pr.add_argument("--devices", default="cpu,auto", help="update devices, e.g. cpu,mps")
    pr.add_argument("--minibatch", help="minibatch sizes to compare, e.g. 1024,4096,16384")
    pr.add_argument("--no-eval", action="store_true", help="skip the evaluation")
    pr.add_argument("--json", help="also write the raw numbers here")
    pr.add_argument("--variants", help="learner options to compare, ';' between variants, e.g. "
                    "'precision=fp16;compile=true;trunk_rows=0;trunk_rows=1024' "
                    "(an empty one is the config as it is)")
    pr.set_defaults(fn=cmd_profile)

    sa = sub.add_parser("sample", help="save a sample game from each checkpoint of a run")
    sa.add_argument("run", help="run directory, e.g. runs/base")
    sa.add_argument("--count", type=int, default=10, help="at most this many, evenly spaced")
    sa.add_argument("--players", default=SIZES, help="table sizes to draw from")
    sa.add_argument("--memory", default=None)
    sa.add_argument("--same-deal", action="store_true", help="every generation plays one deal")
    sa.add_argument("--seed", type=int, default=0)
    sa.set_defaults(fn=cmd_sample)

    rv = sub.add_parser("review", help="step through saved games turn by turn")
    rv.add_argument("path", help="run directory, its games/ directory, or one game file")
    rv.add_argument("--game", type=int, help="open this game (number in the list)")
    rv.add_argument("--print", action="store_true", help="print everything, no prompts")
    rv.add_argument("--no-color", action="store_true")
    rv.set_defaults(fn=cmd_review)

    pt = sub.add_parser("plot", help="learning curves from metrics.jsonl (one run or several)")
    pt.add_argument("runs", nargs="+", help="run directories (or metrics.jsonl files)")
    pt.add_argument("--out", help="PNG path (default: <first run>/curves.png)")
    pt.add_argument("--window", type=int, default=10, help="moving-average window, iterations")
    pt.set_defaults(fn=cmd_plot)

    inf = sub.add_parser("info", help="what produced a checkpoint or run (commit, rules, config)")
    inf.add_argument("targets", nargs="+", help="checkpoint files and/or run directories")
    inf.add_argument("--config", action="store_true", help="print the full training config")
    inf.set_defaults(fn=cmd_info)

    args = p.parse_args(argv)
    random.seed(0)
    args.fn(args)


if __name__ == "__main__":
    main()
