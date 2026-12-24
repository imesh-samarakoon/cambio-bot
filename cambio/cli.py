"""Command line: ``cambio bench | play | eval | train``."""

from __future__ import annotations

import argparse
import random
import time

from cambio.agents.base import Agent, RandomAgent
from cambio.agents.heuristic import HeuristicAgent
from cambio.game import Game, Rules, cards, load_rules
from cambio.game import actions as A


def _rules(args) -> Rules:
    overrides = {}
    for kv in args.rule or []:
        k, v = kv.split("=", 1)
        parsed = int(v) if v.lstrip("-").isdigit() else v
        overrides[k] = {"true": True, "false": False}.get(v.lower(), parsed)
    return load_rules(args.rules, **overrides)


def _mem(s: str | None):
    return None if s in (None, "none", "inf") else int(s)


def make_agent(spec: str, rules: Rules, seed: int = 0) -> Agent:
    """``random`` | ``heuristic`` | path to a checkpoint (.pt)."""
    if spec == "random":
        return RandomAgent(seed)
    if spec == "heuristic":
        return HeuristicAgent(rules)
    from cambio.agents.neural import NeuralAgent
    from cambio.nn.model import load

    model, _ = load(spec)
    return NeuralAgent(model, rules.values, seed=seed, name=spec)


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
        a = agents[actor].act(g.view(actor))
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


def main(argv=None):
    p = argparse.ArgumentParser(prog="cambio")
    p.add_argument("--rules", default="standard", help="preset name or YAML path")
    p.add_argument("--rule", action="append", help="override one rule, e.g. snap_others=true")
    sub = p.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("bench", help="engine speed")
    b.add_argument("--seconds", type=float, default=5)
    b.set_defaults(fn=cmd_bench)

    pl = sub.add_parser("play", help="print one game")
    pl.add_argument("agents", nargs="+", help="random | heuristic | ckpt.pt, one per seat")
    pl.add_argument("--seed", type=int, default=0)
    pl.add_argument("--memory", default=None)
    pl.set_defaults(fn=cmd_play)

    e = sub.add_parser("eval", help="candidate vs a field of opponents, by table size")
    e.add_argument("candidate")
    e.add_argument("opponent")
    e.add_argument("--games", type=int, default=200, help="per table size")
    e.add_argument("--sizes", default="2,3,4,5,6")
    e.add_argument("--memory", default=None)
    e.add_argument("--opp-memory", default=None)
    e.set_defaults(fn=cmd_eval)

    t = sub.add_parser("train", help="PPO self-play")
    t.add_argument("--config", default="configs/train/base.yml")
    t.add_argument("--name")
    t.add_argument("--iterations", type=int)
    t.add_argument("--resume")
    t.set_defaults(fn=cmd_train)

    args = p.parse_args(argv)
    random.seed(0)
    args.fn(args)


if __name__ == "__main__":
    main()
