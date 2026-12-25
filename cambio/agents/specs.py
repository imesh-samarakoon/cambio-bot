"""Agents by name: ``random`` | ``heuristic`` | ``careful`` | ``heuristic:call_threshold=4`` |
``ckpt.pt`` | ``search:ckpt=x.pt[,worlds=8,depth=4,read=self,gate=0.05]`` (decision-time search) |
``cheat:base=careful[,call_lead=1]`` or ``cheat:base=x.pt`` (sees every card in every hand).

One place turns a string into an agent, for the CLI, the ladder's gauntlet and anything else
that names players. ``name:key=value,key=value`` passes keyword arguments to the agent's
constructor (numbers and true/false are parsed).
"""

from __future__ import annotations

import warnings

from cambio.agents.base import Agent, RandomAgent
from cambio.agents.careful import CarefulAgent
from cambio.agents.heuristic import HeuristicAgent
from cambio.game import Rules


def _parse(v: str):
    low = v.lower()
    if low in ("true", "false"):
        return low == "true"
    for cast in (int, float):
        try:
            return cast(v)
        except ValueError:
            pass
    return v


def parse_spec(spec: str) -> tuple[str, dict]:
    """``"heuristic:call_threshold=4"`` -> ``("heuristic", {"call_threshold": 4})``."""
    if ":" not in spec or (spec.endswith(".pt") and not spec.startswith(("search:", "cheat:"))):
        return spec, {}
    name, args = spec.split(":", 1)
    kwargs = {}
    for kv in filter(None, args.split(",")):
        k, _, v = kv.partition("=")
        if not _:
            raise ValueError(f"bad agent argument {kv!r} in {spec!r}: use key=value")
        kwargs[k.strip()] = _parse(v.strip())
    return name, kwargs


def make_agent(spec: str, rules: Rules, seed: int = 0) -> Agent:
    name, kwargs = parse_spec(spec)
    if name == "random":
        return RandomAgent(seed, **kwargs)
    if name == "heuristic":
        agent = HeuristicAgent(rules, **kwargs)
        if kwargs:
            agent.name = spec
        return agent
    if name == "careful":
        agent = CarefulAgent(rules, **kwargs)
        if kwargs:
            agent.name = spec
        return agent
    if name == "search":   # search:ckpt=runs/x/latest.pt[,worlds=8,depth=4,...]
        from cambio.agents.search import SearchAgent

        kwargs = dict(kwargs)
        ckpt = kwargs.pop("ckpt", None)
        if not ckpt:
            raise ValueError(f"{spec!r}: search needs ckpt=path/to.pt")
        for k in ("depth", "gate"):   # none: to the end; no call search
            if str(kwargs.get(k, "")).lower() in ("none", "end"):
                kwargs[k] = None
        return SearchAgent(make_agent(ckpt, rules, seed), seed=seed, name=spec, **kwargs)
    if name == "cheat":   # cheat:base=careful[,careful's keyword arguments] | cheat:base=x.pt
        from cambio.agents.cheat import CheatAgent

        kwargs = dict(kwargs)
        base = kwargs.pop("base", "careful")
        inner = make_agent(base + (":" + ",".join(f"{k}={v}" for k, v in kwargs.items())
                                   if kwargs else ""), rules, seed)
        return CheatAgent(inner, name=spec)
    if not name.endswith(".pt"):
        raise ValueError(f"unknown agent {spec!r}: random | heuristic[:k=v,...] | "
                         "careful[:k=v,...] | search:ckpt=x.pt[,...] | cheat:base=...[,...] | "
                         "path/to.pt")
    from cambio.agents.neural import NeuralAgent
    from cambio.nn.model import load
    from cambio.stamp import mismatches

    model, ckpt = load(name)
    for why in mismatches(ckpt.get("stamp"), rules):
        warnings.warn(f"{name}: {why}", stacklevel=2)
    return NeuralAgent(model, rules.values, seed=seed, name=name, **kwargs)
