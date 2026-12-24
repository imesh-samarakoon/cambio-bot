"""Agents by name: ``random`` | ``heuristic`` | ``careful`` | ``heuristic:call_threshold=4`` |
``ckpt.pt``.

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
    if spec.endswith(".pt") or ":" not in spec:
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
    if not name.endswith(".pt"):
        raise ValueError(f"unknown agent {spec!r}: random | heuristic[:k=v,...] | "
                         "careful[:k=v,...] | path/to.pt")
    from cambio.agents.neural import NeuralAgent
    from cambio.nn.model import load
    from cambio.stamp import mismatches

    model, ckpt = load(name)
    for why in mismatches(ckpt.get("stamp"), rules):
        warnings.warn(f"{name}: {why}", stacklevel=2)
    return NeuralAgent(model, rules.values, seed=seed, name=name, **kwargs)
