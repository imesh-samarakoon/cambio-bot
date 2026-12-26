"""Run metadata: what code, rules and config produced a run, a checkpoint or a result.

``stamp(rules, config)`` is a JSON-safe dict: the git commit (with ``-dirty`` when the working
tree had uncommitted changes), a short hash of the rules, the rules and config themselves, the
observation layout the network was built for, and library versions. Training writes one to
``runs/<name>/run.json`` at every start or resume and into every checkpoint; ``cambio info``
prints them. Two results are comparable when their rules hashes match and their commits differ
only in ways that don't touch the engine, encoding or agents.
"""

from __future__ import annotations

import functools
import hashlib
import json
import platform
import subprocess
from dataclasses import MISSING, fields
from datetime import UTC, datetime
from pathlib import Path

from cambio.game.rules import Rules, rules_to_dict

REPO = Path(__file__).resolve().parent.parent


@functools.cache
def git_commit() -> str:
    """The checked-out commit, ``<sha>-dirty`` with uncommitted changes, or ``unknown``."""
    try:
        sha = subprocess.run(["git", "rev-parse", "--short=12", "HEAD"], cwd=REPO,
                             capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"],
                               cwd=REPO, capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return f"{sha}-dirty" if dirty.strip() else sha


def rules_hash(rules: Rules) -> str:
    """12 hex digits that change whenever any rule changes."""
    blob = json.dumps(rules_to_dict(rules), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()[:12]


def observation() -> dict:
    """The encoding and action space a network is built for: a checkpoint only loads into code
    with the same layout."""
    from cambio.env.encode import GLOBAL_DIM, SLOT_DIM
    from cambio.game import actions as A

    return {"slot_dim": SLOT_DIM, "global_dim": GLOBAL_DIM, "n_actions": A.N_ACTIONS,
            "max_seats": A.MAX_SEATS, "max_slots": A.MAX_SLOTS}


def stamp(rules: Rules, config: dict | None = None, **extra) -> dict:
    import numpy
    import torch

    return {
        "commit": git_commit(),
        "rules_hash": rules_hash(rules),
        "rules": rules_to_dict(rules),
        "config": config,
        "observation": observation(),
        "versions": {"python": platform.python_version(), "torch": torch.__version__,
                     "numpy": numpy.__version__},
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        **extra,
    }


def describe(s: dict | None) -> str:
    """One line for a stamp; old checkpoints have none."""
    if not s:
        return "unstamped (saved before run metadata existed)"
    cfg = s.get("config") or {}
    name = f"run {cfg['name']}, " if cfg.get("name") else ""
    return (f"{name}commit {s['commit']}, rules {s['rules_hash']}, "
            f"torch {s['versions']['torch']}, {s['created']}")


def mismatches(s: dict | None, rules: Rules) -> list[str]:
    """Why a stamped checkpoint may not fit the current code and rules (empty if it does)."""
    if not s:
        return []
    out = []
    if s.get("rules_hash") != rules_hash(rules):
        # a rule added since the checkpoint was stamped played as its default then
        defaults = {f.name: f.default for f in fields(Rules) if f.default is not MISSING}
        trained = {**defaults, **s.get("rules", {})}
        now = rules_to_dict(rules)
        diff = sorted(k for k in set(trained) | set(now) if trained.get(k) != now.get(k))
        if diff or not s.get("rules"):
            out.append(f"trained under other rules (differs in: {', '.join(diff) or '?'})")
    if s.get("observation") and s["observation"] != observation():
        out.append(f"built for another observation layout {s['observation']}")
    return out
