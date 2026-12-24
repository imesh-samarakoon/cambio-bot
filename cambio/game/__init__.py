"""The game: every rule lives here (rules.py + presets/), played by one engine (engine.py)."""

from cambio.game.engine import Game, Phase, View
from cambio.game.rules import Rules, load_rules

__all__ = ["Game", "Phase", "Rules", "View", "load_rules"]
