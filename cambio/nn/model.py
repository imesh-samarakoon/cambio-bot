"""The policy-value network: a transformer over card-position tokens.

Tokens: one global token (phase, held card, discard, table size, ...) plus one per card position
(``MAX_SEATS x MAX_SLOTS``), each with learned seat and slot embeddings. Seats beyond the table
size are masked out of attention, so one network plays 2..6 players.

Heads:
  policy  fixed actions (draw, call, pass, ...) from the global token; each slot action from its
          own position token (a pointer), so "which card" is scored where that card is encoded.
  value   a distribution over who wins, per relative seat (softmax over the seats present);
          the actor's value is entry 0. Predicting every seat's chance is a richer signal than
          one scalar and is a natural target for probing what the model believes.

No recurrence, by design: all memory is the engine's explicit memory (see env/encode.py).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
from torch import nn

from cambio.env.encode import GLOBAL_DIM, N_TOKENS, SLOT_DIM
from cambio.game import actions as A


@dataclass
class NetConfig:
    d_model: int = 128
    layers: int = 3
    heads: int = 4
    ff_mult: int = 2
    dropout: float = 0.0


class CambioNet(nn.Module):
    def __init__(self, cfg: NetConfig | None = None):
        super().__init__()
        self.cfg = cfg = cfg or NetConfig()
        d = cfg.d_model
        self.slot_in = nn.Linear(SLOT_DIM, d)
        self.glob_in = nn.Linear(GLOBAL_DIM, d)
        self.seat_emb = nn.Parameter(torch.randn(A.MAX_SEATS, 1, d) * 0.02)
        self.slot_emb = nn.Parameter(torch.randn(1, A.MAX_SLOTS, d) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d, cfg.heads, d * cfg.ff_mult, cfg.dropout, batch_first=True, norm_first=True
        )
        self.trunk = nn.TransformerEncoder(layer, cfg.layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.fixed_head = nn.Linear(d, A.SLOT_BASE)
        self.slot_head = nn.Linear(d, 1)
        self.value_head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, A.MAX_SEATS))
        seat_of_token = torch.arange(N_TOKENS) // A.MAX_SLOTS
        self.register_buffer("seat_of_token", seat_of_token, persistent=False)

    def forward(self, slots, glob, mask, n_players, return_hidden: bool = False):
        """-> (masked policy logits [B, N_ACTIONS], value logits [B, MAX_SEATS] masked)."""
        b = slots.shape[0]
        pos = (self.seat_emb + self.slot_emb).reshape(1, N_TOKENS, -1)
        x = torch.cat([self.glob_in(glob).unsqueeze(1), self.slot_in(slots) + pos], dim=1)
        absent = self.seat_of_token.unsqueeze(0) >= n_players.unsqueeze(1)  # [B, N_TOKENS]
        pad = torch.cat([torch.zeros(b, 1, dtype=torch.bool, device=x.device), absent], dim=1)
        h = self.norm(self.trunk(x, src_key_padding_mask=pad))
        g = h[:, 0]
        logits = torch.cat([self.fixed_head(g), self.slot_head(h[:, 1:]).squeeze(-1)], dim=1)
        logits = logits.masked_fill(~mask, -1e9)
        seats = torch.arange(A.MAX_SEATS, device=x.device).unsqueeze(0)
        seat_absent = seats >= n_players.unsqueeze(1)
        value_logits = self.value_head(g).masked_fill(seat_absent, -1e9)
        if return_hidden:
            return logits, value_logits, h
        return logits, value_logits

    def config_dict(self) -> dict:
        return asdict(self.cfg)


def save(model: CambioNet, path, **extra) -> None:
    torch.save({"config": model.config_dict(), "state": model.state_dict(), **extra}, path)


def load(path, map_location="cpu") -> tuple[CambioNet, dict]:
    ckpt = torch.load(path, map_location=map_location, weights_only=False)
    from cambio.stamp import observation

    built_for = (ckpt.get("stamp") or {}).get("observation")
    if built_for and built_for != observation():
        raise ValueError(f"{path} was built for observation layout {built_for}, the code now "
                         f"has {observation()}: retrain, or check out commit "
                         f"{ckpt['stamp']['commit']}")
    model = CambioNet(NetConfig(**ckpt["config"]))
    try:
        model.load_state_dict(ckpt["state"])
    except RuntimeError as e:  # unstamped checkpoints from before the layout changed
        raise ValueError(f"{path} does not fit this code's network (saved before an encoding "
                         f"change; see docs/experiments.md for the commit): {e}") from None
    model.eval()
    return model, ckpt
