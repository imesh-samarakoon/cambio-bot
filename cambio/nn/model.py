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

Only card positions attend (``skip_empty``): an empty slot or an absent seat is masked out of
attention, and the trunk runs on the positions that hold a card, packed to the longest row of the
batch (a mean of 13 of 48 in base's games; empty slots are never legal actions). Packing is the
same function as masking, at about half the arithmetic. Checkpoints saved before it keep their
behaviour: their config lacks the flag, and ``load`` reads that as False.

No recurrence, by design: all memory is the engine's explicit memory (see env/encode.py).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
from torch import nn

from cambio.env.encode import (
    GLOBAL_DIM,
    N_TOKENS,
    S_LOOK,
    S_OCC,
    S_PEND,
    S_SEL,
    SLOT_DIM,
    HistLayout,
    global_layout,
    hist_dim,
    hist_turns,
)
from cambio.game import actions as A
from cambio.game import cards


@dataclass
class NetConfig:
    d_model: int = 128
    layers: int = 3
    heads: int = 4
    ff_mult: int = 2
    dropout: float = 0.0
    skip_empty: bool = True  # only card positions attend; False: every slot of a present seat
    belief: bool = False  # belief heads (3.10): each card's class, each seat's total
    # slot tokens carry the public move history (3.11): false/0 none, true each seat's last 3
    # turns (the original), an int that many (encode.hist_turns)
    history: bool | int = False
    king_pointer: bool = False  # the king's swap also scored on its two cards' tokens (3.8)
    # a privileged critic (3.20): slot tokens also read the true card at each position (one-hot
    # class, from encode.truth); training only, its value head the baseline, never played
    privileged: bool = False
    # the win model (3.25): slot tokens also read a card predictor's class distribution at each
    # position it does not know (zeros elsewhere), passed as card_probs=
    card_probs: bool = False


class CambioNet(nn.Module):
    def __init__(self, cfg: NetConfig | None = None):
        super().__init__()
        self.cfg = cfg = cfg or NetConfig()
        d = cfg.d_model
        self.slot_in = nn.Linear(
            SLOT_DIM + hist_dim(cfg.history)
            + cards.N_CLASSES * (int(cfg.privileged) + int(cfg.card_probs)), d)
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
        if cfg.belief:  # auxiliary: trained on the true cards, never read by the policy
            self.card_head = nn.Linear(d, cards.N_CLASSES)
            self.total_head = nn.Linear(d, A.MAX_SEATS)
        if cfg.king_pointer:  # CONFIRM += a(own card's token) + b(looked-at card's token)
            self.king_head = nn.Linear(d, 2)
            self.register_buffer("confirm_hot", torch.eye(A.SLOT_BASE)[A.CONFIRM],
                                 persistent=False)
        self.value_head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, A.MAX_SEATS))
        seat_of_token = torch.arange(N_TOKENS) // A.MAX_SLOTS
        self.register_buffer("seat_of_token", seat_of_token, persistent=False)
        self.pack = True  # skip_empty: drop masked positions (False: mask them in place; tests)
        self.trunk_rows = 0  # the trunk runs on at most this many rows at a time (0: all)

    def skipped(self, slots, n_players):
        """[B, N_TOKENS] True where a position does not attend: an absent seat, and with
        ``skip_empty`` a slot with no card (nor a selection, look or pending card on it)."""
        skip = self.seat_of_token.unsqueeze(0) >= n_players.unsqueeze(1)
        if self.cfg.skip_empty:
            card = slots[..., [S_OCC, S_SEL, S_LOOK, S_PEND]].amax(-1) > 0
            skip = skip | ~card
        return skip

    def _trunk(self, x, pad):
        """The trunk over [B, T, d] with its padding mask. With ``trunk_rows`` the rows go
        through in groups of at most that many: on MPS one large batch costs far more per row
        than several smaller ones (ROADMAP 2.11). Rows are sorted by length first and each group
        is cut to its own longest row, so the groups also carry less padding. A row attends
        only within itself, so this is the same function. Positions past a group's longest row
        come back as zeros: padding, whose outputs are never read (the policy masks them, the
        belief loss skips them)."""
        b = x.shape[0]
        if not self.trunk_rows or b <= self.trunk_rows:
            return self.trunk(x, src_key_padding_mask=pad)
        lengths = (~pad).sum(1)
        rows = torch.argsort(lengths, stable=True)
        groups = rows.tensor_split(-(-b // self.trunk_rows))       # equal sizes, <= trunk_rows
        longest = [int(n) for n in torch.stack([lengths[g].max() for g in groups]).tolist()]
        t = x.shape[1]
        out = [nn.functional.pad(self.trunk(x[g, :n], src_key_padding_mask=pad[g, :n]),
                                 (0, 0, 0, t - n)) for g, n in zip(groups, longest, strict=True)]
        return torch.cat(out)[torch.argsort(rows)]

    def forward(self, slots, glob, mask, n_players, return_hidden: bool = False,
                return_belief: bool = False, true_cards=None, card_probs=None):
        """-> (masked policy logits [B, N_ACTIONS], value logits [B, MAX_SEATS] masked).
        ``return_hidden`` adds the trunk's output [B, 1 + N_TOKENS, d] (zeros where skipped);
        ``return_belief`` (a belief net) adds (card class logits [B, N_TOKENS, N_CLASSES],
        predicted totals / 10 [B, MAX_SEATS]). ``true_cards``: a privileged net's true card class
        at every position [B, N_TOKENS] (-1: none), as ``encode.truth`` lays it out."""
        b = slots.shape[0]
        pos = (self.seat_emb + self.slot_emb).reshape(1, N_TOKENS, -1)
        inp = slots
        if self.cfg.privileged:
            if true_cards is None:
                raise ValueError("a privileged net reads the true cards: pass true_cards=")
            onehot = nn.functional.one_hot(true_cards.clamp(min=0), cards.N_CLASSES)
            inp = torch.cat([slots, onehot.to(slots.dtype) * (true_cards >= 0).unsqueeze(-1)], -1)
        if self.cfg.card_probs:
            if card_probs is None:
                raise ValueError("this net reads a card predictor's output: pass card_probs=")
            inp = torch.cat([inp, card_probs.to(slots.dtype)], -1)
        tokens = self.slot_in(inp) + pos
        skip = self.skipped(slots, n_players)                                # [B, N_TOKENS]
        king = slots[..., [S_SEL, S_LOOK]] if self.cfg.king_pointer else None  # [B, N, 2]
        order = None
        if self.cfg.skip_empty and self.pack:
            # kept positions first, in their order; cut to the longest row (one host sync)
            order = torch.sort(skip.to(torch.int32), dim=1, stable=True).indices
            order = order[:, : max(int((~skip).sum(1).max()), 1)]
            tokens = tokens.gather(1, order.unsqueeze(-1).expand(-1, -1, tokens.shape[-1]))
            skip = skip.gather(1, order)
            if king is not None:
                king = king.gather(1, order.unsqueeze(-1).expand(-1, -1, 2))
        x = torch.cat([self.glob_in(glob).unsqueeze(1), tokens], dim=1)
        pad = torch.cat([torch.zeros(b, 1, dtype=torch.bool, device=x.device), skip], dim=1)
        h = self.norm(self._trunk(x, pad))
        g = h[:, 0]
        slot_logits = self.slot_head(h[:, 1:]).squeeze(-1)
        if order is not None:  # back to every position; the skipped ones are never legal
            slot_logits = torch.zeros(b, N_TOKENS, dtype=slot_logits.dtype,
                                      device=h.device).scatter(
                1, order, slot_logits)
        fixed = self.fixed_head(g)
        if king is not None:
            # both marks are set only at KING_DECIDE, the one phase where CONFIRM is legal
            look = king[..., 1].amax(1, keepdim=True)                     # [B, 1]
            k = (self.king_head(h[:, 1:]) * king).sum((1, 2)).unsqueeze(1) * look
            fixed = fixed + k * self.confirm_hot
        # float32 from here (a no-op unless autocast): -1e9 does not fit in float16
        logits = torch.cat([fixed, slot_logits], dim=1).float()
        logits = logits.masked_fill(~mask, -1e9)
        seats = torch.arange(A.MAX_SEATS, device=x.device).unsqueeze(0)
        seat_absent = seats >= n_players.unsqueeze(1)
        value_logits = self.value_head(g).float().masked_fill(seat_absent, -1e9)
        extra = []
        if return_belief:
            card = self.card_head(h[:, 1:]).float()
            if order is not None:
                card = torch.zeros(b, N_TOKENS, card.shape[-1], dtype=card.dtype,
                                   device=h.device).scatter(
                    1, order.unsqueeze(-1).expand_as(card), card)
            extra.append((card, self.total_head(g).float()))
        if return_hidden:
            if order is not None:
                full = torch.zeros(b, N_TOKENS, h.shape[-1], dtype=h.dtype, device=h.device)
                kept = h[:, 1:].masked_fill(skip.unsqueeze(-1), 0)
                full = full.scatter(1, order.unsqueeze(-1).expand_as(kept), kept)
                h = torch.cat([h[:, :1], full], dim=1)
            return (logits, value_logits, h, *extra)
        return (logits, value_logits, *extra)

    def config_dict(self) -> dict:
        return asdict(self.cfg)


def save(model: CambioNet, path, **extra) -> None:
    torch.save({"config": model.config_dict(), "state": model.state_dict(), **extra}, path)


def fit_seats(state: dict, cfg: NetConfig) -> dict:
    """A state dict saved when MAX_SEATS was smaller (6 until 2026-12-29), widened to this code's
    MAX_SEATS: every new seat's input columns and output rows are zeros and its embedding is
    zero, so at the table sizes it was trained for the net computes exactly what it did.
    A state already this wide comes back unchanged."""
    old = state["seat_emb"].shape[0]
    new = A.MAX_SEATS
    if old == new:
        return state
    if old > new:
        raise ValueError(f"checkpoint has {old} seats, this code at most {new}")
    state = dict(state)
    grow = new - old
    # global input: each block keeps its offset in the new layout, seat-sized blocks grow
    w = state["glob_in.weight"]
    cols = []
    lay_new = global_layout(new)
    for name, (_, size) in global_layout(old).items():
        start = lay_new[name][0]
        cols.extend(range(start, start + size))
    wide = w.new_zeros(w.shape[0], GLOBAL_DIM)
    wide[:, cols] = w
    state["glob_in.weight"] = wide
    # slot input: the history's per-seat "seen" flags end the history block; insert after them
    if cfg.history:
        at = SLOT_DIM + HistLayout(hist_turns(cfg.history), old).dim
        w = state["slot_in.weight"]
        state["slot_in.weight"] = torch.cat(
            [w[:, :at], w.new_zeros(w.shape[0], grow), w[:, at:]], 1)
    e = state["seat_emb"]
    state["seat_emb"] = torch.cat([e, e.new_zeros(grow, *e.shape[1:])])
    for head in ("value_head.2", "total_head"):  # per-seat outputs; absent seats are masked
        if head + ".weight" in state:
            for part in ("weight", "bias"):
                t = state[f"{head}.{part}"]
                state[f"{head}.{part}"] = torch.cat([t, t.new_zeros(grow, *t.shape[1:])])
    return state


def _fits(built_for: dict, now: dict) -> bool:
    """A stamped layout loads if it is this code's, or this code's with fewer seats."""
    if built_for == now:
        return True
    s = built_for.get("max_seats", now["max_seats"])
    seats_only = {**built_for, "max_seats": now["max_seats"],
                  "global_dim": built_for.get("global_dim", 0) + 3 * (now["max_seats"] - s),
                  "n_actions": built_for.get("n_actions", 0) + (now["max_seats"] - s)
                  * now["max_slots"]}
    return s < now["max_seats"] and seats_only == now


def load_state(model: CambioNet, state: dict) -> None:
    """``load_state_dict`` through ``fit_seats``: older (fewer-seat) checkpoints load too."""
    model.load_state_dict(fit_seats(state, model.cfg))


def load(path, map_location="cpu") -> tuple[CambioNet, dict]:
    ckpt = torch.load(path, map_location=map_location, weights_only=False)
    from cambio.stamp import observation

    built_for = (ckpt.get("stamp") or {}).get("observation")
    if built_for and not _fits(built_for, observation()):
        raise ValueError(f"{path} was built for observation layout {built_for}, the code now "
                         f"has {observation()}: retrain, or check out commit "
                         f"{ckpt['stamp']['commit']}")
    # saved before skip_empty existed: every slot of a present seat attended; before king_pointer,
    # the belief heads or the move history: without them
    old = {"skip_empty": False, "king_pointer": False, "belief": False, "history": False,
           "privileged": False, "card_probs": False}
    model = CambioNet(NetConfig(**{**old, **ckpt["config"]}))
    try:
        load_state(model, ckpt["state"])
    except RuntimeError as e:  # unstamped checkpoints from before the layout changed
        raise ValueError(f"{path} does not fit this code's network (saved before an encoding "
                         f"change; see docs/experiments.md for the commit): {e}") from None
    model.eval()
    return model, ckpt
