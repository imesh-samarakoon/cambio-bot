"""A network as an agent; optionally records every decision it makes, for training.

With a ``critic`` (a privileged net, ROADMAP 3.20) the recorded value, the baseline every
advantage is measured from, is the critic's estimate from the true game, not the network's own:
training only; the critic never chooses an action.

With ``annotate=True`` it also keeps, for its last batch, what it was thinking: the actions it
weighed most (with probabilities) and its estimate of each seat's chance to win. Saved sample
games carry these, so a review shows how sure the model was and what else it considered.
"""

from __future__ import annotations

import numpy as np
import torch

from cambio.agents.base import Agent
from cambio.env.encode import encode_batch, truth
from cambio.game import Game
from cambio.game import actions as A
from cambio.game.engine import N_PHASES, Phase, View
from cambio.nn.model import CambioNet

N_KINDS = N_PHASES + 1   # every phase, and a slam window where it knows a match (ROADMAP 3.21b)


def decision_kind(g: Game, p: int) -> int:
    """The kind of decision seat ``p`` faces in ``g``, from what it knows: its phase, except that a
    slam window where its memory holds a card it may slam (a match) is a kind of its own,
    ``N_PHASES``: the rare window where slamming is usually right."""
    if g.phase == Phase.SNAP:
        legal = set(g.legal_actions())
        for (o, s), c in g.mem[p].items():
            if (g.rules.snap_key(c) == g.snap_key
                    and A.slot_action((o - p) % g.n, s) in legal):
                return N_PHASES
    return int(g.phase)


class NeuralAgent(Agent):
    def __init__(
        self, model: CambioNet, values, greedy: bool = False, record: bool = False,
        discard_counts: bool = True, name: str = "neural", seed: int | None = None,
        annotate: bool = False, targets: bool = False, critic: CambioNet | None = None,
        kinds: bool = False,
    ):
        self.model = model
        self.values = values
        self.greedy = greedy
        self.discard_counts = discard_counts
        self.name = name
        self.gen = torch.Generator().manual_seed(seed if seed is not None else 0)
        self.buffer: list[dict] | None = [] if record else None
        self.annotate = annotate
        self.last_info: list[dict] = []
        self.targets = targets  # record the belief heads' targets too (needs the games: bind)
        self.critic = critic
        self.kinds = kinds  # record each decision's kind (decision_kind; needs the games: bind)
        self.games = None

    def bind(self, games) -> None:
        self.games = games

    @property
    def history(self) -> bool:
        """Does this network read the public move history (its views must carry it)?"""
        return getattr(self.model.cfg, "history", False)

    def encode(self, views: list[View]):
        """The views as this network's input arrays (with the move history if it reads it)."""
        return encode_batch(views, self.values, self.discard_counts, history=self.history)

    @torch.no_grad()
    def act_batch(self, views: list[View], ctx) -> list[int]:
        slots, glob, mask, n = self.encode(views)
        inputs = [torch.from_numpy(x) for x in (slots, glob, mask, n)]
        logits, vlogits = self.model(*inputs)
        if self.greedy:
            acts = logits.argmax(-1)
        else:
            acts = torch.multinomial(torch.softmax(logits, -1), 1, generator=self.gen).squeeze(-1)
        if self.annotate:
            probs = torch.softmax(logits, -1)
            wins = torch.softmax(vlogits, -1)
            self.last_info = []
            for i, v in enumerate(views):
                top = torch.topk(probs[i], k=min(3, len(v.legal)))
                self.last_info.append({
                    "chosen_p": round(probs[i, acts[i]].item(), 3),
                    "top": [[int(a), round(p, 3)] for p, a in
                            zip(top.values.tolist(), top.indices.tolist(), strict=True)],
                    "win": [round(x, 3) for x in wins[i, : v.n_players].tolist()],
                })
        if self.buffer is not None:
            logp = torch.log_softmax(logits, -1).gather(1, acts.unsqueeze(1)).squeeze(1)
            value = torch.softmax(vlogits, -1)[:, 0]
            rec = {
                "slots": slots, "glob": glob, "mask": mask, "n": n,
                "action": acts.numpy(), "logp": logp.numpy(), "value": value.numpy(),
                "ctx": np.asarray(ctx, dtype=np.int64),
            }
            if self.targets or self.critic is not None:
                if self.games is None:
                    raise RuntimeError("the true game's targets need the games: play through "
                                       "the runner")
                t = [truth(self.games[gi], seat, self.values) for gi, seat in ctx]
                rec["cards"] = np.stack([c for c, _ in t])
                rec["totals"] = np.stack([x for _, x in t])
            if self.kinds:
                if self.games is None:
                    raise RuntimeError("decision kinds need the games: play through the runner")
                rec["kind"] = np.asarray([decision_kind(self.games[gi], seat) for gi, seat in ctx],
                                         dtype=np.int64)
            if self.critic is not None:
                _, cv = self.critic(*inputs, true_cards=torch.from_numpy(rec["cards"]))
                rec["value"] = torch.softmax(cv, -1)[:, 0].numpy()
            self.buffer.append(rec)
        return acts.tolist()
