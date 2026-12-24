"""A network as an agent; optionally records every decision it makes, for training."""

from __future__ import annotations

import numpy as np
import torch

from cambio.agents.base import Agent
from cambio.env.encode import encode_batch
from cambio.game.engine import View
from cambio.nn.model import CambioNet


class NeuralAgent(Agent):
    def __init__(
        self, model: CambioNet, values, greedy: bool = False, record: bool = False,
        discard_counts: bool = True, name: str = "neural", seed: int | None = None,
    ):
        self.model = model
        self.values = values
        self.greedy = greedy
        self.discard_counts = discard_counts
        self.name = name
        self.gen = torch.Generator().manual_seed(seed if seed is not None else 0)
        self.buffer: list[dict] | None = [] if record else None

    @torch.no_grad()
    def act_batch(self, views: list[View], ctx) -> list[int]:
        slots, glob, mask, n = encode_batch(views, self.values, self.discard_counts)
        t = [torch.from_numpy(x) for x in (slots, glob, mask, n)]
        logits, vlogits = self.model(*t)
        if self.greedy:
            acts = logits.argmax(-1)
        else:
            acts = torch.multinomial(torch.softmax(logits, -1), 1, generator=self.gen).squeeze(-1)
        if self.buffer is not None:
            logp = torch.log_softmax(logits, -1).gather(1, acts.unsqueeze(1)).squeeze(1)
            value = torch.softmax(vlogits, -1)[:, 0]
            self.buffer.append({
                "slots": slots, "glob": glob, "mask": mask, "n": n,
                "action": acts.numpy(), "logp": logp.numpy(), "value": value.numpy(),
                "ctx": np.asarray(ctx, dtype=np.int64),
            })
        return acts.tolist()
