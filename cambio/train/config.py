"""Training run configuration: one YAML file per experiment in configs/train/."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path

import yaml

from cambio.game.actions import TABLE_SIZES
from cambio.nn.model import NetConfig


@dataclass
class TrainConfig:
    name: str = "run"
    seed: int = 0
    # the game
    rules: str = "standard"
    rules_overrides: dict = field(default_factory=dict)
    players: list[int] = field(default_factory=lambda: list(TABLE_SIZES))  # sampled per game
    # table-size curriculum (curriculum.py): 0 samples sizes uniformly; s in (0, 1] gives a share s
    # of games to sizes by how far each is behind the best one (in-training eval, smoothed by
    # curriculum_ema per evaluation), the rest uniformly
    size_curriculum: float = 0.0
    curriculum_ema: float = 0.3
    memory: list[int | None] = field(default_factory=lambda: [None])  # sampled per seat
    discard_counts: bool = True  # may agents see the discard pile's contents?
    # the network
    net: NetConfig = field(default_factory=NetConfig)
    # rollouts
    iterations: int = 500
    games_per_iter: int = 384
    workers: int = 6
    overlap: bool = True  # workers play the next batch while the learner updates
    # PPO
    lr: float = 3e-4
    epochs: int = 3
    minibatch: int = 4096
    # rows per forward/backward pass within a minibatch (0: the whole minibatch at once): the
    # gradient is summed over the pieces before one optimizer step, the same step in less memory
    micro_batch: int = 0
    clip: float = 0.2
    entropy: float = 0.01
    # schedules: None keeps lr / entropy constant; a value decays it linearly to that value
    # by the run's last iteration (``scheduled``)
    lr_final: float | None = None
    entropy_final: float | None = None
    value_coef: float = 0.5
    # the baseline advantages are measured from (ROADMAP 3.20): shared, the network's own value
    # head (it sees what the player sees); privileged, a critic of its own (the policy's shape,
    # its own optimizer) that also reads every true card. Training only: never played or saved
    # into play; the network's own value head still trains, so its loss stays comparable
    critic: str = "shared"
    # belief heads (net.belief, ROADMAP 3.10): the loss weight of predicting every hidden card's
    # class (cross-entropy, cards the player does not know) and every seat's total (squared error
    # on total / 10)
    belief_coef: float = 0.5
    # what a game pays each seat (rollout.outcome), as shares of 1: win (win share), rank
    # (Borda: seats beaten, ties half), margin (softmax of -score / margin_temp)
    reward: str = "win"
    margin_temp: float = 5.0
    # shaped rewards (ROADMAP 3.21a), potential-based (Ng et al. 1999) so the best play is
    # unchanged: potential = -shaping x the seat's true hand total (0 at the game's end), so each
    # decision is credited with shaping x how much its seat's total fell by its next decision
    # (training only: the total includes cards it does not know). 0 = off; 0.05 is about the
    # margin reward's slope per point at 1v1 parity (1 / (4 x margin_temp))
    shaping: float = 0.0
    # potential: as above (the best play unchanged; under GAE a biased baseline, ROADMAP 3.21a's
    # result). fall: each decision earns shaping x its seat's fall in true total by its next
    # decision, the last one up to the game's end: credit at once for lowering the total, and a
    # changed objective (a low final total counts beside the result; the user's call, 2026-12-26)
    shaping_kind: str = "potential"
    # the fraction of the run after which shaping stops (1: all of it); e.g. 0.5 credits slams at
    # once for the first half, then trains on the real objective alone
    shaping_until: float = 1.0
    # weights by decision kind (ROADMAP 3.21b): each decision's policy loss weighted by
    # (its kind's share of the batch) ** -kind_weight, normalised to mean 1 and capped at
    # kind_weight_max, so the rare kinds are not drowned by common ones. A kind is the phase, and
    # a slam window where the player knows a match is a kind of its own (agents.neural.
    # decision_kind: only what it knows). Per-state weights: the best play is unchanged.
    # 0 = off; 1 = inverse frequency
    kind_weight: float = 0.0
    kind_weight_max: float = 10.0
    gae_lambda: float = 0.95
    max_grad_norm: float = 1.0
    # decoupled PPO: clip around the weights at the update's start, reweight the advantage by
    # pi_prox / pi_behav (truncated); matters with overlap, where the games are one update old
    decoupled: bool = True
    max_is_weight: float = 1.0
    # league: past snapshots as opponents
    snapshot_every: int = 10
    pool_size: int = 20
    league_frac: float = 0.25  # share of games where one learner seat faces a snapshot field
    # prioritized fictitious self-play (league.py): pick a snapshot with weight (1 - x) ** pfsp,
    # x the learner's head-to-head chance against it; 0 = uniform over the pool
    pfsp: float = 0.0
    # an exploiter: a second network trained only against the learner, on exploiter_frac x
    # games_per_iter extra games per iteration; every exploiter_every iterations it joins the
    # pool and restarts from the learner's weights. 0 = none
    exploiter_frac: float = 0.0
    exploiter_every: int = 50
    # a fixed opponent instead of the league (an agent spec: careful, runs/x/latest.pt): every
    # game is one learner seat against a field of it, and no snapshots are kept. With
    # eval_opponent the same, the run is a best response to it (cambio exploit, ROADMAP 3.4)
    train_vs: str | None = None
    # evaluation
    eval_every: int = 10
    eval_games: int = 120  # per table size
    eval_opponent: str = "careful"  # the field it is scored against (metrics: vs_<name>_rel_*)
    # sample games for review (cambio review runs/<name>): one at each of this many evenly
    # spaced generations (iterations); with sample_same_deal every one replays the same deal
    sample_games: int = 10
    sample_same_deal: bool = False
    device: str = "auto"  # auto: mps if available, else cuda, else cpu
    # the learner's arithmetic (ROADMAP Phase 2, speed at scale); the workers always play in
    # float32. precision: fp32 | fp16 | bf16, autocast in the update (fp16 with a loss scaler);
    # compile: torch.compile the learner's trunk (in place: checkpoints are unchanged);
    # trunk_rows: the learner's trunk runs on at most this many rows at a time (0: the whole
    # minibatch at once), sorted by length: the same function, much faster on MPS
    precision: str = "fp32"
    compile: bool = False
    trunk_rows: int = 1024
    out_dir: str = "runs"

    @property
    def out(self) -> Path:
        return Path(self.out_dir) / self.name

    def scheduled(self, done: float) -> dict:
        """lr, entropy coefficient and shaping a fraction ``done`` (0..1) through the run."""
        def lin(a: float, b: float | None) -> float:
            return a if b is None else a + (b - a) * min(max(done, 0.0), 1.0)
        return {"lr": lin(self.lr, self.lr_final), "entropy": lin(self.entropy, self.entropy_final),
                "shaping": self.shaping if done < self.shaping_until or self.shaping_until >= 1
                else 0.0}

    def as_dict(self) -> dict:
        return asdict(self)

    def critic_net(self) -> NetConfig:
        """A privileged critic's network: the policy's trunk shape and inputs, plus the true cards;
        no belief heads or king pointer (only its value head is read)."""
        return replace(self.net, belief=False, king_pointer=False, privileged=True)


PRECISIONS = ("fp32", "fp16", "bf16")
CRITICS = ("shared", "privileged")
SHAPING = ("potential", "fall")


def load_config(path: str | Path | None = None, **overrides) -> TrainConfig:
    raw = yaml.safe_load(Path(path).read_text()) if path else {}
    raw = {**(raw or {}), **overrides}
    known = {f.name for f in fields(TrainConfig)}
    unknown = set(raw) - known
    if unknown:
        raise ValueError(f"unknown config key(s): {sorted(unknown)}")
    if "net" in raw and isinstance(raw["net"], dict):
        raw["net"] = NetConfig(**raw["net"])
    cfg = TrainConfig(**raw)
    if cfg.reward not in ("win", "rank", "margin"):
        raise ValueError(f"unknown reward {cfg.reward!r}: win | rank | margin")
    if cfg.precision not in PRECISIONS:
        raise ValueError(f"unknown precision {cfg.precision!r}: {' | '.join(PRECISIONS)}")
    if cfg.critic not in CRITICS:
        raise ValueError(f"unknown critic {cfg.critic!r}: {' | '.join(CRITICS)}")
    if cfg.critic == "privileged" and cfg.precision == "fp16":
        raise ValueError("a privileged critic trains in fp32 or bf16 (no loss scaler of its own)")
    if cfg.kind_weight < 0 or cfg.kind_weight_max < 1:
        raise ValueError("kind_weight must be 0 (off) or more, kind_weight_max 1 or more")
    if cfg.shaping_kind not in SHAPING:
        raise ValueError(f"unknown shaping_kind {cfg.shaping_kind!r}: {' | '.join(SHAPING)}")
    if cfg.shaping < 0:
        raise ValueError(f"shaping must be 0 (off) or more, not {cfg.shaping}")
    if cfg.micro_batch < 0:
        raise ValueError(f"micro_batch must be 0 (all) or more, not {cfg.micro_batch}")
    if cfg.trunk_rows < 0:
        raise ValueError(f"trunk_rows must be 0 (all) or more, not {cfg.trunk_rows}")
    return cfg
