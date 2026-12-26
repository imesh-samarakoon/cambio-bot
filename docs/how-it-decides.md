# How a decision is computed: a transformer walkthrough

The companion to [how-it-works.md](how-it-works.md). That one explains the player without the
machinery; this one opens the machinery, one decision at a time, for a reader who knows what a
transformer is (tokens, embeddings, attention, softmax) and wants to understand it better by
watching one solve a problem that is not language.

Sections: [the problem](#1-the-problem-as-a-transformer-sees-it) ·
[one forward pass](#2-one-forward-pass-stage-by-stage) ·
[a real turn](#3-a-real-turn-decision-by-decision) ·
[testing what it uses](#4-testing-what-the-network-actually-uses) ·
[learning](#5-how-the-weights-got-that-way) ·
[why a transformer](#6-why-a-transformer-for-this-and-what-it-does-not-do) ·
[try it](#7-try-it-yourself)

**About the numbers.** Sections 3-5 are traced from a real network: `configs/train/base.yml`
stopped at iteration 160 of 500 (code at `424d671`), about level with the careful player in its
in-training eval (1.01, on only 120 games). It is small and half-trained, which makes its habits
and its mistakes easy to see. Its weights are not in the repository, and your own run will give
different numbers.

## 1. The problem as a transformer sees it

A game of Cambio is a chain of small decisions: draw or call; keep or throw; which card; swap or
not; slam or pass. The network handles **one decision at a time**: it gets what the deciding
player may know right now and returns a probability for each legal action.

| | a language model | this network |
|---|---|---|
| a token is | a piece of a word | a **card position** on the table, plus one **summary** token |
| sequence length | thousands or more | 49 at most; about 14 in a typical 4-player decision |
| order | essential (positional encoding) | only "whose card, which slot" |
| mask | causal: look left only | none: every token sees every token |
| output | the next token | an action: a fixed move, or **which card** |
| memory of the past | the context window | none; the past is written into the current tokens |
| size | billions of weights | 84,386 weights: 64 wide, 2 layers, 4 heads |

The second row matters most. There is no sentence here. The input is a **set of objects** with
relations between them: "this card is the same rank as the one on the pile", "that card is lower
than mine". Attention is an operation on sets that computes relations between their members, so
the fit is close.

## 2. One forward pass, stage by stage

```
Game ── view(p) ──> what p may know
     ── encode  ──> slots [48 x 71]   one row per card position
                    glob  [84]        the summary sheet
                    mask  [54]        which actions are legal
     ── embed   ──> x [T x 64]        T = 1 + the number of cards on the table
     ── layer 1 ──> x [T x 64]        attention, then a small MLP
     ── layer 2 ──> x [T x 64]
     ── heads   ──> 6 logits from the summary token, 1 logit from each card token
     ── mask, softmax, sample ──> one action ──> Game.step
```

(Code: `env/encode.py`, `nn/model.py`, `agents/neural.py`.)

### 2.1 Encoding: hand-built features, not a vocabulary

A language model looks each token up in a table. Here each token is a vector of features built
from the game. A card token has 71:

| columns | what |
|---|---|
| 0-1 | a card is here; this seat is at the table |
| 2-17 | one-hot card class: joker, A..Q, black king, red king, **unknown** |
| 18 | its value / 10, if known |
| 19-22 | marks: locked hand; my card picked for a switch or king; deciding whether to keep it; the card a king just showed |
| 23-70 | public move history: its owner's last 3 turns, slams, how long the card has been there and how it arrived, who has looked at it |

The summary sheet has 84: the kind of decision, the table size, the held card, the top of the
discard pile, a count of each class already discarded, the deck size, who called, and so on.

Two design choices to notice:

- **Seats are relative.** Seat 0 is always the player deciding, seat 1 the next one clockwise.
  One set of weights then plays every chair, and never has to learn that "seat 2 as me" and
  "seat 3 as me" are the same situation.
- **Some work is done before the network.** The discard counts arrive already counted. Counting
  by attention is possible, but it would spend capacity on something a few lines of Python do
  exactly. Deciding what to compute in the encoder and what to leave to learning is a large part
  of applying a transformer to a new problem.

### 2.2 Embedding: and where "position" comes from

Two different linear layers bring the two kinds of input to the same width, so they can attend to
each other:

```
summary token  = glob_in(glob)                              84 -> 64
card token i   = slot_in(slots[i]) + seat_emb + slot_emb    71 -> 64
```

`slot_in` is **one set of weights used for every card position**. Whatever it learns about "a
known 9" applies to all 48 places a known 9 can be.

`seat_emb` (6 vectors) plus `slot_emb` (8 vectors) play the role of positional encoding. They are
needed because attention has no idea of order: shuffle the tokens and the outputs are shuffled the
same way, with the same values. Without these vectors, "my unknown card" and "the left player's
unknown card" would be indistinguishable to it.

Empty positions are then dropped, so the trunk runs on `T` tokens, not 49 (`skip_empty`). In a
language model you pad to a length and mask; here the mask also removes objects that do not exist,
and the same network takes 2 to 6 players and hands that grow with penalty cards.

### 2.3 Attention

Each layer first computes, from every token, three vectors:

- a **query**: what am I looking for?
- a **key**: what do I offer to others looking?
- a **value**: what do I hand over if you pick me?

Token `i` scores every token `j` by `query_i · key_j / √d_head`, turns its scores into weights
that sum to 1 (softmax), and takes the weighted average of the values:

```
weights_i = softmax( q_i · k_j / √16  for every j )
out_i     = Σ_j weights_ij · v_j
```

With 4 heads, the 64 numbers split into 4 groups of 16, and each group does this on its own, so a
token can ask four different questions at once. The results are concatenated and mixed by one more
linear layer.

Here is a real one: the summary token at a king's swap (section 3), layer 1, head 2, on a table
of 6 cards. `me2` is "my card in slot 2"; `L`, `across` and `R` are the other three players.

| | summary | me2 | L1 | across0 | across1 | across3 | R2 |
|---|---|---|---|---|---|---|---|
| score `q·k/4` | -0.53 | 0.91 | -0.20 | 0.26 | 0.70 | -0.17 | 0.04 |
| weight (softmax) | 0.06 | **0.27** | 0.09 | 0.14 | 0.22 | 0.09 | 0.11 |

So 27% of what this head hands the summary token comes from `me2`'s value vector. Nobody told it
to look there: the query and key matrices that produce these scores were learned.

Why this is a good tool here:

- **The connections depend on the content.** A fixed wiring (a plain MLP) has one weight from
  "slot 9" to "output". Attention can say "look at whichever card is marked as shown by the king,
  wherever it is".
- **The same weights work for any number of cards.** 7 tokens or 40, the matrices do not change.
- **It is cheap at this size.** 7 tokens make a 7 x 7 weight table per head.

### 2.4 The other half of a layer: the MLP, residuals and norms

Attention only moves information between tokens. Each token then processes what it gathered,
alone, through a small MLP (64 → 128 → ReLU → 64). Both steps **add** to the token instead of
replacing it, and normalise first ("pre-norm"):

```
x = x + attention(norm(x))     # gather from others
x = x + mlp(norm(x))           # think about it
```

The `x +` is the residual connection. A token keeps what it already knew and each layer writes
additions on top. That has a consequence for reading attention maps: information a token had at
the start does not need any attention weight to survive.

The second layer works on the output of the first, so it can combine things: in layer 1 a card
token can learn what is on top of the pile; in layer 2 other tokens can read "this card matches
the pile" from it. Two layers give two such steps.

### 2.5 The heads: reading out an action

After a final norm, the actions are scored in two ways:

- The **summary token** → a linear layer → 6 logits: draw, take discard, call, discard, pass,
  confirm.
- **Each card token** → the same linear layer for all → 1 logit: "pick me".

The second is a **pointer head**. The network does not have an output neuron meaning "slam my
slot 1"; it asks each card to score itself. What "pick" means (swap, look, slam, give, forget)
depends on the kind of decision, which the card token learns by attending to the summary token.

Then, as in any policy:

```
logits[illegal] = -1e9
probs  = softmax(logits)        # over all 54; illegal ones get 0
action = sample(probs)
```

The game, not the network, decides what is legal, so the network never has to learn the rules'
syntax, only what is wise. It samples rather than taking the maximum, in training and in
evaluation.

Two more readouts exist. A **value head** on the summary token gives each seat's chance of
winning (used in training). Two **belief heads** guess hidden cards (from card tokens) and hand
totals (from the summary); they are for training only and are not computed during play.

## 3. A real turn, decision by decision

Game seed 0, turn 26. You are the player deciding. What is really on the table (hidden cards
marked `?`):

| seat | cards | you know |
|---|---|---|
| **me** | 6♥ | 6♥ |
| left (`L`) | ?(joker) | nothing |
| across | ?(A♥), ?(K♥), 2♥ | the 2♥ |
| right (`R`) | ?(4♣) | nothing |

Seven tokens: the summary and six cards. The turn takes five forward passes of yours, with a full
re-encoding before each, because **the network keeps no state between them**. Whatever changed
(a card seen, a new phase) is visible only because it is now in the input. `V` is the value
head's estimate of your share of the game.

**Decision 1: start of turn.** Phase "turn start".

| draw | call Cambio |
|---|---|
| **0.998** | 0.002 |

`V` = 0.316. You draw a black king.

**Decision 2: holding it.** The summary token now says phase "hold", held card "black king".

| discard (use the power) | swap it into `me2` |
|---|---|
| **0.999** | 0.001 |

`V` = 0.285.

**Decision 3: king, look at one of yours.** You have one card, so the choice is `me2` (0.999) or
pass (0.001). You already know it is a 6, but looking is how you name the card you might give
away. The game records the choice and **marks** that token (column 20). `V` = 0.332.

**Decision 4: king, look at an opponent's.** Now five card tokens compete through the pointer
head:

| `R2` | `L1` | `across3` | `across0` | `across1` | pass |
|---|---|---|---|---|---|
| 0.683 | **0.199** | 0.053 | 0.045 | 0.014 | 0.006 |

The sample came up `L1`, the 1-in-5 choice. Note that `across3`, the 2 you already know, gets only
0.053: looking at it again would teach nothing. `V` = 0.322.

**Decision 5: swap or keep?** The game showed you `L1`: a joker, worth 0. Only the inputs tell
the network so. The two tokens that matter now read, decoded:

| | `me2` | `L1` |
|---|---|---|
| card | 6, value 0.6 | joker, value 0 |
| mark | picked for the king | shown by the king |
| history | kept from a draw; only I have looked | moved here by a power; me and the player across have looked |

| confirm (swap) | pass |
|---|---|
| **0.999** | 0.001 |

`V` = 0.308. You give away a 6 and take a joker.

**Then someone else's turn to think.** The black king hits the pile, which opens a slam window.
The player across from you remembers holding a king, so the engine asks them. It is the same
network with the same weights, but the view is rebuilt from **their** seat: they are now seat 0.

| pass | slam their 2♥ | slam their A♥ | slam their K♥ |
|---|---|---|---|
| **0.614** | 0.289 | 0.095 | 0.002 |

Slams go by rank, so their red king *is* a legal, correct slam, and the other two are mistakes
that cost a penalty card. The network all but refuses the correct one. A red king is worth -1, so
keeping it is wise; the 0.29 on a wrong slam is an immature habit.

**The end.** You later call Cambio. Three players finish on 0 and one on 10.

## 4. Testing what the network actually uses

Decision 5 looks like a smart play: a joker for a 6. Before believing it, change the input and
run it again. Editing only what the king showed (your card stays a 6):

| shown card | joker | A | 3 | 7 | 9 | Q | black king |
|---|---|---|---|---|---|---|---|
| P(swap) | 0.999 | 0.999 | 0.999 | 0.998 | 0.997 | 0.997 | 0.997 |

**It swaps whatever it sees.** It would give up a 6 for a black king just as readily. The "smart
play" was a habit, "confirm at a king", that happened to be right. (Swapping is usually right:
you chose which of your cards to offer. This is a known weakness of these networks; see the king
diagnostic in [experiments.md](experiments.md).)

Now the same test on the slam. Change their red king into a black one, which has the same rank
and is worth 10:

| their king is | red (-1) | black (10) |
|---|---|---|
| P(slam it) | 0.002 | **0.997** |

Here the card's identity flips the decision completely: shed a 10, keep a -1. Nobody wrote that
rule.

That slam also shows **why attention is needed**, not just convenient. The pointer head scores a
card from that card's token alone, and the card on top of the pile is only in the summary token.
So a card can only learn that it matches the pile by attending to the summary. Block just that
(card tokens may not look at the summary; everything else unchanged) and the black king's slam
drops from 0.997 to 0.149. (The network never trained with that block, so read the drop as "it
depends on this path", not as what a network built without it would do.)

Two lessons that carry to any transformer:

- **One good output is not evidence of understanding.** Vary the input and watch the output.
- **Attention weights are not explanations.** At decision 5, after layer 2, the summary token
  puts 0.57 of its attention (mean of 4 heads) on itself, 0.07 on `me2` and 0.04 on `L1`. From
  the map alone you cannot tell whether the two cards were weighed: the residual keeps what was
  gathered earlier, values can carry a lot on a small weight, and, as the test showed, the answer
  did not depend on the joker anyway. Intervene; do not only look.

## 5. How the weights got that way

Every number above came from self-play. One iteration: play 768 games with the current weights
(tens of thousands of decisions), then update on them.

**The reward** comes once, at the end: each seat's share of 1, higher for lower hands
(`reward: margin`, a softmax of `-score / 5`). Scores of 10, 0, 0, 0 give shares of 0.043 and
three times 0.319. You got 0.319.

**The value head** turns that one late number into feedback for each decision. Did things look
better at your next decision than at this one?

| decision | `V` here | `V` at your next | difference | advantage (GAE, λ 0.95) |
|---|---|---|---|---|
| draw | 0.316 | 0.285 | -0.031 | 0.000 |
| throw the king | 0.285 | 0.332 | +0.047 | +0.032 |
| look at `me2` | 0.332 | 0.322 | -0.010 | -0.016 |
| look at `L1` | 0.322 | 0.308 | -0.014 | -0.006 |
| swap | 0.308 | 0.267 (turn 30) | -0.041 | +0.009 |

The advantage blends this difference with the later ones, so a decision is credited for what
follows it. These are tiny and noisy: the value head thought slightly *less* of your position
after you gained a joker for a 6. That noise is why it takes millions of decisions.

**One loss, one set of weights.** For a minibatch of 4,096 decisions from many games:

```
policy loss   make actions with positive advantage more likely (PPO: in clipped, small steps)
value loss    cross-entropy between the predicted win chances and the final shares   x 0.5
belief loss   cross-entropy on each hidden card + squared error on each total        x 0.5
entropy       a bonus for not becoming certain too early                             x 0.01
```

The gradient runs back through the heads, both layers and the query, key and value matrices. That
is how "a card token should look at the summary during a slam" was learned: no one labelled
attention; weights that led to better outcomes and better predictions were kept.

The belief loss is worth thinking about. The policy signal is about one noisy number per game.
"What is this hidden card?" has a definite answer for every hidden card at every decision. Both
train the same trunk, so the second gives the attention layers far more to learn from. Measured
so far: it does teach the beliefs, but has not yet made a small network win more.

**Where 84,386 weights are.** The two transformer layers hold 66,944 (79%), the two input layers
about 10,000, and all the heads and position vectors the rest. The pointer head, which scores 48
of the 54 actions, is 65 weights.

## 6. Why a transformer for this, and what it does not do

| what the game needs | what provides it |
|---|---|
| a varying number of cards and players | attention takes any number of tokens |
| what is learned about one card applies to every card | shared weights: `slot_in`, the layers, the pointer head |
| relations: matches the pile, lower than mine | attention compares tokens by content |
| "which card?" as the answer | a pointer head on the card tokens |
| twelve kinds of decision | one network; the phase is an input |

For contrast, a plain MLP on the flattened input would take 48 x 71 + 84 = 3,492 numbers. Its
first layer alone, at width 64, would be 223,000 weights, more than this whole network, and it
would have to learn "a known 9" separately in each of 48 places.

Now the limits, which are as instructive:

- **This is an argument, not a measurement.** The repository has not trained an MLP or another
  set model as a baseline, so "a transformer is better here" is untested.
- **It does not remember.** There is no recurrence, on purpose: memory is the game's explicit,
  optionally capped list of known cards, so a 5-card limit truly limits the player.
- **It does not look ahead.** One pass gives one decision. Looking ahead is a separate search
  agent (`agents/search.py`).
- **It is not the bottleneck everywhere.** At the king's swap, probes found the card tokens hold
  "which is lower" 92-97% of the time and the summary token 69-88%, on longer-trained networks.
  Letting the card tokens score the swap directly did not reliably fix it. The information was
  there; the learning signal to act on it was weak. A bigger or cleverer architecture does not
  by itself solve that.
- **Whether bigger helps is open.** The sweep over widths 64, 128 and 256 (ROADMAP 3.7) is the
  test.

## 7. Try it yourself

```bash
make setup
```

```bash
.venv/bin/cambio train --config configs/train/base.yml --name learn
```

```bash
.venv/bin/cambio review runs/learn
```

`review` shows each decision with the moves the network weighed. Training runs 500 iterations and
can be stopped early; checkpoints are saved every 10.

To see inside, run the forward pass by hand. This gives the same probabilities as `CambioNet` and
also returns every layer's attention (save it as `look.py`, run
`.venv/bin/python look.py runs/learn/latest.pt`):

```python
import sys
import torch
import torch.nn.functional as F
from cambio.env.encode import encode_batch
from cambio.game import Game, load_rules
from cambio.nn.model import load

model, _ = load(sys.argv[1])
rules = load_rules("standard")
game = Game(rules, 4, seed=0)
game.step(0)                          # draw, so there is a choice: keep or throw?
view = game.view(0, history=True)
slots, glob, mask, _ = (torch.from_numpy(x) for x in
                        encode_batch([view], rules.values, history=True))

with torch.no_grad():
    keep = (slots[0][:, [0, 20, 21, 22]].amax(-1) > 0).nonzero()[:, 0]   # positions with a card
    pos = (model.seat_emb + model.slot_emb).reshape(48, -1)
    x = torch.cat([model.glob_in(glob), model.slot_in(slots[0, keep]) + pos[keep]])[None]
    for n, layer in enumerate(model.trunk.layers, 1):
        y = layer.norm1(x)
        out, weights = layer.self_attn(y, y, y, average_attn_weights=False)
        x = x + out
        x = x + layer.linear2(F.relu(layer.linear1(layer.norm2(x))))
        print(f"layer {n}, what the summary token attends to, per head:")
        print(weights[0, :, 0].numpy().round(2))
    h = model.norm(x)[0]
    logits = torch.full((54,), -1e9)
    logits[:6] = model.fixed_head(h[0])
    logits[6 + keep] = model.slot_head(h[1:])[:, 0]
    logits[~mask[0]] = -1e9
    print("legal moves:", view.legal, torch.softmax(logits, -1)[list(view.legal)].numpy().round(3))
```

Experiments that will teach you something, roughly from quickest to longest:

1. **Edit a view** with `dataclasses.replace(view, memory=...)`, as in section 4, and find which
   decisions really depend on which cards.
2. **Block attention** by passing `attn_mask` to `self_attn` (`True` = may not look), and see
   which decisions break.
3. **Train with `layers: 1`.** What can one round of attention not do?
4. **Train with `heads: 1`**, then `heads: 8`.
5. **Train with `belief: false`** and compare how fast each learns.

For 3-5, copy `configs/train/base.yml`, change `net`, and compare with `cambio eval` on the same
seeds; one seed each can mislead ([experiments.md](experiments.md) shows how much they differ).
