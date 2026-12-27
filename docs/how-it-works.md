# How cambio-bot works, in plain words

This is the non-technical tour: what the computer players are, what they can see, what they can
do, how they choose, and how they get better. For the exact rules see [rules.md](rules.md); for
results see [experiments.md](experiments.md); for the plan see [../ROADMAP.md](../ROADMAP.md).

## The big picture

We teach a computer to play Cambio the way a person learns a card game with no coach: it plays
millions of games against copies of itself and keeps whatever habits led to winning. Nobody
writes it a strategy. It starts out playing at random, and over a few hundred rounds of practice
it discovers things like "learn your own cards early", "slam whenever you can" and "call Cambio
when you are confident you are lowest".

The player is a small **neural network**: a big table of numbers (about 80,000 of them) that
turns "what I can see right now" into "how much I like each move". Practice nudges those numbers.

One network plays both seats of a 1v1 game (for now: the game and the network handle 2
to 6, but practising one table size keeps what it must learn simple), with perfect memory or with
a limit on how many cards it can remember.

## The game in thirty seconds

Everyone has four face-down cards and wants the **lowest total**. You peek at two of your own at
the start. On your turn you draw a card and either swap it for one of yours (the old one goes
face up on the discard pile) or throw it away, using its power if it has one: 7/8 look at one of
your cards, 9/10 look at an opponent's, J/Q blindly swap one of yours with an opponent's, and a
black king lets you look at one of yours and one of theirs and then decide whether to swap them.
Whenever a card hits the pile, anyone who remembers a card of the same rank can **slam** it to get
rid of it (a wrong slam costs a penalty card). Instead of a turn you can **call Cambio**: everyone
else gets one more turn, then the lowest total wins. Full details, and every judgment call we
made where the rules were unclear, are in [rules.md](rules.md).

## The players

| player | what it is |
|---|---|
| **random** | picks any legal move. A floor. |
| **heuristic** | a short list of simple rules: keep low cards, replace known high ones, use powers to learn its own cards, slam what it remembers, call Cambio when it thinks its total is 6 or less. The first yardstick. |
| **careful** | a thoughtful human's strategy written out: it counts cards, estimates each opponent's total, learns its own hand fast, slams whenever it can, and only takes a king's swap when the card it saw is lower. The strong yardstick. |
| **the network** | the learned player this project is about. |
| **search** | the network, but at a king's swap it imagines a few possible futures before choosing (an optional extra at play time). |
| **cheat** | careful (or a network) shown every card in every hand. Not a fair player: it tells us roughly how much perfect information is worth, an upper bound for the fair players. |

## What a network sees when it decides

Everything a player is allowed to know, and nothing else. A test fails the build if any hidden
card could leak into what the network is shown.

The picture is built like a table spread out in front of it: **one tile per card position** on
the table (up to 6 players x 8 slots), plus **one summary sheet**.

**Each card tile says:**

- whether there is a card there, and whose it is (me, the player to my left, and so on: seats are
  always counted from the decider, so the same network can sit anywhere);
- **what the card is, if I know it** (which of the 15 kinds of card: joker, ace to queen, black
  king, red king), and its point value; or "unknown";
- whether it belongs to the player who called Cambio (when the rules lock that hand);
- marks for the move in progress: the card of mine I picked for a switch or a king, the opponent
  card a king just showed me, a card I am deciding whether to forget;
- **what the whole table has seen happen** (the public move history): each player's last six
  turns (drew and kept, or drew and threw, the value thrown, which power they used, whether a
  king swap happened), recent slams and missed slams, how long this card has been where it is
  and how it got there, and **who has looked at it** since it arrived (who knows it, never what
  it is). These are the cues a person reads to guess "that player kept the card they drew, it's
  probably low" or "they've been shedding cards, they're about to call".

**The summary sheet says:**

- what kind of decision this is (start of turn, holding a drawn card, using a power, a slam
  chance, ...);
- how many players are at the table, and how many cards each has;
- the card I am holding, if any; the top of the discard pile;
- **how many of each kind of card are already in the discard pile** (card counting);
- how big the deck still is, and how far the game has gone;
- who has called Cambio, if anyone; whether it is my turn;
- my memory limit, if I have one.

*How does the network make use of the history?* Nothing tells it what any of it means. It is
simply more information written on each card tile, so it flows through the same machinery as
everything else: it is folded into the tile's numbers, and through attention any tile, or the
summary sheet, can pick it up. Whether a cue gets used is decided by practice: if reading "that
card was kept from a draw two turns ago" leads to better decisions (or to better guesses of what
that card is, below), the numbers shift to read it, and if it never helps, it is ignored. Three
things limit how much is absorbed: room (how many numbers per tile and how many layers), feedback
(each cue is worth a little per game, in a game full of luck, so it takes many games to learn),
and the window (only the last three turns are written down).

**What it does not see:** any card it has not looked at, the order of the deck, or what other
players know about a card's value (only that they have looked at it). It also has no running memory of its own between moves: everything it remembers is
written on the tiles. That is on purpose: when we give a player a memory limit (say, only 5
cards), the game makes it choose which card to forget, and the network truly cannot remember more.

## What it can do

There is one fixed menu of 54 moves, the same at every moment:

- **6 plain moves:** draw from the deck, take the top discard (off in our house rules), call
  Cambio, throw away the held card, pass (skip a power, decline a slam, decline a king's swap),
  and confirm a king's swap;
- **48 "this card" moves**, one per card position on the table. What "this card" means depends on
  the moment: put my drawn card here, look at this card, switch this card, slam this card, give
  away this card after slamming an opponent's, forget this card.

At any moment most of the menu is illegal (you cannot slam when nothing was just discarded), and
the game hands the network a list of what is allowed. It only ever chooses among those.

A turn is a short chain of these decisions. For example, a black king is: throw the king away,
pick one of my cards to look at, pick an opponent's card to look at, then confirm or pass on the
swap. Slams happen out of turn, between other players' moves.

## How it chooses a move

The network is a **transformer**, the same kind of machinery behind modern language models, used
here on cards instead of words.

```mermaid
flowchart TB
    subgraph IN["What the player can see right now"]
        direction LR
        S["Summary sheet<br/>kind of decision, held card,<br/>discard counts, who called, ..."]
        C1["Card tile: my slot 0<br/>a 3, I know it"]
        C2["Card tile: my slot 1<br/>unknown"]
        C3["Card tile: left player's slot 2<br/>unknown; they kept it from a draw<br/>2 turns ago; only they have seen it"]
        CN["... one tile for every<br/>card on the table"]
    end
    IN --> E["Each tile becomes 64 numbers,<br/>plus where it sits: whose card, which slot"]
    E --> L1["Layer 1<br/>attention: every tile looks at every other tile, 4 threads at once,<br/>then each tile digests what it gathered on its own"]
    L1 --> L2["Layer 2<br/>the same again, on the updated tiles"]
    L2 --> OS["The summary sheet,<br/>now informed by the whole table"]
    L2 --> OC["Every card tile,<br/>now informed by the whole table"]
    OS --> M1["Scores for the plain moves<br/>draw, call Cambio, throw, pass, confirm"]
    OS --> W["Each player's chance of winning<br/>used while learning"]
    OC --> M2["A pick-me score on every card"]
    OC --> G["Guesses, practice only:<br/>each hidden card (from its tile),<br/>each player's total (from the sheet)"]
    OS --> G
    M1 --> P["Cross out the illegal moves,<br/>turn the scores into probabilities"]
    M2 --> P
    P --> A["The move"]
```

1. **Every tile becomes a list of numbers.** Each card position (and the summary sheet) is turned
   into 64 numbers that describe it. Empty positions are left out.
2. **The tiles look at each other.** In each **layer**, every tile asks "which other tiles matter
   to me right now?" and mixes in information from them. This is called **attention**. With 4
   **heads** per layer, a tile can follow four different threads at once, for example "the card I
   just saw", "my own hand", "the player most likely to call". After a layer, each tile's numbers
   describe not only itself but its place on the table: "an unknown card in the hand of a player
   who is probably low".
3. **Two layers** of this. More layers would let information travel further and combine more
   (a question we will test).
4. **Reading out the decision.** The summary sheet scores the six plain moves. For the 48 "this
   card" moves, **each card tile scores itself**: "how good would it be to pick me?". So the
   network chooses a card by pointing at it, where everything about that card is already
   gathered.
5. **From scores to a choice.** Illegal moves are crossed out; the rest of the scores become
   probabilities ("70% put it here, 25% throw it, 5% put it there"), and the move is drawn from
   them. While practising this keeps it trying things; a well-trained network is usually very
   sure.

**What attention looks like, on one decision.** A black king has shown the player one of its own
cards (a 9) and an opponent's (a 4), and it must decide whether to swap them. The decision is read
from the summary sheet, so the sheet has to pull in those two cards and weigh them against each
other; the rest of the table matters much less here. Nobody tells it which tiles to look at: how
strongly each tile attends to each other tile is itself learned, decision by decision.

```mermaid
flowchart LR
    K1["My card the king showed me:<br/>a 9"] ==>|strong| S["Summary sheet<br/>swap or keep?"]
    K2["Their card the king showed me:<br/>a 4"] ==>|strong| S
    K3["My other cards"] -.->|weak| S
    K4["Other players' cards"] -.->|weak| S
```

With only two layers and 64 numbers per tile, there is a limit to how much can be gathered into
one place. Our measurements found exactly that at the king's swap: the two card tiles knew
perfectly well which card was lower, but the summary sheet only partly did (see what we learned
from that below).

**It also predicts who will win.** Beside the move scores, the summary sheet estimates each
player's chance of winning from here. This is not used to pick moves directly; it is how the
network judges, during practice, whether a move turned out better or worse than expected.

## How it learns

- **Self-play.** Each round of practice, the network plays 768 games against copies of itself,
  one against one (2-player tables). In a quarter of the games one seat plays against **older versions of
  itself** (a "league" of past snapshots), so it does not forget how to beat strategies it has
  moved past.
- **The score.** At the end of a game each player earns a share of 1: the lower your hand
  compared with everyone else's, the more you get. Winning by a lot earns more than scraping a
  win (we tried plain win/lose too; this "margin" score made a stronger winner).
- **Guessing practice (belief heads).** At every decision the network is also asked to guess
  every hidden card and every player's total, and is then told the true answers. The guesses are
  never used to pick moves, and they are not rules: they are extra feedback that pushes the
  network to build the beliefs a strong player keeps in their head ("what is that player probably
  holding?"), which it can then use however it likes. Unlike the one noisy result per game, every
  hidden card gives a clear right-or-wrong answer every turn. A trained network guesses hidden
  cards right about 15% of the time, up from about 8% (the most common card left).
- **Learning from the result** (an algorithm called PPO). After the games, every decision is
  looked at: did things go better than the network expected at that moment? Moves that beat
  expectations become a little more likely, moves that disappointed a little less likely, and the
  win predictions are corrected. "A little" matters: big jumps make learning unstable.
- **A coach who sees every card (tried, ROADMAP 3.20; off by default).** "Better than expected"
  is only as good as the expectation, and the network's own guess of its chances sees only what
  the player sees, so it is close to a coin flip. As an option, a second network, used only in
  practice, makes that guess while looking at every card in every hand; the player still decides
  from its own view, and the coach never plays. It guessed only a little better: at one against
  one, the cards still to be drawn decide most games, and the coach cannot see those either. The
  players it trained were about as strong as before (a small gain, within the run-to-run spread).
- **Repeat** for 500 rounds, about 380,000 games and 15 million decisions, around 40 minutes on a
  laptop. Snapshots are kept along the way.

Cambio is lucky (the deal and the draws decide many games), so the signal from any one game is
weak. That is why it needs so many games, and why rare decisions that are worth little each (like
a king's swap) are learned slowly.

## How we measure strength

- **Relative win rate.** Seat the player at a table full of one opponent type and count its wins.
  At a 4-player table a player as good as the others wins 1 game in 4; we multiply by the table
  size so that **1.0 means "as good as the field"** at any table size. 1.2 means it wins 20%
  more than its fair share.
- **Against careful.** The main yardstick. The current best network scores about **1.2**
  against a table of careful players (1.23 at 4 players).
- **The ladder.** A rating like chess Elo, against a fixed set of opponents (random, heuristic
  variants, careful, and frozen early networks), so models from different weeks can be compared.
- **The ceiling.** Careful, shown every card in every hand, scores about **1.48** against careful.
  In a table of our best network, careful scores 0.81, the network 1.00 and the cheater 1.30: the
  network has covered roughly 40% of the distance from careful to a cheating careful, so there is
  real room left.

## Tools for understanding how it plays

- `cambio review`: step through saved games turn by turn, seeing every hand, what each player
  knew, and which moves the network weighed (with its probabilities and win estimates).
- `cambio eval` and `cambio ladder`: the strength numbers above.
- `cambio exploit`: trains a new player whose only goal is to beat a given network, to see whether
  it has a weakness that can be found.

## What we have tried

- **The king's swap.** The network almost always took a king's swap, even for a higher card. The
  two card tiles knew which card was lower, but the summary sheet that made the decision only
  partly did. We let the two card tiles score the swap themselves: one training run learned the
  decision well, another did not, and neither got stronger. So the information was there; what
  was missing was feedback strong enough to learn from (the swap is rare and worth little per
  game). This option is kept on the shelf.
- **Guessing practice and the move history, on the small network.** Both work as intended: with
  them the network guesses hidden cards much better than chance, and the history makes the
  guesses a little better still (about 15.4% right instead of 14.8%). On the current small network
  (64 numbers per tile, two layers) neither made it win more, and the history makes practice about
  a third slower. They are part of the main player anyway, because the bet is that a bigger
  network, practising for longer, has the room to turn those beliefs into better moves.
- **Fewer table sizes.** Practising only at 2-4 players did not make the network better at those
  tables than one practising at 2-6. We practised and measured at 4 players only while testing bigger
  networks, and 1v1 only since 2026-12-26.

The pattern across all of these: the network can already work out more than it acts on.

## Being tested now

**Bigger networks, trained for longer.** The same player (with guessing practice and the move
history, at 4 players) at three sizes: today's (64 numbers per tile, 2 layers), 128 x 3 and 256
x 4, the bigger ones given more practice, since a bigger network needs more games before it stops
improving. If strength keeps rising with size, we scale up; if it flattens, size is not the limit.

## Behaviour checks

`cambio keep` asks whether the network holds on to a high card while it could still slam it later
(copies of that rank still to be played) and lets it go once the copies are gone, at the same card
values. Every network trained so far does: it is 15-24 points more likely to give up the high card
once all its copies are played. Careful's rule ignores the copies. Nobody wrote this rule; the
network learned it from practice.

## Glossary

| word | meaning |
|---|---|
| neural network | a large table of numbers that maps what the player sees to how much it likes each move; learning adjusts the numbers |
| token / tile | one card position (or the summary sheet), described by a list of numbers |
| transformer | a network where tokens repeatedly exchange information with each other (attention) |
| attention head | one "thread" of looking at other tokens; several run side by side |
| layer | one round of tokens exchanging information |
| self-play | learning by playing against copies of yourself |
| PPO | the learning rule: make better-than-expected moves a little more likely, carefully |
| league | older snapshots of the network kept as practice opponents |
| relative win rate | win share times table size; 1.0 = as good as the field |
| ladder | an Elo-style rating against a fixed set of opponents |
| memory cap | a limit on how many cards a player may remember; it must choose what to forget |
