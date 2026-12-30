# Experiments

One entry per training run that informs a decision: config, commit, what changed, the result
(from `cambio eval` on shared seeds, every table size), and what it means. Newest first.
Runs since ROADMAP 1.4 carry their own stamp (`cambio info runs/<name>`: commit, rules hash,
config); `base` and `base-trial` predate it, and their commit is the one recorded below.

## 2026-12-30 · the win model at the moment Cambio is called (ROADMAP 3.28)

- **The question (the user's):** how often is the win model's favourite right at the call?
- **Setup:** `cambio winprob call runs/winprob-2to8/latest.pt --players 2,3,4,5,6,7,8 --games
  4200 --seed 7`: fresh games by careful, 600 at each size; once a game, at the first decision
  after the call, every player's view (`generate(at_call=True)`); a pick is right when its
  share is the best (a tie counts). Yardsticks: chance (a random seat) and always picking the
  caller. 20,863 views.
- **Result** (how often the pick wins; net's P(caller) is its mean chance for the caller):

  | view | chance | the caller | **net's favourite** | net picks the caller | net's P(caller) |
  |---|---|---|---|---|---|
  | the caller's own | 29.0% | 57.0% | **61.4%** | 71.9% | 53.6% |
  | the others' | 23.5% | 50.6% | **53.9%** | 78.0% | 45.0% |
  | all | 24.6% | 51.9% | **55.4%** | 76.7% | 46.8% |

  All views by size (chance / caller / net): 2 players 53.0 / 81.8 / 84.8%; 3: 37.5 / 69.5 /
  72.5%; 4: 28.8 / 59.3 / 63.6%; 5: 24.7 / 51.5 / 55.8%; 6: 21.2 / 49.6 / 51.7%; 7: 19.3 /
  43.1 / 48.5%; 8: 17.1 / 43.2 / 45.5%. The caller's own view beats the others' at most sizes
  (it knows its own cards; 7 players: 51.1% against 48.1%).
- **Reading:** at the call the favourite wins 55% of the time, over twice chance, but most of
  that is knowing who called: careful's caller wins 52% of the time, and the net picks the
  caller 77% of the time. Its own edge over "the caller wins" is 3.5 points (4.4 from the
  caller's own seat), largest at 7 players (5.4). It also gives the caller less than they
  earn: 46.8% on average against the 51.9% they win. It is trained on every moment of a game,
  and the call is one moment in a game's tens, so this moment is calibrated less well than
  the whole (0.005).

## 2026-12-30 · the win model at 2 to 8 players (ROADMAP 3.27): as good at 2-6, and 7-8 covered

- **The question (the user's):** the 3.25 win model at every table size the table plays.
- **Setup:** `configs/winprob/2to8.yml`: as `base.yml` (128 x 4, history 6, careful, keep
  0.25, 2,000 iterations of 256 games) but each game's size drawn uniformly from 2-8 and the
  card predictor input from `runs/predict-2to8` (3.26). No ablation this time: 3.25 found the
  predictor's input adds nothing measurable; it is kept as in 3.25.
- **Result:** 2,000 iterations, ~7.5 s an iteration (3.7x the 2-6 run: 1.6x the views an
  iteration, and 7-8 player tables are longer rows); 4 h 48 m wall clock, with a pause while
  the laptop slept. Held out, 2,100 fresh games, 300 at each size (`--players 2,...,8 --games
  2100 --seed 7`, 187,628 views): who wins 1.620 nats vs chance 1.787; the favourite wins
  39.9% vs 22.6%; calibration error 0.005. By size (who wins, nats vs chance; favourite wins):

  | players | chance | net | favourite wins (chance) |
  |---|---|---|---|
  | 2 | 0.693 | 0.627 | 65.1% (53.2%) |
  | 3 | 1.099 | 0.997 | 53.8% (38.3%) |
  | 4 | 1.386 | 1.244 | 47.3% (29.6%) |
  | 5 | 1.609 | 1.464 | 40.5% (24.3%) |
  | 6 | 1.792 | 1.603 | 40.8% (21.6%) |
  | 7 | 1.946 | 1.754 | 37.9% (19.4%) |
  | 8 | 2.079 | 1.909 | 33.4% (17.4%) |

  By round: 1.799 at round 1 (27.8%), 1.373 from round 4 (54.2%). On the 3.25 evaluation set
  (2,000 games at 2-6, seed 7): 1.366 nats against `runs/winprob`'s 1.368, favourite 44.9% vs
  44.7%, within 0.003 nats at every size.
- **Reading:** spreading the games over 2-8 costs nothing at 2-6 and gives 7 and 8 players the
  same shape: about 0.17-0.19 nats under chance, the favourite winning about twice as often as
  chance, and the read sharpening round by round. `cambio table` now picks it by default and
  shows win chances at every size.

## 2026-12-29 · card prediction at 2 to 8 players (ROADMAP 3.26): one net for every size, calibrated at all of them

- **The question (the user's):** one card predictor for any table size, steadier than the
  6-player one away from 6 (2026-12-28: at 2 players 2.54 nats vs counting 2.61, but
  calibration error 0.04 against 0.006 at 6).
- **Setup:** `configs/predict/2to8.yml`: as `base.yml` (128 x 4, history 6, careful at every
  seat, keep 0.25, 256 games an iteration, AdamW 3e-4, cosine to 10%) but each game's size
  drawn uniformly from 2-8 and 3,000 iterations (each size gets a seventh of the games); ~6 s
  an iteration. Needed tables of 7 and 8: `MAX_SEATS` 6 -> 8 (`fit_seats` widens older
  checkpoints; `predict-6p` re-scored on the widened code gives exactly what it did:
  2.298 nats a card on 400 6-player games, seed 12345, before and after). careful's call
  threshold at 7-8 is its 5-6 value (3), not tuned (my call).
- **Result:** 3,000 iterations in 6 h 25 m (~6.4 s an iteration), still improving slowly at
  the end (held-out 2.354 at 825, 2.330 at 1,525, 2.314 at 3,000). Both predictors scored on
  the same fresh games, 200 at each size from 2 to 8 (`cambio predict eval ... --players
  2,3,4,5,6,7,8 --games 1400 --seed 99`, 1,886,245 hidden cards), nats a card (calibration
  error):

  | players | cards | counting | predict-6p | **predict-2to8** |
  |---|---|---|---|---|
  | 2 | 11,719 | 2.601 | 2.555 (0.040) | **2.341** (0.010) |
  | 3 | 49,862 | 2.586 | 2.521 (0.050) | **2.355** (0.006) |
  | 4 | 96,811 | 2.556 | 2.475 (0.036) | **2.360** (0.008) |
  | 5 | 187,060 | 2.493 | 2.408 (0.023) | **2.309** (0.006) |
  | 6 | 317,097 | 2.450 | **2.286** (0.005) | 2.293 (0.004) |
  | 7 | 496,511 | 2.462 | 2.354 (0.023) | **2.312** (0.003) |
  | 8 | 727,185 | 2.509 | 2.415 (0.031) | **2.337** (0.004) |
  | all | 1,886,245 | 2.490 | 2.383 (0.025) | **2.322** (0.003) |

  Accuracy, all sizes: 16.0% (counting 14.1%, predict-6p 15.5%); own card someone else looked
  at: 1.824 nats, 32.8% (predict-6p 1.994, 29.2%).
- **Reading:** the mixed net is better than the 6-player one at every size but 6, where it is
  0.007 nats behind with a seventh of the 6-player games, and its calibration is 0.003-0.010
  everywhere (the 6-player net's 0.023-0.050 away from 6). The gain over counting is largest at
  small tables in nats (2 players: 0.26, against 0.05 for predict-6p), where it had been
  smallest: what made 2 players hard for the 6-player net was never having seen them, not too
  little information. `cambio table` now picks it by default.

## 2026-12-28 · the win model (ROADMAP 3.25): 0.10 bits a view better than chance; the card predictor's input adds nothing

- **The question (the user's):** from what one player knows, plus the card predictor's read
  of the cards it does not know, how well can each player's chance of winning be predicted?
- **Setup:** `configs/winprob/base.yml`: `CambioNet` 128 x 4, history 6, `card_probs` (the
  frozen `runs/predict-6p` predictor's distribution on every unknown card, as 15 more inputs
  per slot token); only the value head is used: who wins, by seat, from the viewer. Trained
  with cross-entropy on the outcome (win shares) of fresh games by careful at 2-6 players
  (each game's size at random), each view kept with chance 0.25; 2,000 iterations of 256
  games, AdamW 3e-4, warmup, cosine to 10%; ~2 s an iteration. The ablation
  (`configs/winprob/no-cards.yml`, my call) is the same without the predictor's input, same
  seeds. Held out: 800 games. The predictor saw only 6-player games; below 6 its input is off
  its training (it still beats counting there, 2026-12-28), but the win model is trained on
  what it gives at every size.
- **Result:** both trained to 2,000 iterations (base 1 h 15 m, ablation 1 h). Scored on the
  same 2,000 held-out games (`cambio winprob eval ... --games 2000 --seed 7`, 114,131 views):

  | | chance | with cards | no cards |
  |---|---|---|---|
  | who wins (nats a view) | 1.518 | **1.368** | 1.369 |
  | your own chance (nats) | 0.523 | **0.450** | 0.450 |
  | Brier (your chance) | 0.151 | 0.125 | 0.125 |
  | the favourite wins | 27.4% | **44.7%** | 44.5% |
  | calibration error | | 0.006 | 0.006 |

  By table size (who wins, nats; favourite wins), with cards: 2 players 0.623 vs 0.693
  (67.7% vs 54.3%); 3: 0.982 vs 1.099 (53.0% vs 36.6%); 4: 1.233 vs 1.386 (47.1% vs 28.7%);
  5: 1.455 vs 1.609 (40.6% vs 23.9%); 6: 1.621 vs 1.792 (39.9% vs 21.7%). By round (one
  round = n turns): round 1 1.528 vs 1.552 (33.0%), round 2 1.480 (38.3%), round 3 1.373
  (46.1%), round 4+ 1.178 vs 1.455 (56.0%). The ablation is within 0.003 nats of the base on
  every row, either side.
- **Reading:** a player's view says a fair amount about who will win: the favourite wins 1.6x
  as often as chance overall, and more as the game goes on (at round 1 almost nothing is
  known; by round 4 the favourite wins 56%). The card predictor's input adds nothing
  measurable, because it is a function of the same view the win net already reads (the same
  architecture, the same history): with 512k games of outcomes to learn from, the win net
  learns whatever it needs of the card read itself. The predictor's sharpest gains were on
  cards someone else looked at (2026-12-28), and those matter little to who ends lowest. The
  base keeps the input (the user's design, and it costs nothing in accuracy); the table
  shows the base's chances as badges.

## 2026-12-28 · card prediction at 6 players (ROADMAP 3.23, a side project): 0.24 bits a card better than counting

- **The question (the user's):** how well can one player's information predict every card it
  has not seen, as a probability over the 15 classes (red and black kings apart)?
- **Setup:** `configs/predict/base.yml`: `CambioNet` 128 x 4 with history 6, its belief card
  head the only output trained (cross-entropy on every hidden card; policy and value heads
  unused). Games: 6 players, standard rules (the 2026-12-27 version), perfect memory, careful
  at every seat; each player's view kept with chance 0.25 at every decision (~110 views, ~1,700
  graded cards a game). 256 fresh games per iteration (~430k cards), 2,000 iterations, AdamW
  3e-4 with warmup and cosine decay to 10%; ~3 s an iteration on the M1 Pro (learner-bound).
- **Yardsticks** (a fixed held-out set of 400 games): the deck prior, 2.69 nats/card; exact
  counting (what that player has not seen), ~2.46. Scores are split by whose card it is and
  whether anyone has looked at it since it arrived.
- **Result** (`runs/predict-6p`, 2,000 iterations in 2.1 h; `cambio predict eval
  runs/predict-6p/latest.pt`, 400 fresh games, 675k hidden cards):

  | hidden card | cards | prior | counting | net | acc counting | acc net |
  |---|---|---|---|---|---|---|
  | all | 674,851 | 2.696 | 2.458 | **2.292** | 14.6% | **17.0%** |
  | own, looked at (by someone else) | 3,258 | 2.642 | 2.470 | **1.789** | 9.8% | **34.1%** |
  | own, unlooked | 23,925 | 2.681 | 2.645 | 2.640 | 8.5% | 9.6% |
  | other's, looked at | 527,738 | 2.701 | 2.409 | **2.201** | 16.3% | 18.9% |
  | other's, unlooked | 119,930 | 2.680 | 2.639 | 2.636 | 8.6% | 9.6% |

  Nats per hidden card, lower is better. The net is 0.24 bits a card better than counting
  (counting is 0.34 bits better than the prior), calibration error 0.006. It was still
  improving slowly at the end (2.321 at 900 iterations, 2.295 at 1,750, 2.292 at 2,000), so
  this is not the ceiling for this net or data.
- **The gain is all on cards someone knows.** On cards nobody has looked at, the net and
  counting agree (nothing has been given away about them). On a card someone has seen, what
  they did next gives it away: keeping or throwing a card, swapping, slamming, calling. The
  largest gain: your own unknown card after an opponent peeked at it (1.79 vs 2.47 nats, 34%
  accuracy vs 10%).
- **Black-king decisions** (an ad hoc check, the user's question: 1,500 more games, 1,292
  decisions, careful's rule being "swap only for a lower card"; scored from the five other
  seats, right after the decision):

  | card after the decision | E[value] net | counting | true mean | nats net | counting |
  |---|---|---|---|---|---|
  | swap: the card the king user took | 2.98 | 5.06 | 2.64 | 2.075 | 2.399 |
  | swap: the card the opponent got | 7.44 | 5.07 | 7.30 | 2.013 | 2.413 |
  | pass: the king user's own card | 4.20 | 5.23 | 4.25 | 2.305 | 2.448 |
  | pass: the card it looked at and left | 6.97 | 5.27 | 7.56 | 2.003 | 2.454 |

  Counting cannot tell these apart (~5 for each); the net reads the decision and lands close
  to the true mean on each card (before the decision: 2.19 and 2.27 nats on the two cards).
- **Caveat:** the net learned how *careful* plays, whose rules are simple and readable; players
  that hide what they know would give away less. Next ideas: a bigger net or longer run (still
  improving), games by other players, and memory caps.


## 2026-12-27 · standard rules: anyone may slam anyone's card (the user's call)

- **The change:** `standard` now sets `snap_others: true`: you may slam an opponent's card that
  matches the discard (then give them one of your own), as well as your own. Who is asked is
  unchanged: only a player who remembers a matching card, theirs or anyone's (`snap_prompt:
  known`); who goes first is random (`snap_owner_first: false`). The old ruleset is the
  `classic` preset; `slam` is now standard with owners first.
- **Everything before this entry played classic,** though its configs say `rules: standard`
  (the stamps hold the full rules). Results so far (careful 1.14, the ladder, the slam checks)
  are classic results; checkpoints trained on classic now play off their training under
  standard. Use `--rules classic` to rerun them like for like.
- The nearest earlier evidence: the `slam` preset (standard plus owners first, 2026-12-26)
  changed nothing measurable at 64x2: the move is rare. New baselines under the new standard
  are still to run.
- Tests: the preset (`test_standard_lets_anyone_slam_any_card_but_asks_only_who_knows_a_match`);
  three tests whose random games shifted were repointed (packing to classic, the history test to
  more seeds, the stamp tests to another rule).

## 2026-12-27 · the overnight push: 128x4, 4x the games, privileged critic, first-half shaping: 1.14 vs careful, the strongest net yet

- **The user's call:** "really push the nets" overnight: a 128 x 4 net for 1,000 iterations
  with 4x the games per iteration and the privileged critic; with the rare-decision fixes that
  earned it (my call: first-half shaping, from its 64x2 result; not kind weights, which changed
  nothing).
- **Config:** `configs/train/big/net128x4-g3072-critic.yml`: the 1v1 base at 128x4 (standard
  rules), 3,072 games an iteration, minibatch 16,384 in micro-batches of 2,048, lr 3e-4,
  `critic: privileged`, `shaping: 0.05` / `fall` / `shaping_until: 0.5` (iterations 1-500).
  Estimated ~20 s an iteration (~6 h); it took 30 s (8 h 21 m, 00:51-09:12), from 36 s early
  (long games) to 28 s late.
- **Compared with:** the 1v1 sweep's 128x4 (careful 1.10 / 1.06), the 64x2 runs (plain, critic,
  4x batch, shaped), on one ladder; its iteration-500 checkpoint too (the end of shaping).
- **Result: the strongest net yet, by a little.**
  - **vs careful: 1.14 ± 0.02** (4,000 games, 56.9% wins), against the 1v1 sweep's 128x4 at
    1.10 / 1.06 and every 64x2 run at 0.96-1.09.
  - **Ladder: 1194 ± 9, top**, against the next best 1183 (64x2 plain, seed 1), 1179 (128x4
    plain, seed 0) and 1174 (64x2, 4x the games): ahead of each by one to two standard errors,
    so a clear lead only over the field, not over the best single run. Its iteration-500
    checkpoint, the last with shaping, rates 1120: everything above that was earned after
    shaping switched off.
  - **The curve, as at 64x2:** the in-training check sat at 0.7-0.9 vs careful while shaping
    was on (iterations 100-500), rose from 0.83 to ~1.08 in the hundred iterations after it
    switched off, then held at ~1.04 (noisy 120-game checks) to the end. Games shortened from
    34 decisions early to 33 by iteration 500 and 26 at the end; entropy fell from 0.36 to 0.17.
  - **Slams:** 1.59 known slams a game, 0.09 missed matches a game (careful 1.55 / 0.12), never a
    blind slam or a known non-match.
  - **The edge case** (its own known red king or joker): it slams a known joker 91% of the time,
    and its red king 8% when the opponent does not know it, 59% when the opponent does (41
    windows). It keeps the 64x2 runs' oddity (32% when known, never otherwise, under kind
    weights), so it is probably the late-game window, not the roadmap's reasoning (an
    opponent cannot slam your card under standard rules).
  - **The critic** fitted better than the policy net's own value head throughout (loss 0.663 vs
    0.674 at the end; 0.670 vs 0.675 at iteration 100), as at 64x2.
  - **What it does not say:** which of the four changes (size, games, critic, shaping) earned
    the gain. One seed, and size alone already gave 1.10 at 128x4. The 64x2 tests of the critic
    and of 4x the games found no gain beyond the seed spread, so most likely it is size plus
    first-half shaping, but this run cannot separate them.
  - The run's directory, `runs/big-net128x4-g3072-critic`, holds the checkpoints (git-ignored);
    the ladder is `runs/big-ladder.txt`.

## 2026-12-26 · shaping by the fall in total, first half only (the user's variant of 3.21a): it slams everything it knows; 1.09 on the standard game

- **Question (the user's):** credit slams at once early in training, then take the credit away
  halfway so the real objective alone shapes the finished player: does the early credit teach
  slamming (and stop slam-open's collapse) without leaving the bias in?
- **What changed:** `shaping_kind: fall`: each decision earns 0.05 x its seat's fall in true
  hand total by its next decision, and the last one the fall up to the game's end (the
  potential at the end is -0.05 x the final total, not 0). No pull towards ending a poor hand's
  game (3.21a's failure), at the price of a changed objective while it is on: the shaped return
  adds 0.05 x (total at the first decision - final total). `shaping_until: 0.5`: off from the
  halfway iteration (`scheduled`; the metrics log `shaping`).
- **Config:** `configs/train/shaping/open-fall-half.yml` and `standard-fall-half.yml`, seed 0,
  750 iterations (shaping for iterations 1-375).
- **Run (standard):** commit da69b2e, 2026-12-27 00:10-00:47. The slam-open run was started
  first and stopped at iteration ~55 (its long games made it a ~2 h run), to put the standard
  result ahead of the overnight 128x4 run; it runs after that one.
- **Result, standard** (careful 4,000 games, ±0.02; `cambio slams` 2,000; ladder 2,000, ±9):

  | | vs careful | known slams a game | missed (knew a match) | ladder |
  |---|---|---|---|---|
  | **shaped, first half** | **1.09** | **1.56** | **0.08** | **1178** |
  | plain seed 0 / seed 1 | 0.96 / 1.09 | 1.12 / 1.41 | 0.54 / 0.11 | 1135 / 1183 |
  | privileged critic seed 0 | 1.06 | 1.26 | 0.27 | 1167 |
  | careful | | 1.55 | 0.12 | |

  Training's quick check against careful, blocks of 75 iterations, shaped vs plain seeds 0 / 1:
  151-225 0.62 vs 0.85 / 0.80; 301-375 0.81 vs 0.93 / 0.93 (shaping on: behind); 451-525 1.00
  vs 0.90 / 0.95; 676-750 1.04 vs 0.94 / 1.03 (off: ahead). Games stayed full length (22-37
  decisions), unlike 3.21a's.
- **What it means:**
  - **It learned to slam: every known match, as often as careful,** missing fewer (0.08 a game
    against careful's 0.12 and the plain seeds' 0.54 / 0.11). Across the 64x2 nets, missed
    slams track strength.
  - **Strength: +0.13 over the plain run of the same seed, level with the better seed** (1.09,
    ladder 1178 vs 1183): within the seed spread on one seed, so not yet a proven gain. While
    shaping is on it trails (it optimises a low total, not the result); once it is off it
    climbs past both plain seeds.
  - **Used in the overnight 128x4 run** (my call, flagged), off at its iteration 500.
  - **slam-open: 0.50 vs careful (4,000 games), and still no known slams.** Better than the
    plain slam-open net (0.26) and the other fixes (potential shaping 0.47, kind weights 0.41),
    but 0.00 slams of a card it knew and 1.50 missed matches a game (careful 1.55 known, 0.20
    missed); it never slams a known joker either. Games stay long (49 decisions at the end).
    So the early credit did not leave a slamming habit once it was taken away: in slam-open,
    where everyone is offered every window, passing wins out. (The queue's standard ladder did
    not run, a bug in the queue script with a single config; it was not needed here.)

## 2026-12-26 · weights by decision kind (ROADMAP 3.21b): no change; still no slams on slam-open

- **Question:** do rare kinds of decision learn better when common ones do not drown them in
  the loss?
- **What changed:** `kind_weight` (new; default 0, off). Each decision's policy loss is weighted
  by (its kind's share of the batch) ** -kind_weight, normalised to mean 1 and capped at
  `kind_weight_max` (10). A kind is the phase, and a slam window where the player knows a match
  is a kind of its own (the user's choice over per-phase weights alone, which would down-weight
  slam windows: ~32% of slam-open's decisions): `agents.neural.decision_kind`, from what the
  player knows only. Per-state weights, so the best play is unchanged. The value and belief
  losses are not weighted.
- **Mix** (an untrained 64x2 against careful, 300 games): slam-open: turn start 29%, hold 26%,
  slam windows 32% blind + 10% with a known match, every power and king step under 1%. At 0.5
  the weights are 0.7-0.8 for the common kinds, 1.3 for a known-match window, 5-10 for powers
  and kings. The standard game: turn start 43%, hold 39%, known-match windows 12% (the only
  windows offered).
- **Config:** `configs/train/kinds/open.yml` and `standard.yml`: the shaping runs' configs with
  `kind_weight: 0.5` instead of shaping; seed 0, 750 iterations.
- **Run:** commit 81b7c8b, 2026-12-26 22:28 - 12-27 00:05.
- **Result** (2 players; careful 4,000 games under each run's rules; `cambio slams` 2,000):

  | | vs careful | known slams a game | missed (knew a match) | decisions a game | ladder |
  |---|---|---|---|---|---|
  | **standard, kind weights** | **0.97** | 1.11 | 0.53 | 25.8 | **1125** |
  | standard, plain (64x2 seeds) | 0.96 / 1.09 | | | 29.1 (seed 0) | 1135 / 1183 |
  | **slam-open, kind weights** | **0.41** | 0.00 | 1.67 | 62.9 | |
  | slam-open, plain | 0.26 | 0.22 | 1.06 | 48.0 | |
  | careful (either game) | | 1.55 | 0.12 / 0.20 | | |

- **What it means:**
  - **The standard game: no change** (0.97, ladder 1125, both within the seed spread).
  - **slam-open: still never slams a card it knows,** and misses more matches (1.67 a game). It
    beats the plain net (0.41 vs 0.26) with longer games and a lower final total (9.1 vs 12.2;
    careful 4.1), and its entropy stays higher (0.14 vs 0.07); not by slamming. At 0.5 a
    known-match window weighs only ~1.8x a blind one, against the ten passes it is outvoted
    by; the strong weights went to powers and kings.
  - An oddity in the standard game: it slams its own known red king 32% of the time when the
    opponent knows it, never otherwise (careful never). Under standard rules an opponent cannot
    slam your card, so this is not the roadmap's reasoning at work; probably a window that
    comes late in a game, when the red king is often already known to both.
  - Off by default.

## 2026-12-26 · shaped rewards (ROADMAP 3.21a): it learns to call Cambio at once; much weaker

- **Question:** slam-open's net learned to pass every slam window, even with a known match
  (0.26 vs careful): one valuable decision, drowned in a noisy game result. Does crediting each
  decision at once with what it did to its seat's true hand total let it learn to slam?
- **What changed:** `shaping` (new; default 0, so other configs train as before). Each decision
  earns potential(its seat's next decision) - potential(now), potential = -shaping x the seat's
  true hand total (cards it does not know included: training only), 0 once the game is over.
  Potential-based (Ng et al. 1999): every seat's shaped return differs from its real one by a
  constant of the deal, so the best play is unchanged. A slam of a known 9 earns +0.45; a wrong
  slam's penalty card costs its value; shedding a red king costs 0.05, a joker nothing; card
  counts never count. Equivalent, under GAE, to the baseline V - shaping x total, so it works
  through lambda (0.95) < 1. The value target stays the real outcome. 0.05: about the margin
  reward's slope per point at 1v1 parity (1 / (4 x margin_temp)).
- **Config:** `configs/train/shaping/open.yml` (slam-open-net64x2 + shaping 0.05) and
  `standard.yml` (sweep-1v1-net64x2 + shaping 0.05), seed 0, 750 iterations. Judged by careful
  (under each run's rules), `cambio slams`, and for standard the ladder beside the 64x2 seeds.
- **Run:** commit 20ee62c, 22:02-22:27 (both runs).
- **Result** (2 players; careful 4,000 games under each run's rules, ±0.01; `cambio slams` 2,000):

  | | vs careful | its final total / careful's | decisions a game (last 50 iters) | known slams a game | ladder |
  |---|---|---|---|---|---|
  | **standard, shaped** | **0.68** | 17.5 / 13.5 | 9.0 | 0.31 | **978** |
  | standard, plain (64x2 seeds) | 0.96 / 1.09 | | 29.1 (seed 0) | | 1135 / 1183 |
  | **slam-open, shaped** | **0.47** | 23.1 / 15.9 | 11.8 | 0.00 | |
  | slam-open, plain | 0.26 | 12.2 / 4.5 (@680) | 48.0 | 0.22 | |

  careful slams 1.55 known cards a game in both games. The shaped slam-open net is offered 3.0
  slam windows a game (the plain one 10.4) and slams blind 0.15 a game (right 5%).
- **What it means:**
  - **It learned to end games at once:** a third of the decisions a game, calling Cambio with a
    poor hand. On slam-open that beats the plain net (0.47 vs 0.26) only because it plays fewer
    of the windows it was failing at; it still slams no card it knows.
  - **Why: potential-based shaping is a change of baseline, and here a biased one.** With
    potential 0 at the end, a decision's shaped TD error is (V' + potential') - (V + potential):
    the same as the real game measured from W = V - 0.05 x total. The value head learns the real
    outcome, not W, so W is too low for every poor hand by 0.05 x its total (~1 share at a total
    of 20, the whole reward's range). Ending the game swaps W for the real result, so under
    GAE's lambda < 1 calling Cambio on a poor hand looks far better than it is. The best play is
    unchanged only for full returns (lambda 1), and there shaping adds a function of the state
    alone and does nothing. A critic that learned the shaped value (V + 0.05 x total) would
    cancel the shaping exactly. Either way, potential-based shaping cannot speed up learning in
    this setup; it can only bias the baseline.
  - **Kept as an option, off by default.** Rewarding the fall in total without the end-of-game
    term would credit slams at once, but it changes the objective (a low final total counts on
    its own, beside the result): the user's call, since 3.21 asked for the best play unchanged.

## 2026-12-26 · a privileged critic (ROADMAP 3.20): a little sharper baseline, a gain within the seed spread

- **Question:** the value head is the baseline every advantage is measured from, and its loss
  sits near a coin flip (0.67): does a baseline that sees every card give PPO a clearer signal?
- **What changed:** `critic: privileged` (new; default `shared`, so other configs train as
  before). A second network of the policy's shape (64x2, history 6, no belief heads) reads the
  player's inputs plus the true class of every card on the table (`encode.truth`, built for the
  belief heads), fitted to the same minibatches with its own optimizer; the workers record its
  value as the baseline for GAE. The policy acts on its own view only. The network's own value
  head still trains (as a plain auxiliary loss), so `v_loss` stays comparable; the critic's is
  `critic_v_loss`. Saved in checkpoints as `critic` (for resume), never read in play: a
  checkpoint plays and evaluates as before. About 1.3-1.5x the update time.
- **Config:** `configs/train/critic/net64x2.yml` and `-s1`: the 1v1 sweep's 64x2 configs with
  `critic: privileged`, seeds 0 and 1, 750 iterations. Compared with `sweep-1v1-net64x2` /
  `-s1` (careful 0.96 / 1.09, ladder 1133 / 1201).
- **Run:** commit 5259fa4, 20:21-21:46 (`make sweep SWEEP=critic`; ~3.3 s an iteration).
- **Result** (2 players; careful 4,000 games, ±0.02; ladder 2,000 games, ±9, the four nets on one
  gauntlet: `runs/critic-ladder-vs-1v1.json`):

  | | careful seed 0 / 1 | mean | ladder seed 0 / 1 |
  |---|---|---|---|
  | **64x2, privileged critic** | **1.06 / 1.08** | **1.07** | **1167 / 1167** |
  | 64x2 (1v1 sweep) | 0.96 / 1.09 | 1.03 | 1135 / 1183 |

  Value loss over the last 50 iterations: the critic 0.662 / 0.664, the network's own head
  0.671 / 0.671 (as in runs without a critic). The critic's lead was large only early (0.60 vs
  0.67 over iterations 1-100) and settled at ~0.01. Training's quick check against careful,
  blocks of 100 iterations, seed 0 with vs without: 201-300 1.01 vs 0.88, 601-700 1.06 vs
  0.89; seed 1 level throughout (501-600 1.03 vs 1.01).
- **What it means:**
  - **Seeing every card in the hands barely sharpens the baseline:** 0.662 against 0.671.
    Once the players know their own hands, who wins is decided by the draws still to come,
    which the critic cannot see either; this matches 3.15 (the deal decides little at 1v1).
    The value head was not the bottleneck because of what it cannot see.
  - **Strength: +0.04 on the mean, within the seed spread** (the two plain seeds differ by
    0.13). The two critic seeds land close together (1.06 / 1.08, ladder 1167 / 1167); two
    seeds are too few to call that steadier training.
  - **Kept as an option, off by default** (`critic: shared`): ~1.3-1.5x the update time for a
    gain we cannot separate from noise. Worth trying again where hidden cards matter more
    (more players, or a memory cap).
  - **For the plan:** the signal problem is not the baseline's view; 3.21 (rare decisions:
    shaped rewards, per-phase weights, exploration) next.

## 2026-12-26 · bigger batches (ROADMAP 3.17): faster, smoother learning; the end within the seed spread

- **Question (the user's):** is the noisy signal from a lucky game what limits learning?
- **Config:** `configs/train/batch/net64x2-g3072.yml`: the 1v1 base at 64x2 (standard rules),
  3,072 games per iteration and a 16,384 minibatch (both 4x), so the optimizer takes as many
  steps as before, each averaged over four times the samples; lr 3e-4, 750 iterations, seed 0.
  Compared with the 1v1 sweep's 64x2 (careful 0.96 / 1.09; duplicate 0.98 / 1.09).
- **First attempt** (commit 0396c1b) ran out of GPU memory at iteration ~121: 16,384 rows in one
  forward and backward pass do not fit the M1 Pro's 16 GB beside six rollout workers
  (iterations had slowed to 37 s as it swapped). `micro_batch: 4096` (new) computes each
  minibatch's gradient in pieces of 4,096 rows and takes one optimizer step: the same update
  (`test_micro_batches_take_the_same_step`). Restarted from scratch.
- **Second attempt** (commit b7016a4) ran out of memory too, at iteration ~95: the batch itself
  (~135,000 decisions, ~2.8 GB) sat on the GPU through the update. With `micro_batch` the batch
  now stays in host memory and each piece moves to the GPU as it is used, and MPS's cache is
  emptied after each update: a full-size update peaks at 1.1 GB of GPU memory (10.7 s).
  Restarted from scratch again.
- **Run:** commit 5b7134e, 17:22-19:39 (~11 s an iteration; the update 13 s at the longest
  games, the rollouts ~4 s).
- **Result** (2 players):

  | | careful (4,000, ±0.02) | duplicate (5,000 deals, ±0.01) | ladder @450 | ladder @750 |
  |---|---|---|---|---|
  | **64x2, 4x batch** | **1.12** | **1.15** | **1180** | 1192 |
  | 64x2 seed 0 | 0.96 | 0.98 | 1131 | 1133 |
  | 64x2 seed 1 | 1.09 | 1.09 | 1151 | 1201 |
  | 128x4 seeds 0 / 1 | 1.10 / 1.06 | 1.12 / 1.09 | | 1183 / 1160 (sweep ladder) |

  Training's quick check against careful, blocks of iterations, 4x batch vs the 64x2 seeds:
  110-200 0.84 vs 0.72 / 0.72; 310-400 1.06 vs 0.93 / 0.89; 510-600 1.13 vs 0.90 / 1.01.
  The value head's loss is unchanged (0.67, as the standard runs).
- **What it means:**
  - **Halving the gradient noise speeds learning and steadies it** (ahead of both 64x2 seeds
    from the first checks to ~iteration 600, with no mid-run stall), **but the end is within
    the seed spread:** 1.12 vs the better seed's 1.09, ladder 1192 vs 1201. Not "clearly
    past 1.09": noise is a small part of the limit, not most of it.
  - **Not worth it for compute:** it plays 4x the games. At the standard runs' total
    (576,000 games, its iteration ~188) it was at ~0.84; in wall time 2 h 17 min against
    ~35 min.
  - **For the plan:** 3.18-3.19 (duplicate draws, a paired baseline) attack the same noise
    and look less promising. The value head explains no more with 4x the data, which points
    at what it can see: 3.20 (a privileged critic) next, and 3.21 for rare decisions.

## 2026-12-26 · slamming open to everyone (the `slam-open` preset): the network learns never to slam, 0.26 vs careful

- **Rules (the user's variant):** the slam preset, and every player is offered every slam
  window (`snap_prompt: all`), not only those who remember a match. A player may slam blind:
  a card it does not know, its own or an opponent's. A wrong slam shows the card to everyone
  and costs a penalty card, so a blind slam buys information at a price; a lucky one sheds a
  card. The question: does the network learn to slam for information when it is desperate?
- **Config:** `configs/train/slam/net64x2-open.yml`, as slam-net64x2 otherwise. Scored as that
  run, under `slam-open`, plus how often it slams blind and how often a blind slam is right.
- **Run:** commit e3d7624, 14:22-15:36.
- **Result** (under `slam-open`, 2 players): against careful **0.26** ± 0.01 (13% of games;
  4,000 games); duplicate 0.26, kappa -0.01, it wins both games of a deal 1% of the time and
  neither 72%. Ladder 834-873, flat from iteration 80 (careful 1141, heuristic 1000, random
  323). Its iteration-680 checkpoint over 2,000 games against careful, per game:

  | | net | careful |
  |---|---|---|
  | slam windows it is offered | 10.2 | 11.5 |
  | blind slams | 0 | 0 |
  | slams of a card it knows | 0.23 | 1.6 |
  | cards left at the end | 3.8 | 2.4 |
  | final hand total | 12.2 | 4.5 |

- **What it means:**
  - **No emergent information slams: it learned to pass every window,** even with a known
    match. Early on a near-random policy slams blind in most of its ~10 windows a game and
    eats a penalty card each time; passing is learned everywhere, the policy settles (entropy
    0.07 by the end) before "slam what you know" can be learned back, and those few windows
    are drowned by the many where passing is right. careful sheds ~1.6 cards a game by
    slamming, and that alone wins it the games.
  - **The standard rules hid this:** offering a slam only to a player who remembers a match
    leaves the network only windows where slamming is usually right. Older standard-rules
    nets play slam-open terribly too (base-500: 595 on its ladder), slamming blind in windows
    they were never trained on.
  - **The clearest evidence yet that the learning signal, not luck, is the bottleneck:** a
    valuable decision that is rare among many where the other choice is right. ROADMAP 3.20
    (a privileged critic) and 3.21 (rare decisions: shaped rewards, per-phase weights,
    exploration) take it on, with slam-open as their test.

## 2026-12-26 · slamming others' cards, owner first (the `slam` preset): no change, the move is rare

- **Rules (the user's variant):** you may slam an opponent's card of the discard's rank; if
  right, it is discarded and you give them one of your cards (your choice). When several players
  could slam, one who knows a matching card of their own goes first; otherwise (only
  non-owners know) who goes first is random. Everything else standard. `rules: slam`
  (`cambio/game/presets/slam.yml`: `snap_others`, `snap_owner_first`); the standard game is
  unchanged (`test_owner_first_leaves_the_standard_game_unchanged`).
- **Why:** it rewards tracking cards the opponent has lost track of, so there may be more skill
  above careful to find (the luck question, 3.15-3.19).
- **Config:** `configs/train/slam/net64x2.yml`: the 1v1 base at 64x2, 750 iterations (as the
  1v1 sweep's 64x2). Scored under the slam rules: against careful (4,000 games), `cambio
  duplicate`, and the ladder's spread from random to the best; compared with the standard
  64x2 (careful 0.96 / 1.09, kappa 0.04-0.06).
- **Run:** commit 7961615, 13:50-14:22.
- **Result** (under `slam`, 2 players): against careful **0.98** ± 0.02 (4,000 games);
  duplicate 0.99, kappa 0.06; careful vs heuristic 1.51, kappa -0.03 (standard: 1.54, -0.03).
  Ladder 1115 at 750, flat from ~300 (careful 1140, heuristic 1000, random 513; standard
  rules: careful 1153, random 606). Over 4,000 games against careful: the network slams an
  opponent's card 0.06 times a game and is wrong 22% of the time (all with perfect memory);
  careful 0.03 times a game, never wrong.
- **What it means:**
  - **About the standard game:** strength, luck (kappa) and the ladder's spread are within the
    standard 64x2's range. Slamming an opponent's card barely happens: a window is only
    offered to a player who remembers a match, and remembering an opponent's matching card is
    rare.
  - **The move it has is half learned** (wrong 22% of the time with perfect memory: it slams
    the wrong slot of a card it knows): too few examples a game to learn from, the same
    rare-decision problem as slam-open below, milder.

## 2026-12-26 · duplicate deals (ROADMAP 3.15): at 1v1 the deal decides little; the luck is in the draws

- **Question (the user's):** is Cambio too luck-dependent for bigger nets to help (3.7)?
- **Method:** `cambio duplicate`: every deal is played twice at 1v1, the candidate in each
  seat (same hands, same deck order, seat 0 moves first). If the same seat wins both, the cards
  decided it. `deal_kappa` compares that rate with chance (each rotation's seat win rates, as
  if independent): 0 = the deal does not matter, 1 = it decides every game. 5,000 deals (10,000
  games) each, 2 players.
- **Result:**

  | candidate vs opponent | rel (±0.01) | same seat | chance | kappa | swept | shut out |
  |---|---|---|---|---|---|---|
  | 128x4 s0 vs careful | 1.12 | 51.7% | 49.5% | 0.04 | 31.3% | 12.8% |
  | 128x4 s1 vs careful | 1.09 | 52.5% | 50.0% | 0.05 | 28.9% | 13.8% |
  | 64x2 s0 vs careful | 0.98 | 52.5% | 50.3% | 0.04 | 23.2% | 18.7% |
  | 64x2 s1 vs careful | 1.09 | 52.6% | 49.8% | 0.06 | 29.2% | 13.9% |
  | 128x4 s0 vs 64x2 s1 | 1.01 | 55.2% | 50.4% | 0.10 | 23.9% | 17.0% |
  | careful vs heuristic | 1.54 | 33.6% | 35.6% | -0.03 | 62.1% | 3.2% |
  | careful vs random (2,000 deals) | 1.93 | 6.5% | 7.2% | -0.01 | 93.5% | 0.1% |

  The dealt hand does matter some (128x4 vs careful, 4,000 deals): the seat dealt the lower
  total wins 54.7%; 10+ points lower, 65%. Games are short (~11 turns in all).
- **What it means:**
  - **The deal is a small part of the luck** (kappa 0.04-0.10). Whatever luck there is lives
    after the deal, in the draws: in a duplicate pair the deck order is the same, but once one
    player decides differently (takes the discard, calls), who draws which card shifts, so a
    duplicate cannot hold it fixed. 3.18 holds the draws fixed too.
  - **The duplicate is no sharper an eval** (~1.2x fewer games for the same error): not worth
    switching the evals to.
  - **Skill shows clearly at the low end:** careful wins 77% of games against heuristic, 96.5%
    against random. Cambio is not a coin flip; whether there is much skill *above careful* is
    the open question (3.16, a fair ceiling).
  - Matches the 1v1 sweep: 64x2 s0 is the weak one (0.98), the other three 1.09-1.12; the two
    best nets head to head are even (1.01).

## 2026-12-26 · second scaling sweep: 1v1, 6 turns of history, 64x2 vs 128x4 on two seeds (ROADMAP 3.7): no size effect at 1v1

- **What changed (the user's call):** training and evaluation at 2 players only (was 4), and the
  move history reads each seat's last 6 turns (was 3). `net.history` is now a turn count:
  `true` stays the original 3, so every earlier checkpoint loads and plays as trained; the game
  keeps up to `MAX_HIST_TURNS` (8) turns per seat. Both are in base.yml.
- **Configs:** `configs/train/sweep-1v1/`: 64x2 and 128x4 (4 heads), seeds 0 and 1, 750
  iterations each (the same for both, so they compare at equal data), lr 3e-4, otherwise the
  base. `make sweep` trains them seed 0 first, scores each against careful at 2 players (4,000
  games), then the ladder and the keep check at 2 with the earlier references.
- **Run:** commit a597454, 08:31-11:22 (each run 35-50 min; 1v1 games are short, ~22
  decisions).
- **Result** (at 2 players; careful 4,000 games, ±0.02; ladder 1,000 games, ±12):

  | net | seed | vs careful | ladder | belief acc | keep: 0 vs 3 left |
  |---|---|---|---|---|---|
  | 64x2 | 0 | 0.96 | 1123 | 14.1% | 61 vs 36% |
  | 64x2 | 1 | 1.09 | 1196 | 14.0% | 59 vs 36% |
  | 128x4 | 0 | 1.10 | 1183 | 12.8% | 70 vs 56% |
  | 128x4 | 1 | 1.06 | 1160 | 13.6% | 69 vs 42% |
  | *references at 2 players (64x2, 500 iterations, trained at 2-4 or 2-6, 3 turns)* | | | | | |
  | reward-margin-768 (no belief, no history, 2-6) | 0 | 1.07 | 1161 | | |
  | history-n24 (2-4) | 0 | 1.10 | 1170 | | |
  | history-n24-s1 (2-4) | 1 | 1.05 | 1145 | | |
  | belief-history-n24 (2-4) | 0 | 1.08 | 1163 | | |

  careful itself rates 1153 on this ladder.
- **What it means:**
  - **No size effect at 1v1.** Means: 128x4 1.08 vs careful, 1172 on the ladder; 64x2 1.03,
    1160. The two 64x2 seeds differ by 0.13 (73 ladder points), more than the gap between the
    sizes; 64x2 seed 0 is the outlier. After seed 0 alone 128x4 looked clearly ahead: a second
    seed was needed.
  - **1v1-only training and 6 turns of history do not beat the earlier nets at 1v1.** The
    references (64x2, 500 iterations, trained at mixed sizes with 3 turns or no history) score
    1.05-1.10 at 2 players, the same as this sweep. Neither change has paid off yet in strength.
  - **Beliefs do not improve with size at 1v1** (13-14% for both), unlike at 4 players (15.6%
    to 17.5%). With one opponent there is less hidden information others have seen.
  - **Every net counts cards** (keep check, standardized: it keeps a high card it could slam
    less once its rank's copies are gone: +14 to +27 points); careful does not (81 vs 84%).
  - **Where this leaves 3.7:** at 4 players strength flattened after 128x3; at 1v1 it is flat
    from 64x2. Capacity is not the limit at these sizes and data budgets; the learning signal
    (as in 3.6, 3.8, 3.10, 3.11) more likely is.

## 2026-12-26 · the trunk in batches of 1,024 rows (ROADMAP 2.11): the update 1.4-2.0x faster, the same function; on by default

- **Code:** `TrainConfig.trunk_rows` (default 1,024; 0 = the whole minibatch at once):
  `prepare` sets it on the learner, and `CambioNet._trunk` runs the rows through the trunk in
  groups of at most that many, sorted by length, each cut to its own longest row. A row
  attends only within itself, so it is the same function: the policy and value outputs and
  every belief output that is read are equal, gradients equal up to the order of float sums
  (`test_trunk_rows_are_the_same_network`). Positions past a group's longest row come back as
  zeros; they are padding, masked by the policy and skipped by the belief loss. Workers and
  evaluation are unchanged (their batches are small).
- **How it was found:** built as length buckets for the 30% padding of 2.7. Four buckets of a
  4,096 minibatch halved the update at 256x4 (34.0 to 17.0 s), more than the padding could
  explain; a plain minibatch of 1,024 with no buckets was as fast (16.8 s), and buckets inside
  it only added calls (17.8-21.5 s). So the cost is the batch size: on MPS one 4,096-row
  batch of 256x4 costs 1,554 ms, four of 1,024 about 800 ms. Splitting the trunk's batch keeps
  the minibatch, and so the optimization, as it was; the sort by length comes free.
- **The update per iteration** by `trunk_rows` (minibatch 4,096, M1 Pro, idle):

  | net | 0 (before) | 512 | **1,024** | 2,048 |
  |---|---|---|---|---|
  | 64x2 | 4.07 s | 3.24 | **2.94** (1.38x) | 3.42 |
  | 128x3 | 10.26 s | 6.98 | **6.77** (1.52x) | 8.29 |
  | 256x4 | 34.20 s | 17.07 | **17.04** (2.01x) | 24.65 |

- **In training:** 20 iterations of `configs/train/sweep/net128x3.yml`: iterations 6-20 took
  3.50 s against the sweep's 5.39 s (1.54x), the same losses and belief accuracy. A 1,000
  iteration 256x4 run would take ~5 hours instead of 10.6.
- **What is next in line:** with the overlap the rollouts hide behind the update; at 64x2 they
  are now 2.1 s against an update of 2.9 s, at 256x4 5.2 s against 17.0 s. Faster updates at
  small nets will make the deferred simulation items (2.5, 2.6) worth doing again.

## 2026-12-26 · torch.compile and half precision on MPS (ROADMAP 2.9-2.10): no gain at any size; both off

- **Code:** `TrainConfig.compile` (the learner's trunk compiled in place, `dynamic`: the packed
  length varies; weights and checkpoint keys unchanged) and `TrainConfig.precision` (fp32 |
  fp16 | bf16: autocast over the update's forward passes and losses; fp16 with a loss scaler
  kept across updates). The workers always play in float32. The model now masks its logits
  in float32 (a no-op without autocast): -1e9 does not fit in float16. `cambio profile
  --variants` times the update under each.
- **Command:** `cambio profile ... --devices mps --variants
  'precision=fp32;precision=fp16;precision=bf16;compile=true;...'` on each sweep net.
- **The update, per iteration** (M1 Pro, idle):

  | net | fp32 | fp16 | bf16 | compile | compile + fp16 (+ buckets 4) |
  |---|---|---|---|---|---|
  | 64x2 | 4.00 s | 4.09 | 4.16 | 5.44 | 4.11 |
  | 128x3 | 10.06 s | 9.93 | 10.55 | 14.24 | 9.97 |
  | 256x4 | 32.60 s | 31.51 | 37.85 | 42.50 | 24.38 |

- **Reading:** 2.2's finding holds at 256x4 too, now at a size that is not overhead-bound.
  fp16 saves at most 3%: on the M1's GPU half precision runs at the same arithmetic rate as
  float32 and only saves memory traffic. bf16 has no arithmetic of its own there and is slower.
  `torch.compile`'s Metal code is 30-40% slower than PyTorch's own MPS kernels at every size,
  and it undoes most of what length buckets (2.11) gain. Both stay off; the options are kept
  for hardware where they usually pay (a CUDA GPU).
- **A trap for tests:** compiled CPU code deadlocks in this environment (two OpenMP runtimes
  in one process under the Anaconda Python); `tests/test_speed.py` runs it on one thread.

## 2026-12-26 · where the update's time goes at 256x4 (ROADMAP 2.7-2.8): 30% padding, attention core 11% of a layer; no fused-attention work

- **Commit:** this PR. **Command:** `cambio profile --config configs/train/sweep/<net>.yml
  --checkpoint runs/sweep-<net>/latest.pt --devices mps --iterations 2 --no-eval` on each
  sweep net (M1 Pro, machine idle).
- **The update** (one iteration's PPO update, 2 epochs at minibatch 4,096, fp32):

  | net | update | per minibatch | rollouts (hidden behind it) |
  |---|---|---|---|
  | 64x2 | 4.0 s | 200 ms | 2.0 s |
  | 128x3 | 10.1 s | 419 ms | 3.0 s |
  | 256x4 | 32.6 s | 1,482 ms | 5.6 s |

  At 256x4: backward 78%, forward and loss 15%, the proximal policy's forward pass 7%. (During
  the sweep an update took ~41 s: the profile's numbers are an idle machine's.)
- **Padding:** a row has 11.7-12.4 tokens on average (the global token included) and every
  minibatch is packed to its longest row, 17-18: **30-31% of the trunk's tokens are padding**,
  at every size.
- **One encoder layer**, forward + backward, 4,096 rows x 17 tokens:

  | net | attention block | of which the attention core | feed-forward block |
  |---|---|---|---|
  | 64x2 | 46 ms (70%) | 25 ms (38%) | 19 ms (30%) |
  | 128x3 | 67 ms (60%) | 19 ms (17%) | 44 ms (40%) |
  | 256x4 | 186 ms (57%) | 37 ms (11%) | 140 ms (43%) |

- **Reading:** the attention core (`scaled_dot_product_attention`, already what training
  calls) shrinks as a share as the net grows; at 256x4 the attention block's cost is its four
  projections, as much arithmetic as the feed-forward and timed about the same. A fused
  attention kernel could save part of 11% at the size where time matters, so it is not built
  (2.8). The padding is the larger target: 2.11.

## 2026-12-26 · scaling sweep (ROADMAP 3.7): 128x3 beats 64x2 by about the seed spread, 256x4 adds nothing; beliefs improve with size, strength does not follow

- **Configs:** `configs/train/sweep/net{64x2,128x3,256x4}.yml`: the base as of 2026-12-25
  (margin reward, 768 games per iteration, belief heads and move history on, 4 players, lr
  3e-4 for every size), 500 / 750 / 1,000 iterations, seed 0. Commit `f1d7539`, run by
  `scripts/sweep.sh` from a detached worktree. Wall time 0.7 / 2.2 / 10.6 hours (5.2 / 10.5 /
  41 s per iteration; the PPO update is ~99% of an iteration at 256x4).
- **Strength at 4 players** (against a careful field, 4,000 games, ± 0.03; ladder 1,000 games,
  ± 11, `runs/sweep-ladder.txt`, the gauntlet unchanged; the references re-scored the same way):

  | run | net | careful | ladder |
  |---|---|---|---|
  | sweep-net64x2 | 64x2 | 1.18 | 1231 |
  | **sweep-net128x3** | 128x3 | **1.26** | **1248** |
  | sweep-net256x4 | 256x4 | 1.24 | 1236 |
  | margin-768 (trained at 2-6, no belief or history) | 64x2 | 1.22 | 1234 |
  | history-n24 / seed 1 (2-4 players) | 64x2 | 1.20 / 1.22 | 1243 / 1245 |
  | belief-history-n24 (2-4 players) | 64x2 | 1.13 | 1229 |

- **The beliefs** (last 50 iterations; top-1 on the cards the decider does not know, on the
  training minibatches): accuracy 15.6% / 16.7% / 17.5%, card loss 2.414 / 2.372 / 2.338,
  total loss 0.248 / 0.239 / 0.231. Every size reaches ~15% in its first ~50 iterations; the
  size sets the level it settles at.
- **Learning curves** (in-training score against careful, 120 games per size, mean by quarter
  of each run): 64x2 0.57, 1.06, 1.25, 1.33; 128x3 0.98, 1.24, 1.31, 1.39; 256x4 1.09, 1.35,
  1.34, 1.36. The larger net learns faster per iteration, then stops by a quarter of the way;
  the two smaller ones were still rising at their end.
- **The keep check** (3,000 games at 4 players against careful; P(replace the high card),
  standardized, `runs/sweep-keep.txt`): the gap between 0 and 3 copies left is careful -2.7,
  margin-768 +30.3, history-n24 +33.1 / +26.0, belief-history-n24 +18.2, 64x2 +30.5, 128x3
  +31.3, 256x4 +50.7. Every network has the nuance; 256x4's larger gap rests on few decisions
  in the "0 left" cells (2-17 each), so it is not a finding yet.
- **Reading:**
  - **Capacity is not what limits strength.** 64x2 to 128x3 gained 0.08 against careful and
    17 ladder points, about the spread between two seeds of one config (0.06 here and in
    3.10); 256x4 gained nothing more, and every run sits within the references' band
    (careful 1.18-1.26, ladder 1229-1248).
  - **Bigger nets hold better beliefs, and the policy does not cash them in**: accuracy and
    both losses improve with each step of size while strength does not. The same pattern as
    3.8 and 3.10-3.12: the information reaches the trunk, the learning signal to act on it is
    the bottleneck. The bet that the beliefs pay off with room is not borne out at these sizes
    and lengths.
  - **Two confounds left open.** Every size used lr 3e-4; wider nets usually want less, and
    256x4 plateauing by a quarter of its run fits a learning rate too high for it as well as a
    ceiling. And 64x2 and 128x3 were still rising when they stopped.
- **Next:** a second seed of 64x2 and 128x3 (the one gain near the spread), as the sweep's
  plan says; then, if 128x3 holds, a run at a lower lr for 256x4 to tell a ceiling from a
  learning rate. These come after the training-speed work (Phase 2, speed at scale), whose
  exact speedups make them cheaper.

## 2026-12-25 · base.yml: belief heads and move history on, 4 players only (a decision, no run)

- **The change:** `configs/train/base.yml` trains with `belief: true, history: true` at
  `players: [4]`; `actions.TABLE_SIZES = (4,)` is the default for training and for `cambio eval`,
  `ladder`, `keep`, `kings` and `sample`. The engine and the network still handle 2 to 6
  players; older checkpoints load and can be measured at any size with `--sizes`.
- **Why:** the user's call. On the 64x2 net neither option added strength (entry below), but both
  do what they are for (better beliefs), and the bet is that a larger net trained longer has room
  to act on them; one table size keeps what it must learn simple. 2-4 player training showed no
  gain at 2-4, so this trades 2-6 coverage for simplicity, not for strength measured so far.
- **Reference at 4 players** (2,000 games vs careful): the 2-6 margin base 1.23, history-n24
  1.22 / 1.25, belief-n24 1.15 / 1.10, base-n24 1.14 / 1.22. Next: the scaling sweep (3.7)
  on this base, whose 64x2 run is the new 4-player reference.

## 2026-12-25 · belief heads, public move history, the keep check (ROADMAP 3.10-3.12): the beliefs are learned, the history helps them a little, neither makes a stronger player

- **Code:** `net.belief` (3.10): two auxiliary heads, each hidden card's class from its position
  token and each seat's total from the global token, trained on the true game
  (`encode.truth`, cross-entropy on cards the decider does not know, MSE on total / 10;
  `belief_coef` 0.5); never inputs. `net.history` (3.11): each slot token also carries the public
  move history: each seat's last 3 turns (deck or discard, kept or threw the draw, the value
  thrown, the power used, a king swap), its last slam and missed slam, how long each card has
  been where it is and how it got there, and which seats have looked at it since (`seen`, which
  follows the card; never what it is). `cambio keep` (3.12): at every decision where the player
  knows its whole hand and drew a card lower than its unique highest one, P(replace the high
  card) by how many copies of the high card's rank are still unplayed, standardized over the
  (high card, drawn card) cells, so only the copies differ.
- **Configs:** `configs/train/phase3/{base,belief,history,belief-history}-n24(-s1).yml`: the
  base (margin, 768 games, 500 iterations) at **2-4 players only**, seeds 0 and 1
  (belief-history one seed). Commits `5da83da`; the seed-1 belief and history runs `2983121`
  (a config rename only).
- **Strength** (2,000 games per size, ± 0.02-0.04 per size; ladder at 2-4 players, ± 7,
  `runs/n24-ladder.txt`):

  | run | n=2 | n=3 | n=4 | careful | heuristic | ladder |
  |---|---|---|---|---|---|---|
  | margin-768 (the base, trained at 2-6) | 1.10 | 1.21 | 1.23 | **1.18** | 2.01 | **1214** |
  | base-n24 | 1.09 | 1.13 | 1.14 | 1.12 | 1.99 | 1202 |
  | base-n24, seed 1 | 1.08 | 1.23 | 1.22 | 1.18 | 2.00 | 1212 |
  | belief-n24 | 1.11 | 1.17 | 1.15 | 1.15 | 2.01 | 1197 |
  | belief-n24, seed 1 | 1.07 | 1.13 | 1.10 | 1.10 | 1.93 | 1204 |
  | history-n24 | 1.09 | 1.17 | 1.22 | 1.16 | 1.93 | 1196 |
  | history-n24, seed 1 | 1.06 | 1.15 | 1.25 | 1.15 | 1.88 | 1196 |
  | belief-history-n24 | 1.05 | 1.19 | 1.12 | 1.12 | 1.95 | 1201 |

- **The beliefs** (top-1 accuracy on the cards the decider does not know, end of training):
  belief 14.8% / 13.9% (seeds 0, 1), belief + history **15.4%**, from ~8% at the start (about
  the most common card left); belief + history led belief alone at the same iteration through
  training (13.4% vs 12.5% at 188). Total loss 0.243 / 0.250 vs 0.226 with history.
- **The keep check** (3,000 games per size, n = 2-4, vs careful; P(replace the high card),
  standardized, `runs/keep24.txt`):

  | player | 3 copies left | 0 left | gap |
  |---|---|---|---|
  | careful | 84.0% | 83.9% | -0.1 |
  | margin-768 | 36.2% | 53.9% | +17.7 |
  | base-n24 / seed 1 | 44.4% / 35.8% | 67.8% / 50.4% | +23.4 / +14.6 |
  | belief-n24 / seed 1 | 36.0% / 45.8% | 59.1% / 66.7% | +23.1 / +20.9 |
  | history-n24 / seed 1 | 40.6% / 35.9% | 54.7% / 59.5% | +14.1 / +23.6 |
  | belief-history-n24 | 39.4% | 56.1% | +16.7 |

- **Reading:**
  - **Every network has learned the J nuance; careful has not.** All of them hold a high card
    more while copies of its rank are still to be played, and let it go once they are gone,
    by 15-24 points; careful's rule ignores the copies. The gap is about the same with and
    without belief heads or history (means: base 19, belief 22, history 19): the base already
    learned what the check measures.
  - **The beliefs are learned, and the history feeds them**: the trunk does build "what is that
    card probably", and reading the move history makes those guesses slightly better. But the
    policy does not turn them into wins: every variant is within the seed spread of the base
    (careful 1.10-1.18, the two plain base seeds alone 1.12 and 1.18; ladder 1196-1214, all
    below the 2-6 base). The king diagnostic (3.8) found the same: the information reaches the
    trunk, the learning signal to act on it is what is weak.
  - **Training at 2-4 players only did not help at 2-4 players**: the base trained at 2-6
    scores the same or better there (careful 1.18, ladder 1214 vs 1202 / 1212). The extra table
    sizes cost nothing, so the goal stays 2-6.
  - History costs ~35% of rollout speed (23k vs 36k decisions/s).
- **Decision:** `belief` and `history` stay in the code, off by default (checkpoints without
  them load as before); `cambio keep` stays as a behaviour check. base.yml unchanged (2-6
  players). Next: the scaling sweep (3.7), the one lever of the three not yet measured; the
  belief heads are worth re-trying on a larger net, where the trunk has more room for beliefs.

## 2026-12-25 · king-decision diagnostic (ROADMAP 3.8): the information reaches the cards, the signal to use it is weak; the king pointer is not kept

- **Code:** `cambio/eval/kings.py`, `cambio kings ckpt [--policy lower|value]`: plays the network
  in one seat against a careful field (n = 2, 4, 6) and at every king's swap records the two
  cards, the policy's P(swap), the value head's estimate after each option (read from the
  decider's view, so nothing is redealt), the global token after the input embedding and each
  layer, and the two card tokens' final states. Linear probes (5-fold) for "the looked-at card is
  lower" and for the difference. **The change tried:** `net.king_pointer`, the swap's logit also
  read from those two card tokens (CONFIRM += a(own token) + b(looked-at token)), as the network
  already scores "which card". **Configs:** `configs/train/phase3/king-pointer(-s1).yml` (base:
  margin, 768 games, seeds 0 and 1).
- **Where the information is** (1,500 games per size; P(swap) by the looked-at card vs its own):

  | model | lower | equal | higher | policy right | value head right | global token, layer 2 | card tokens |
  |---|---|---|---|---|---|---|---|
  | base-overlap-dc (win reward) | 99.9% | 100% | **99.7%** | 71% | 85% | 78% | 96% |
  | base-768 (win) | 99.8% | 100% | 99.8% | 67% | 79% | 69% | 92% |
  | margin-768 (the base) | 97.0% | 82% | **55%** | 84% | 75% | 88% | 95% |
  | king pointer | 88% | 46% | **18%** | 90% | 88% | 79% | 95% |
  | king pointer, seed 1 | 98% | 92% | **69%** | 79% | 82% | 72% | 97% |

  ("right": the policy or the value head's choice against "swap only for a lower card", equal
  cards left out; "global token" and "card tokens": probe accuracy for "lower", majority class
  61-67%; the input embedding probes at the majority class, as a control should.)
- **Strength** (2,000 games per size vs a careful field; ladder `runs/king-ladder.txt`, ± 5):

  | run | n=2 | n=3 | n=4 | n=5 | n=6 | careful | ladder |
  |---|---|---|---|---|---|---|---|
  | margin-768 | 1.10 | 1.21 | 1.23 | 1.17 | 1.30 | 1.20 | 1241 |
  | margin-768, seed 1 | 1.07 | 1.14 | 1.27 | 1.22 | 1.25 | 1.19 | 1235 |
  | king pointer | 1.07 | 1.19 | 1.22 | 1.17 | 1.26 | 1.18 | 1229 |
  | king pointer, seed 1 | 1.10 | 1.19 | 1.24 | 1.25 | 1.25 | 1.21 | 1228 |

  Overriding the decision outright (`--policy lower`) moves the base 1.202 -> 1.213, within noise:
  the decision is worth about 0.01.
- **Reading:**
  - The two card tokens hold the comparison almost perfectly (92-97%); the global token, which
    the swap logit is read from, holds it only partly (69-88%). With the win reward the policy
    swaps at every king; the margin reward got it halfway (55% for a higher card).
  - **The pointer gives the decision direct access to those card tokens, and it still is not
    learned reliably**: one seed learned it (18% for a higher card, the best of any network),
    the other did worse than the base (69%). The pointer is linear in the two tokens, where a
    linear probe reads "lower" at 96.5%, so what is missing is not the information or the
    capacity to route it: it is the learning signal. The decision is rare (about one in six
    games) and worth about 0.01, and PPO's per-decision signal in a game this lucky is too weak
    to settle it.
  - Strength unchanged or slightly lower (ladder -9 on average, near the spread).
- **Decision:** `king_pointer` stays in the code, off. `cambio kings` stays as the diagnostic. The
  lesson for the size question: here the bottleneck was the signal, not the size; the belief
  heads (3.10) attack exactly that (a dense, low-noise target every decision).

## 2026-12-25 · a rough ceiling (ROADMAP 3.9): careful with perfect sight wins 1.48 vs careful; the network covers ~40% of that gap

- **Code:** `cambio/agents/cheat.py`, `CheatAgent` (spec `cheat:base=careful[,careful's
  arguments]` or `cheat:base=x.pt`): its inner agent is shown every card in every hand (its own
  and every opponent's, always), never the deck's order. No training. Evaluation: 2,000 games
  per size on the shared deals.
- **Calling.** Careful's call thresholds were tuned for estimated totals. With exact ones,
  calling whenever it leads every opponent by at least `call_lead` points (`call_max=99`) is
  better: at 600 games per size, lead 1: 1.45, 2: 1.47, 3: 1.50, 4: 1.53, 5: 1.51, 7: 1.51
  (default thresholds: 1.39). Lead 4 is used below.
- **Results** (relative win rate, ± about 0.02 at n = 2 to 0.06 at n = 6):

  | player | field | n=2 | n=3 | n=4 | n=5 | n=6 | mean |
  |---|---|---|---|---|---|---|---|
  | careful | careful | 0.97 | 1.05 | 1.03 | 0.91 | 1.00 | 0.99 |
  | cheat (careful's calls) | careful | 1.09 | 1.26 | 1.46 | 1.48 | 1.52 | 1.36 |
  | **cheat (lead 4)** | careful | 1.34 | 1.43 | 1.46 | 1.59 | 1.58 | **1.48** |
  | margin-768 (the base, fair) | careful | 1.09 | 1.21 | 1.21 | 1.20 | 1.31 | 1.20 |
  | careful | base | 0.88 | 0.86 | 0.77 | 0.77 | 0.76 | 0.81 |
  | cheat (lead 4) | base | 1.28 | 1.21 | 1.22 | 1.36 | 1.42 | 1.30 |
  | the base's own network, shown every card | careful | 1.04 | 1.05 | 1.10 | 0.99 | 1.03 | 1.04 |

  (The base row is from the king diagnostic's run, 3,000 games per size; the last row at 600.)
- **Reading:**
  - Perfect sight is worth a lot even in a game this lucky, but far from everything: a careful
    player that sees every hand wins 1.48x its share against careful, not n times.
  - In a field of the base, careful scores 0.81, the base 1.00 and the cheater 1.30: the base
    has come about 40% of the way from careful to a careful cheater. And the cheater is
    careful's strategy with sight, not the best a player with sight could do, so the true
    perfect-information ceiling is higher: the headroom for a fair player is at least this.
  - Heads-up, the base (1.09 vs careful) already matches the cheater with careful's calls
    (1.09); the tuned cheater reaches 1.34, mostly by when it calls (its scores are much higher
    on both sides: it calls early, the moment it leads by 4). Sight pays most at big tables,
    where there are more hands to track.
  - A network shown every card plays worse (1.04): it never trained with full information.
- **Decision:** the cheater stays as a yardstick (`cheat:base=careful,call_max=99,call_lead=4`).
  There is real headroom left for a fair player, mostly at 4-6 players. Next (3.10, 3.11):
  belief heads and the public move history, aimed at exactly what a cheater sees and a fair
  player must infer.

## 2026-12-25 · decision-time search (ROADMAP 3.6): +0.02-0.04 vs careful at king swaps, 2.4x the play time

- **Code:** this PR (evaluated from frozen worktrees of the same code). **What changed:** `cambio/agents/search.py`, `SearchAgent` (spec
  `search:ckpt=x.pt[,worlds=8,depth=4,read=self,gate=…]`), plays as its network does except at
  the decisions it searches. There it scores each option on `worlds` determinizations (what the
  searcher knows is kept, every other card redealt, shared across options), plays `depth`
  decisions on with the network for every seat, and reads its share from the value head (or
  the result, if the game ended). The runner hands it the games (`bind`). Inference only, no
  training change.
- **Measured** against a careful field, 2,000 games per size on the shared deals; time is the
  whole evaluation (10,000 games, one process, while training ran beside it). Base
  (`base-overlap-dc`) unless noted:

  | search | decisions searched | value read from | mean | time |
  |---|---|---|---|---|
  | none (the network) | | | 1.131 | 20 s |
  | kings + calls (gate 0.05), 8 worlds, depth 0 | 4,952 | next actor | 1.113 | 65 s |
  | kings + calls, 8 worlds, to the end | 4,681 | result | 1.144 | 214 s |
  | kings + calls, 32 worlds, to the end | 4,586 | result | 1.146 | 572 s |
  | kings, 8 worlds, to the end | 1,721 | result | 1.161 | 128 s |
  | kings, 32 worlds, to the end | 1,681 | result | 1.155 | 336 s |
  | kings, 8 worlds, depth 4 | 1,688 | next actor | 1.131 | 49 s |
  | kings, 1 world, depth 0 | 1,693 | **searcher** | 1.142 | 32 s |
  | kings + calls, 1 world, depth 0 | 5,107 | searcher | 1.122 | 35 s |
  | kings, 8 worlds, depth 2 | 1,695 | searcher | 1.142 | 45 s |
  | **kings, 8 worlds, depth 4** | 1,693 | searcher | **1.170** | 50 s |
  | kings, 8 worlds, depth 8 | 1,703 | searcher | 1.152 | 58 s |
  | kings, 32 worlds, depth 4 | 1,685 | searcher | 1.151 | 100 s |

  The default (kings, 8 worlds, depth 4, value read from the searcher's view) on other models:

  | model | the network | with search | gain |
  |---|---|---|---|
  | base | 1.131 | 1.170 | +0.039 |
  | base, seed 1 | 1.074 | 1.093 | +0.020 |
  | batch 768 (3.1) | 1.162 | 1.187 | +0.025 |
  | base-768 (3.5) | 1.143 | 1.168 | +0.024 |
  | margin-768 (3.5, the new base) | 1.203 | 1.210 | +0.007 |
- **Reading:**
  - **The calls**: searching them cost what the king search gained, every time
    (1.142 -> 1.122 with the same king search). The network's own timing of Cambio calls is better
    than an 8-world estimate of it: a call ends the game, and the estimate of who is lowest is
    noisiest exactly there. Off by default (`gate` opts in).
  - **Whose view the value head reads** matters. Read from the seat about to act, which does not
    know the searcher's cards, depth 4 gained nothing (1.131). Read from the searcher's own view,
    it gained 0.04. Playing to the end avoids the question, but the playout noise swamps a
    two-point card difference.
  - **King swaps:** the network swaps 100% of the time. With the default search it swaps 77%
    when the card it saw is lower, 60% when equal and 42% when higher (vs careful at n = 2, 4, 6,
    1,500 games per size). That is better than the network, though still far from clean: an
    obviously bad swap still happens 42% of the time.
  - **Gain per compute:** +0.02 to +0.04 against careful on four win-reward models, for about
    2.4x the play time, and only about one decision in six games is searched. More
    worlds or deeper playouts did not add more. Search is not in the ladder (it rates checkpoints
    only), so the gain is measured against the careful field alone.
  - On the margin model (now the base) the gain is +0.007, within noise. Its value head predicts
    margin shares, so the search is ranking swaps by expected margin, which is not quite what
    decides a win. Whether that, or a better swap policy learned under the margin reward, is the
    reason is not separated here.
- **Decision:** `SearchAgent` defaults to kings only, 8 worlds, depth 4, `read=self`. Training is
  unchanged. Search is an option at play time, not part of the default agent: on the new base its
  gain is within noise. Next, if search is worth more: distill its king decisions back into the network (the
  network has the information since PR #7 but has not learned to use it), or use the value head
  for the swap directly.

## 2026-12-25 · reward variants (ROADMAP 3.5): the score-margin reward makes the stronger winner; base.yml uses it

- **Commit:** `9d209bb` (stamped). **What changed:** `reward:` picks what each seat earns at the
  end of a game, always as shares of 1, so the value head (a distribution over seats) and parity
  (1/n) stay as they were:
  - `win` (the old default): the win share, 1 to the lowest hand, split on a tie;
  - `rank`: the Borda share, the seats it beat, with ties counting half;
  - `margin`: softmax(-score / `margin_temp`), with temp 5. The lower its hand against the
    others, the more it earns, by how much and not only in what order.

  **Configs:** `configs/train/phase3/reward-{rank,margin}(-s1).yml` (base at 384 games, seeds 0
  and 1). Because margin led at 384, it was checked again at the 3.1 default:
  `base-768(-s1).yml` vs `reward-margin-768(-s1).yml`.
- **Strength, same seeds, 2,000 games per size** (relative win rate, a win counts the same under
  every reward; ladders `runs/phase3-ladder.txt` and `runs/phase3-768.txt`, ± 5):

  | run | n=2 | n=3 | n=4 | n=5 | n=6 | careful | ladder | vs heuristic |
  |---|---|---|---|---|---|---|---|---|
  | base (384), seeds 0 / 1 | | | | | | 1.13 / 1.07 | 1197 / 1190 | 2.29 / 2.20 |
  | rank | 0.95 | 1.09 | 1.06 | 1.02 | 1.07 | 1.04 | 1195 | 2.25 |
  | rank, seed 1 | 1.01 | 1.09 | 1.13 | 1.15 | 1.06 | 1.09 | 1206 | 2.31 |
  | margin | 1.03 | 1.12 | 1.12 | 1.13 | 1.05 | 1.09 | 1214 | 2.34 |
  | margin, seed 1 | 1.05 | 1.17 | 1.18 | 1.12 | 1.14 | 1.13 | 1222 | 2.40 |
  | base-768 | 1.05 | 1.13 | 1.13 | 1.15 | 1.25 | 1.14 | 1219 | 2.29 |
  | base-768, seed 1 | 1.06 | 1.19 | 1.22 | 1.17 | 1.32 | 1.19 | 1219 | 2.32 |
  | **margin-768** | 1.10 | 1.21 | 1.23 | 1.17 | 1.30 | **1.20** | **1238** | **2.45** |
  | **margin-768, seed 1** | 1.07 | 1.14 | 1.27 | 1.22 | 1.25 | **1.19** | **1233** | **2.44** |

  The ladder by size: margin-768 1174, 1227, 1260, 1266, 1263; base-768 1153, 1187, 1235, 1258,
  1261 (seed 0 of each).
- **Reading:**
  - **Margin** is the strongest winner on both batch sizes. On the ladder: 1214 and 1222 at 384
    (every other Phase 3 variant sits at 1205-1210), and 1238 and 1233 at 768 against base-768's
    1219 and 1219, or +16 on two seeds. Against the heuristic field it is the best of any run
    (2.44-2.45 vs 2.29-2.32 at 768). Against careful it ties or leads (1.20 and 1.19 vs 1.14
    and 1.19). The gain is largest heads-up and at three players, the weak sizes (ladder
    +21 and +40 at n = 2 and 3 on seed 0).
  - A plausible reason: the win share is all-or-nothing, so a seat that is far behind gets the
    same 0 whatever it does. The margin reward still rewards cutting a losing hand, and that
    signal is denser and still points toward being lowest when the game ends.
  - **Rank** is no better than win (1.04 and 1.09 on careful, 1195 and 1206 on the ladder):
    beating the seats in the middle is not what wins.
  - The run time is unchanged (35-40 min at 768).
- **Decision (flag for review):** `configs/train/base.yml` now trains with `reward: margin`
  (`margin_temp: 5`, not tuned). The code default stays `win`, so older configs mean what they
  did. The value head of a margin model predicts margin shares, not win probabilities. Search
  (3.6) still works with it, but its gain there is smaller (below).

## 2026-12-25 · exploitability proxy (ROADMAP 3.4): no model is measurably exploitable at 500 iterations

- **Commit:** `9d209bb` (stamped). **What changed:** `cambio exploit TARGET` trains a best response
  against a frozen agent: every other seat is the target, there are no snapshots, and
  `train_vs_x` is logged. It then scores the best response against a field of the target
  (`runs/exploit-<target>/exploit.json`). The best response starts from the target's own weights
  (`--init`; `--fresh` for random), so it begins at exactly 1.0 and anything above that is
  something it found. **Budget:** 500 iterations of base at 384 games
  (`configs/train/phase3/base-384.yml`), about 8 min each. Evaluation: 2,000 games per size.
- **Why not fresh:** a fresh best response learns only from its own seat, about a quarter of
  the decisions a self-play iteration gives. Against careful it reached only **0.80** after 500
  iterations (`runs/exploit-careful-fresh`), below parity with careful itself, while base
  reaches 1.13. That measures how undertrained the best response is, not how exploitable
  careful is.
- **Results** (the best response's relative win rate against a field of its target; per-size
  noise ± 0.02-0.05):

  | target | starts from | n=2 | n=3 | n=4 | n=5 | n=6 | mean |
  |---|---|---|---|---|---|---|---|
  | base | itself (1.0) | 1.04 | 1.06 | 1.04 | 1.04 | 1.02 | **1.04** |
  | base, seed 1 | itself | 1.02 | 0.99 | 1.05 | 0.95 | 0.99 | **1.00** |
  | pfsp (3.3) | itself | 1.01 | 1.01 | 1.06 | 0.97 | 1.10 | **1.03** |
  | exploiter (3.3) | itself | 0.98 | 0.96 | 1.03 | 1.03 | 0.97 | **0.99** |
  | batch 768 (3.1) | itself | 1.00 | 1.02 | 1.10 | 0.97 | 0.96 | **1.01** |
  | careful | base (1.13) | 1.04 | 1.17 | 1.22 | 1.22 | 1.20 | **1.17** |

- **Reading:**
  - The method can find an exploit when one exists. Against careful, a fixed heuristic, the best
    response gained 0.04 over where base started (1.13 to 1.17), mostly at 3-6 players.
  - Against the networks it finds almost nothing: 0.99-1.04, within about two standard errors of
    1.0. At this budget the self-play models are not measurably exploitable, and the proxy
    cannot rank the league variants. The league (3.3) was meant to make models harder to
    exploit, but there was little to remove.
  - The ceiling is the method, not proof of robustness: a best response gets 500 PPO iterations
    from its target's weights. A stronger probe would take longer, or a different
    architecture, or search.
- **Decision:** `cambio exploit` is the robustness check for later phases: the warm start is the
  default, and 500 iterations at 384 games is the reference budget.

## 2026-12-25 · league (ROADMAP 3.3): prioritized fictitious self-play and an exploiter; no gain, both off

- **Commit:** `abce034` (stamped). **What changed:** the league (`cambio/train/league.py`) keeps
  each snapshot's record against the learner: x, its head-to-head score (the learner's share in
  games against it, made comparable across table sizes, EMA 0.2).
  - `pfsp: p` picks opponents with weight (1-x)^p, so the snapshots that beat the learner come
    up more often. `0` (the default) picks uniformly, as before.
  - `exploiter_frac: f` trains a second network that plays only against the current main agent,
    on f x as many games again, with its own optimizer. Every `exploiter_every` iterations it
    joins the pool (`exploiter@N`) and restarts from the main weights. `0` is off.
  - The log line gains `league_x`, `league_x_min` and `league_hardest`, and with an exploiter,
    `exploiter_x`.

  **Configs:** `configs/train/phase3/pfsp(-s1).yml` (`pfsp: 2.0`) and `exploiter(-s1).yml`
  (`exploiter_frac: 0.25`, `exploiter_every: 50`), base at 384 games, seeds 0 and 1.
- **Strength, same seeds, 2,000 games per size** (vs a careful field; ladder `runs/phase3-ladder.txt`):

  | run | n=2 | n=3 | n=4 | n=5 | n=6 | mean | ladder | vs heuristic | train time |
  |---|---|---|---|---|---|---|---|---|---|
  | base | 1.03 | 1.09 | 1.14 | 1.19 | 1.20 | 1.13 | 1197 | 2.29 | 21.5 min |
  | base, seed 1 | 1.01 | 1.10 | 1.10 | 1.07 | 1.09 | 1.07 | 1190 | 2.20 | 19 min |
  | pfsp | 1.04 | 1.10 | 1.13 | 1.16 | 1.13 | 1.11 | 1205 | 2.21 | 18 min |
  | pfsp, seed 1 | 1.01 | 1.10 | 1.18 | 1.08 | 1.23 | 1.12 | 1208 | 2.24 | |
  | exploiter | 1.03 | 1.14 | 1.10 | 1.18 | 1.19 | 1.13 | 1208 | 2.26 | 20 min |
  | exploiter, seed 1 | 0.97 | 1.07 | 1.13 | 1.19 | 1.19 | 1.11 | 1208 | 2.26 | |

- **Reading:**
  - Neither is stronger: careful 1.11-1.13 against base's 1.07-1.13, and the ladder sits at the
    1205-1210 shared by every Phase 3 variant (3.2).
  - The pool is never far ahead of the learner. Over the last 100 iterations the hardest
    snapshot held the learner to x of about 0.22, against 0.31 on average, and the hardest one
    was always a recent `main@`. No exploiter snapshot was ever the hardest.
  - The exploiter's own score against main rose from 0.21 (first 100 iterations) to 0.30 (last
    100): it finds something in 50 iterations, but that does not carry over into a stronger main.
  - Robustness, the point of both, is measured directly in 3.4: a fresh best response against
    each model.
- **Decision:** both stay in the code, off by default (`pfsp: 0.0`, `exploiter_frac: 0.0`).

## 2026-12-25 · table-size curriculum (ROADMAP 3.2): no gain; off by default, worst size reported

- **Commit:** `abce034` (the Phase 3 stack; stamped). **What changed:** `size_curriculum: s`
  samples table sizes with weights (1-s)/5 + s x gap/total gap, where a size's gap is how far its
  smoothed log relative win rate (in-training evaluation vs careful, EMA 0.3) is behind the best
  size's. `0` (the default) samples uniformly, as before. Every evaluation now reports its worst
  size (`rel_worst`, and a line in `cambio eval`). **Configs:** `configs/train/phase3/curriculum(-s1).yml`
  (base at 384 games, `size_curriculum: 0.5`, seeds 0 and 1).
- **Strength, same seeds, 2,000 games per size** (relative win rate vs a careful field; ladder
  `runs/phase3-ladder.txt`, ± 5):

  | run | n=2 | n=3 | n=4 | n=5 | n=6 | mean | worst | ladder | ladder n=2 |
  |---|---|---|---|---|---|---|---|---|---|
  | base | 1.03 | 1.09 | 1.14 | 1.19 | 1.20 | 1.13 | 1.03 | 1197 | 1126 |
  | base, seed 1 | 1.01 | 1.10 | 1.10 | 1.07 | 1.09 | 1.07 | 1.01 | 1190 | 1119 |
  | curriculum | 1.05 | 1.11 | 1.15 | 1.17 | 1.12 | 1.12 | 1.05 | 1207 | 1135 |
  | curriculum, seed 1 | 0.98 | 1.11 | 1.16 | 1.13 | 1.15 | 1.11 | 0.98 | 1210 | 1116 |

- **Reading:**
  - The worst size is heads-up in every run, and the curriculum did not lift it (1.05 and 0.98
    vs 1.03 and 1.01; ladder 1135 and 1116 vs 1126 and 1119). The means are within the spread.
  - The ladder means are ~13 above the two base seeds, but every Phase 3 variant, the rank
    reward included, sits at 1205-1210, as did the 3.1 changes that did nothing (lr 1205, gae
    1204). The two base seeds look like the low end of that spread, not the variants like a gain.
  - Why it does not help: relative win rates are not comparable across sizes. Heads-up is always
    the lowest, so "behind the best size" always points at n=2 and 3. The weights drifted
    there (at iteration 500: 0.30, 0.31, 0.17, 0.11, 0.10), yet heads-up did not improve with
    up to 1.5 times its uniform share of games. What holds heads-up back is not how many games it gets.
- **Decision:** the curriculum stays in the code, off (`size_curriculum: 0.0`). The worst size is
  now in every evaluation and in the training log line.

## 2026-12-25 · PPO tuning (ROADMAP 3.1): 768 games per iteration becomes the default

- **Commit:** `d5161d0` (every run stamped: `cambio info runs/<name>`). **Configs:**
  `configs/train/tune/*.yml`, each `base.yml` with one change, 500 iterations unless noted:
  `lr` (linear decay to 0), `ent` (entropy 0.01 -> 0.001), `gae` (lambda 0.99), `batch` (768
  games per iteration), `long` (1,000 iterations), `net` (d_model 128, 3 layers), and
  `seed1` (base again, seed 1, to measure the run-to-run spread). The three changes ahead
  of that spread got a second seed (`-s1`).
- **Strength, same seeds, 2,000 games per size** (relative win rate vs a careful field;
  ladder from `runs/tune-ladder.txt` and `runs/tune-ladder-s1.txt`, ± 5):

  | run | n=2 | n=3 | n=4 | n=5 | n=6 | mean | ladder | vs heuristic | train time |
  |---|---|---|---|---|---|---|---|---|---|
  | base (`base-overlap-dc`) | 1.03 | 1.09 | 1.14 | 1.19 | 1.20 | 1.13 | 1197 | 2.29 | 21.5 min |
  | base, seed 1 | 1.01 | 1.10 | 1.10 | 1.07 | 1.09 | 1.07 | 1190 | 2.20 | 19 min |
  | lr decay | 1.01 | 1.04 | 1.15 | 1.10 | 1.03 | 1.07 | 1205 | 2.24 | 15 min |
  | gae 0.99 | 1.02 | 1.08 | 1.09 | 1.15 | 1.13 | 1.10 | 1204 | 2.26 | 16 min |
  | long (1,000 it) | 0.99 | 1.03 | 1.14 | 1.17 | 1.19 | 1.10 | 1193 | 2.14 | 44 min |
  | ent decay | 1.03 | 1.14 | 1.16 | 1.18 | 1.15 | 1.13 | 1223 | 2.35 | 19 min |
  | ent decay, seed 1 | 0.98 | 1.03 | 1.07 | 1.15 | 1.21 | 1.09 | 1200 | 2.23 | 16 min |
  | net 128x3 | 1.02 | 1.14 | 1.15 | 1.25 | 1.22 | 1.16 | 1216 | 2.33 | 43 min |
  | net 128x3, seed 1 | 1.05 | 1.13 | 1.16 | 1.11 | 1.28 | 1.15 | 1210 | 2.27 | 53 min |
  | **batch 768** | 1.06 | 1.10 | 1.20 | 1.18 | 1.28 | **1.16** | **1218** | 2.28 | 41 min |
  | **batch 768, seed 1** | 1.06 | 1.13 | 1.15 | 1.27 | 1.23 | **1.17** | **1217** | 2.28 | 38 min |

  Base itself rated 1197 in both ladders, so the two ladders agree.
- **Reading:**
  - The run-to-run spread is about 0.06 on the careful mean and about 7 ladder points
    (base vs base seed 1). `lr`, `gae` and `long` are inside it: no gain.
  - **Batch 768** is the only change that holds on both seeds: careful 1.16 and 1.17 (base
    1.13 and 1.07), ladder 1218 and 1217 (base 1197 and 1190), about +0.06 and +24. Its
    heads-up rate (1.06 on both seeds) is the best of any run, and heads-up has been the weak
    size since the first run. It costs double (the same 500 updates on twice the games), but
    `long` spends the same compute on twice the updates and gains nothing, so the gain comes
    from the larger batch and not from the extra compute.
  - **Net 128x3** gains about as much (1.16 and 1.15; ladder 1216 and 1210), also at double
    the cost (a slower update). Not taken in this round: one doubling at a time. It is the
    next thing to stack on batch 768 if a stronger base is worth four times the training time.
  - **Entropy decay** was the best run on its first seed (1223) and fell back to the spread on
    the second (1200, careful 1.09): not a reliable gain.
- **Decision:** `configs/train/base.yml` now plays 768 games per iteration (about 40 min a run
  on an M1 Pro). The Phase 3 ablations that follow (3.2-3.5) were queued before this decision
  and keep 384 games, so that they compare against `base-overlap-dc` and `tune-seed1`.
- **Fixed along the way:** `cambio ladder` keyed every file candidate by its stem, so every
  run's `latest.pt` was one ladder entry and `tune-ladder.json` kept only the last run (the
  printed table was right). Candidates are now named `run/stem`.

## 2026-12-24 · the in-training evaluation runs in the worker pool (ROADMAP 2.4)

- **What changed:** every `eval_every` iterations the evaluation is five tasks in the worker
  pool, one per table size (`ppo.eval_size`, the same `evaluate` with the same seeds per
  size), queued behind the next iteration's rollouts, so it plays while the learner updates.
  The iteration's record is written when its evaluation arrives (at most one iteration
  later), so `metrics.jsonl` keeps its format; `eval_s` is now the slowest task's own time.
  Training itself is unchanged, so no retraining.
- **Time** (40 iterations resumed from base-overlap-dc@500, against its own last 40):

  | | before | after |
  |---|---|---|
  | iteration with an evaluation | 3.64 s | **2.28 s** |
  | iteration without | 2.46 s | 2.35 s |
  | the evaluation's own time | 1.3 s (one process) | 0.38 s (five workers) |
  | per decision, whole iteration | 141 µs | 129 µs |

- **Reading:** the evaluation no longer costs anything. With packing (2.2) and the overlap
  (2.3), training costs ~130 µs per decision, against base's ~320 (rollouts + update over
  iterations 46-500, before the evaluation): **2.4x faster**, same strength. What is left is
  the update itself, ~90% of an iteration.

## 2026-12-24 · rollouts overlapped with the update, with decoupled PPO (ROADMAP 2.3)

- **Commits:** `afbf7c9` (overlap, run `base-overlap`), `93c3827` (+ decoupled PPO, run
  `base-overlap-dc`). **Config:** `configs/train/base.yml` unchanged, same seed as base-packed
  (the reference: same network).
  **What changed:** the workers play the next iteration's games with the pre-update weights
  while the learner updates, so the games are one update old. Plain PPO then measures its
  trust region from weights one update stale. Decoupled PPO (Hilton et al. 2021) measures it
  from the weights at the start of the update (one extra no-grad pass over the batch), and
  reweights each advantage by pi_prox / pi_behav, truncated at 1. Without lag it is plain PPO
  (tested). Both are on by default (`overlap`, `decoupled`).
- **Plain overlap drifts.** Median KL per update was 3x base-packed's (0.010 vs 0.003; 0.034
  over iterations 201-300, peaks of 0.19), with clip fraction 2-4x. The curve against careful
  trailed (0.56 vs 0.61 at 100), and it finished at **1.12** against a careful field (2,000
  games per size; base-packed 1.15). Not kept.
- **With decoupled PPO** KL is back to 0.004 (the lag itself: `lag_kl` 0.005 per update), and:

  | | base-packed | base-overlap-dc |
  |---|---|---|
  | whole run | 23.0 min | 21.5 min |
  | per decision: iteration | 169 µs | **142 µs** (-16%) |
  | per decision: update | 120 µs | 131 µs (the extra pass) |
  | learner waiting on rollouts | 40 µs | 2 µs |

  The run is only 7% shorter because its games were longer (more decisions). Per decision it
  is 16% faster: the rollouts are hidden, and the update is ~90% of the iteration now.
- **Strength, same seeds, 2,000 games per size** (relative win rate):

  | matchup | n=2 | n=3 | n=4 | n=5 | n=6 | mean | base-packed mean |
  |---|---|---|---|---|---|---|---|
  | vs heuristic field | 1.47 | 1.93 | 2.28 | 2.78 | 2.98 | **2.29** | 2.29 |
  | vs careful field | 1.03 | 1.09 | 1.14 | 1.19 | 1.20 | **1.13** | 1.15 |
  | careful in its field | 0.94 | 0.92 | 0.85 | 0.83 | 0.87 | 0.88 | 0.88 |
  | vs random field | 1.87 | 2.64 | 3.54 | 4.35 | 5.21 | **3.52** | 3.54 |

  Ladder @500: **1209** ± 5 (base-packed 1215, base 1212); heads-up 1149 ± 12 (1164, 1153).
  Checkpoints: 50: 993, 100: 1126, 150: 1163, 200: 1178, 250: 1198, 300: 1200, 350: 1208,
  400: 1203, 450: 1204, 500: 1209.
- **Reading:** same strength within noise (heads-up against careful 1.03 vs 1.07 is the
  largest gap, two standard errors on one seed; the ladder's heads-up rating does not
  confirm it). A modest gain now (16%), but it grows with the rollouts' share: bigger
  tables, more games per iteration, decision-time search. With the update ~90% of an
  iteration, the next speed-up has to come from the update itself.

## 2026-12-24 · the network attends only to card positions: same strength, half the time (ROADMAP 2.2)

- **Commit:** `d301156` (stamped: `cambio info runs/base-packed`). **Config:**
  `configs/train/base.yml` unchanged, run as `base-packed`, same seed as base.
  **What changed:** empty slots and absent seats are masked out of attention, and the trunk runs
  on the positions that hold a card, packed to the longest row of the batch (`skip_empty`). In
  base's games a decision has 13 card positions of 48 on average (25 at most), and no legal
  action points at an empty slot. Packing is the same function as masking (tested, gradients
  included); masking itself changes what the network computes, so it was retrained. Checkpoints
  saved before load with `skip_empty=False` and play as trained (base, base-v1, the ladder's
  milestones).
- **What else was tried, on one 4,096 minibatch on MPS** (fwd+bwd of the 2-layer trunk, 395 ms):
  float16 autocast 391 ms, bfloat16 423 ms, `torch.compile` 385 ms: no gain. Time is linear in
  the token count (33 tokens: 267 ms), so fewer tokens is the lever.
- **Time** (iterations 46-500, machine idle):

  | | base | base-packed |
  |---|---|---|
  | whole run | ~45 min | **23 min** |
  | update, per decision | 232 µs | 120 µs |
  | rollouts, per decision | 84 µs | 40 µs |
  | rollouts, decisions/s | ~14,000 | ~27,000 |
  | in-training evaluation | ~3.4 s | ~1.3 s |

  The update is still ~70% of an iteration (2.0 s of 2.8 s); rollouts 0.7 s.
- **Strength, same seeds as base, 2,000 games per size** (relative win rate):

  | matchup | n=2 | n=3 | n=4 | n=5 | n=6 | mean | base mean |
  |---|---|---|---|---|---|---|---|
  | vs heuristic field | 1.49 | 1.95 | 2.26 | 2.73 | 3.03 | **2.29** | 2.30 |
  | vs careful field | 1.07 | 1.16 | 1.15 | 1.17 | 1.19 | **1.15** | 1.15 |
  | careful in its field | 0.95 | 0.84 | 0.90 | 0.81 | 0.88 | 0.88 | 0.88 |
  | vs random field | 1.88 | 2.66 | 3.59 | 4.39 | 5.18 | **3.54** | 3.51 |

- **Ladder** (`runs/base-packed/ladder.json`, the gauntlet unchanged since base): base-packed@50:
  1040, 100: 1104, 150: 1169, 200: 1187, 250: 1187, 300: 1207, 350: 1219, 400: 1208, 450:
  1215, **500: 1215** (± 5; base@500 was 1212). The in-training curve against careful tracked
  base's within its noise throughout.
- **Reading:** same strength by every measure, at half the wall time. Packing is the default
  for new runs. Heads-up against careful is 1.07 again, so base's 1.07 was not one
  trajectory's luck. `runs/base` stays the reference run; base-packed is its equal.

## 2026-12-24 · where a training iteration's time goes (ROADMAP 2.1)

- **Commit:** `5606d93`. **Command:** `cambio profile --checkpoint runs/base/latest.pt
  --minibatch 1024,4096,16384` (base.yml: 384 games, 6 workers, 2 epochs), and once with fresh
  weights. M1 Pro (6 performance + 2 efficiency cores), torch 2.16, machine otherwise idle.
- **Per iteration at base@500** (24,000 decisions; games are 2.6x longer than at the start):

  | part | time | share |
  |---|---|---|
  | rollouts, 6 workers | 1.23 s (19,500 decisions/s) | 20% |
  | PPO update, MPS, minibatch 4096 | 4.54 s | 74% |
  | in-training evaluation (3.4 s every 10 iterations) | 0.34 s | 6% |

  With fresh weights (9,000 decisions): rollouts 0.51 s, update 1.71 s on MPS: the same split.
- **Rollouts: the network, not the engine.** One worker's share on one thread (4,000
  decisions, 0.80 s): forward pass **85%**, encoding 6%, `view` with legal actions 3%, sampling
  and recording 2%, engine steps **1.5%**, runner, GAE and setup 2%. Simulation (engine, view,
  encoding) is ~11% of rollouts, ~2% of an iteration. The forward pass is compute-bound: 190 µs
  per decision on one thread at any batch from 8 to 1,024 (370 µs alone), so larger inference
  batches would not help. Six workers reach 3.9x one worker.
- **The update: backward, and not kernel overhead.**

  | device | minibatch 1024 | 4096 | 16384 |
  |---|---|---|---|
  | CPU (8 threads) | 8.95 s | 8.40 s | 10.63 s |
  | MPS | 4.54 s | 4.55 s | **88.6 s** |

  Backward is 70-80% of it on either device, forward and loss 15-30%, the optimizer step,
  `.item()` reads and the move to the device 1-8% together. On MPS a minibatch takes time in
  proportion to its size (99 ms for 1,024, 380 ms for 4,096), so the cost is the arithmetic per
  sample, not per-kernel launches as the roadmap guessed. At 16,384 MPS collapses (22 s per
  minibatch, likely memory: attention activations for 16,384 x 49 tokens). MPS is the right
  device, at 4,096 or below.
- **Evaluation:** 600 games against careful, 32,000 decisions, 3.4 s: the network's own
  decisions 78% (one process), careful's 6%, engine and view 10%.
- **What follows** (ROADMAP Phase 2 re-ordered by these numbers):
  - **2.2, the update (74%)** stays first, with new suspects: the cost is per sample, so the
    attention path (`nn.TransformerEncoderLayer` takes its slow path in training; fused
    attention), half precision on MPS, `torch.compile`, and padding: every sample carries 48
    slot tokens, but a 2-player table uses 16 and the mean table 32.
  - **Overlapping rollouts with the update** (was 2.4) can hide all of the rollouts' 20%;
    moved before the evaluation (at most 6%, now 2.4, and it can ride on the same workers).
  - **Simulation** (2.5 encode from engine state, 2.6 native engine) is ~2% of an iteration:
    not worth it until inference gets much cheaper. Making the network cheaper per decision
    speeds rollouts, the update and the evaluation at once.
  - Training's `metrics.jsonl` now records `eval_s` and `iter_s` beside `rollout_s` and
    `update_s`, so every run shows the split.

## 2026-12-24 · base retrained: the network sees the king's card; scored against careful

- **Commit:** `2a33d61` (stamped: `cambio info runs/base`). **Config:** `configs/train/base.yml`
  unchanged except in-training evaluation now plays a `careful` field (`eval_opponent`).
  **What changed:** slot tokens mark the opponent card a black king showed (`S_LOOK`), so at the
  swap decision the network knows both cards. Every earlier checkpoint is invalid; the old run
  is kept as `runs/base-v1` (load it from commit `bb628c0`).
- **Time:** ~70 min, of which ~22 min at 1/15 speed while a full-screen game had the machine
  (iterations 1-45: under 1,000 decisions/s; 14,000/s once it closed). Otherwise as before.
- **Learning curve** (in-training, 120 games per size vs a careful field):

  ![base (retrained) learning curves](img/base2-curves.png)

- **Same seeds as base-v1, 2,000 games per size** (relative win rate):

  | matchup | n=2 | n=3 | n=4 | n=5 | n=6 | mean | base-v1 mean |
  |---|---|---|---|---|---|---|---|
  | vs heuristic field | 1.46 | 1.94 | 2.32 | 2.77 | 3.01 | **2.30** | 2.26 |
  | vs careful field | 1.07 | 1.18 | 1.14 | 1.16 | 1.23 | **1.15** | 1.14 |
  | careful in its field | 0.93 | 0.92 | 0.86 | 0.85 | 0.82 | 0.88 | 0.89 |
  | vs random field | 1.87 | 2.64 | 3.55 | 4.34 | 5.15 | **3.51** | 3.50 |

  Checkpoints vs a careful field: 200: 0.93, 300: 1.03, 400: 1.09, 500: 1.15.
- **Ladder** (`runs/base/ladder.json`; the milestones base-100/200/500 now name this run's files,
  so the gauntlet changed again; random, heuristic and careful are unchanged and careful lands
  at 1216, as before): base@50: 1004, 100: 1148, 150: 1157, 200: 1167, 250: 1193, 300: 1189,
  350: 1205, 400: 1210, 450: 1200, **500: 1212** (± 5; base-v1@500 was 1214).
- **King decisions** (base@500 in one seat vs careful, n = 2, 4, 6, 4,500 games; base-v1 run
  from its own commit on the same deals):

  | the card it looked at is ... than its own | decisions | new: swapped | base-v1: swapped |
  |---|---|---|---|
  | lower | 520 | 100% | 98% |
  | equal | 74 | 100% | 99% |
  | higher | 245 | **99%** | 99% |

  The network now has the information but has not learned to use it: it swaps almost always,
  even for a higher card. Overriding only that decision (swap only for a lower card) gains
  **+0.014** against a careful field (1.161 -> 1.175, 3,000 games per size, same deals): the
  mistake is real but small, so its learning signal is weak, which is why PPO has not fixed it.
- **Reading:**
  - Same strength as base-v1 overall (ladder 1212 vs 1214, every field within ±0.04), except
    heads-up against careful: **1.07 vs 0.98** (± 0.02), its first clear win at that size.
    Not attributable to the encoding: king decisions did not change, so it is more likely this
    run's trajectory. A second seed would tell (Phase 3).
  - It reaches strength faster early (base@50: 1004 vs 896; base@100: 1148 vs 1083), also
    possibly the trajectory.
  - **Not converged against careful.** The curve against the heuristic looked flat from
    iteration 200; against careful, the 2,000-game numbers keep rising (0.93 -> 1.03 -> 1.09 ->
    1.15 from 200 to 500), while the ladder moves only 1205 -> 1212 after 350. A longer run
    is worth trying; the careful field is the more sensitive gauge.
  - The king's swap is a decision PPO undervalues: rare and cheap. Candidates for Phase 3:
    more iterations, a bigger network, or decision-time search (3.6), which would get it right
    by looking ahead.

## 2026-12-24 · a careful heuristic (ROADMAP 1.3); the gauntlet gains `careful`

- **What:** `CarefulAgent` (`cambio/agents/careful.py`, `careful` on the command line): card
  counting, opponent tracking, a call threshold by table size, placements by expected gain,
  discard-to-slam. Tuned by grid search (`careful:key=value` on `cambio eval`), 800 games per
  size per point, against a heuristic field and a base@500 field.
- **How it got strong.** The first version (counting, tracking, tuned calls) reached only
  **1.6x** the heuristic. Neither call thresholds nor swap margins moved it (±0.05). Comparing
  behaviour with base@500 at a 4-player table of heuristics found the gap:

  | in one seat vs heuristics, n = 4 | base@500 | careful v1 | heuristic |
  |---|---|---|---|
  | cards left at the end | 1.83 | 2.63 | 2.85 |
  | slams per game | 2.18 | 1.37 | 1.15 |
  | ... of which on an opponent's discard | 1.53 | 0.91 | |
  | drawn cards swapped into a *known* slot | 0.64 | 1.33 | |

  The model learns its hand: it puts drawn cards into unknown slots, and every card it knows
  is a card it can slam when anyone discards a match. Valuing a known card (`know_bonus`, in
  points added to swapping into an unknown slot) took careful from 1.6 to **2.37**, with a
  plateau from 6 points up (in effect: while any own card is unknown, swap the drawn card into
  one, unless discarding it peeks at one). Discard-to-slam and twin slams add about 0.05.
  Thresholds re-tuned after: call at an estimated total <= 4 (n = 2..4) or <= 3 (n = 5, 6);
  requiring a lead over the best opponent's estimate never mattered and defaults to 0.
- **Result, 2,000 games per size on shared seeds** (relative win rate):

  | matchup | n=2 | n=3 | n=4 | n=5 | n=6 | mean |
  |---|---|---|---|---|---|---|
  | careful vs heuristic field | 1.52 | 2.05 | 2.34 | 2.84 | 3.19 | **2.39** |
  | base@500 vs heuristic field | 1.38 | 1.91 | 2.34 | 2.68 | 2.99 | 2.26 |
  | careful vs random field | 1.94 | 2.83 | 3.77 | 4.72 | 5.62 | **3.78** |
  | base@500 vs random field | 1.86 | 2.70 | 3.52 | 4.33 | 5.08 | 3.50 |
  | careful vs base@500 field | 0.96 | 0.92 | 0.83 | 0.85 | 0.86 | 0.89 |
  | base@500 vs careful field | 0.98 | 1.16 | 1.17 | 1.20 | 1.19 | **1.14** |

- **Ladder with `careful` added to the gauntlet** (this changes the scale: ratings before this
  entry are not comparable). Gauntlet: random 566, heuristic 1000, call<=4 1002, call<=9 993,
  **careful 1218** (1151 / 1199 / 1236 / 1250 / 1254 by n), base-100 1083, base-200 1178,
  base-500 1208 (1136 / 1164 / 1219 / 1266 / 1256). base checkpoints: 50: 896, 100: 1083,
  150: 1180, 200: 1182, 250: 1202, 300: 1200, 350: 1221, 400: 1216, 450: 1204, 500: 1214.
- **Reading:**
  - The careful player beats weak fields harder than the model does, and loses to the model
    head-to-head at 3-6 players (the model takes 1.14x its share at a table of careful
    players), level heads-up. The ladder, which averages over mixed tables, puts them level
    (1218 vs 1208). Strength here is not one number: the model is better at beating good
    players, careful at punishing bad ones. Report both views.
  - The learned agent does beat a good heuristic, but narrowly, and not at all heads-up:
    heads-up is the model's weak spot by every measure so far.
  - The model rediscovered on its own the rule that mattered most ("know your hand, slam on
    others' discards"), which the first hand-written player missed. Phase 5's behaviour report
    should look for more of these.
  - In-training evaluation still plays the old heuristic (`vs_heuristic_*` in metrics.jsonl);
    left as is so curves stay comparable. Ladder runs are where `careful` counts.
- **Engine:** `View.looked`, the opponent card a black king showed, while deciding whether to
  swap (careful uses it). **The network's encoding does not include it yet**: the model decides
  a king swap without knowing which card it looked at. Fixing that changes the encoding and
  invalidates checkpoints; proposed as its own change.

## 2026-12-24 · the rating ladder, first reading (base)

- **What:** `cambio ladder runs/base` (ROADMAP 1.2) with the gauntlet in `configs/ladder.yml`:
  random, the heuristic (anchor, 1000), the heuristic calling at <= 4 and at <= 9, and
  milestones base@100, base@200, base@500. Gauntlet calibrated on 3,000 games per table size;
  each checkpoint rated on 1,000 games per size against it. ~7 minutes.
- **Gauntlet** (Elo scale, per table size):

  | player | n=2 | n=3 | n=4 | n=5 | n=6 | mean |
  |---|---|---|---|---|---|---|
  | random | 607 | 553 | 569 | 558 | 546 | 567 ± 15 |
  | heuristic | 1000 | 1000 | 1000 | 1000 | 1000 | 1000 |
  | heuristic, call <= 4 | 1011 | 1001 | 1020 | 1017 | 1018 | 1014 ± 7 |
  | heuristic, call <= 9 | 988 | 1003 | 996 | 994 | 969 | 990 ± 7 |
  | base@100 | 992 | 1060 | 1088 | 1114 | 1118 | 1074 ± 6 |
  | base@200 | 1125 | 1161 | 1182 | 1211 | 1188 | 1173 ± 6 |
  | base@500 | 1124 | 1175 | 1205 | 1243 | 1231 | 1196 ± 6 |

- **base checkpoints:** 50: 905, 100: 1076, 150: 1160, 200: 1181, 250: 1187, 300: 1189,
  350: 1198, 400: 1195, 450: 1194, **500: 1206** (± 5 each; per size in `runs/base/ladder.json`).
  base@500 rated as a candidate (1206) agrees with base-500 calibrated inside the gauntlet (1196)
  within two standard errors, as it should.
- **Reading:**
  - Same story as the arena: most of the gain by iteration 150, then +45 points over the last
    350 iterations. No regression: the last checkpoint is the best.
  - 200 points over the heuristic means about 3:1 odds heads-up. The arena's 2.26x relative win
    rate against a field of heuristics translates to somewhat more (n = 6: a 49.8% share against
    five heuristics is ~280 points); the Luce model assumes strength is the same whoever else is
    at the table, and the model gains more against a table of heuristics than against a mixed
    one. Use the ladder to rank checkpoints and the arena for head-to-head questions.
  - The heuristic's call threshold barely matters (call <= 4 is +14, call <= 9 is -10): its
    weakness is elsewhere, which is what ROADMAP 1.3 is for.

## 2026-12-24 · base: the first full run, to convergence

- **Commit:** `1d3ef8f` (run started right after it). **Rules:** `standard`, deck-only draws.
- **Config:** `configs/train/base.yml` unchanged (perfect memory, n = 2..6, d=64 x 2 layers,
  384 games/iteration, PPO 2 epochs, league from iteration 10), all 500 iterations: 8.8M
  decisions in ~45 minutes on an M1 Pro, of which rollouts 11 min and the PPO update 32 min
  (the update is the bottleneck, not simulation: noted for ROADMAP phase 2).
- **Learning curve** (`cambio plot runs/base`; in-training evals are 120 games per size, so
  each point is noisy by about ±0.1):

  ![base learning curves](img/base-curves.png)

  Parity with the heuristic at iteration ~70, mean 2.0 by ~130, then a plateau: every
  evaluation from 190 to 500 lies between 2.1 and 2.35 (one dip to 1.84 at 380), while entropy
  keeps falling slowly (0.30 -> 0.21). It has converged *for this network and these
  hyperparameters*; more iterations will not buy much.
- **Checkpoints on shared seeds, 2,000 games per size vs a heuristic field** (relative win
  rate; ± one standard error: 0.02 at n = 2 up to 0.07 at n = 6):

  | checkpoint | n=2 | n=3 | n=4 | n=5 | n=6 | mean |
  |------------|-----|-----|-----|-----|-----|------|
  | 100 | 1.04 | 1.37 | 1.58 | 1.88 | 1.93 | 1.56 |
  | 200 | 1.37 | 1.76 | 2.06 | 2.49 | 2.64 | 2.07 |
  | 260 | 1.44 | 1.89 | 2.14 | 2.47 | 2.81 | 2.15 |
  | 300 | 1.42 | 1.85 | 2.21 | 2.56 | 2.79 | 2.17 |
  | 400 | 1.37 | 1.87 | 2.35 | 2.73 | 3.00 | 2.26 |
  | 440 | 1.36 | 1.80 | 2.19 | 2.59 | 2.83 | 2.15 |
  | **500** | 1.38 | 1.91 | 2.34 | 2.68 | 2.99 | **2.26** |

- **Final model (500) in detail:**

  | n | vs heuristic: win% | relative | its score | heuristic score | vs random: relative |
  |---|------|------|-----|------|------|
  | 2 | 69.1 | 1.38 | 6.5 | 9.9 | 1.86 |
  | 3 | 63.7 | 1.91 | 5.3 | 10.1 | 2.70 |
  | 4 | 58.4 | 2.34 | 4.8 | 9.9 | 3.52 |
  | 5 | 53.5 | 2.68 | 4.9 | 10.1 | 4.33 |
  | 6 | 49.8 | 2.99 | 4.9 | 10.3 | 5.08 |
  | mean | | **2.26** | | | **3.50** |

  For scale, the heuristic against random on the same seeds: 1.85 / 2.57 / 3.31 / 4.09 / 4.74,
  mean 3.31. So the model beats random by more than the heuristic does, at every size.
- **Reading:**
  - The model now *also* scores lower than the heuristic (about 5 vs 10), unlike base-trial at
    80 iterations, which won by timing its call while holding worse hands. It has learned to
    build low hands, not only when to call.
  - At six players it wins half its games against five heuristics. Heads-up is the weakest
    size (69% of games) and gained least after iteration 200 (1.37 -> 1.38): the first target
    for table-size balance (ROADMAP 3.2).
  - **Game-length spikes** (top right: 40 -> 70-80 decisions around iterations 75, 315 and
    480) are episodes where self-play drifts toward not calling Cambio: at checkpoint 480,
    1-6% of self-play games end on the turn cap with no call and players average 10-13 turns
    (vs 4.5-6 at checkpoints 300 and 500, where every game has a call). Each recovers within
    ~20 iterations, and the value loss rises with them. Self-play alone can wander; the ladder
    (1.2) will show whether these episodes cost strength against fixed opponents.
  - The value loss drifts up after iteration ~90 even as play improves; likely because games
    between sharper players are closer and harder to predict, not checked yet.
- **Next:** the rating ladder (ROADMAP 1.2), so checkpoints are ranked against each other and
  not only against one fixed heuristic; then a stronger heuristic (1.3), since the current one
  is now beaten 2.26x.

## 2026-12-24 · base-trial: does the pipeline learn?

- **Rules:** `standard`, deck-only draws (taking the top discard is not allowed).
- **Config:** `configs/train/base.yml` (perfect memory, n = 2..6, net d=64 x 2 layers, 384 games
  per iteration, PPO 2 epochs, league from iteration 10), 80 iterations, ~6 minutes on an M1 Pro
  (rollouts ~15k decisions/s on 6 workers; the PPO update on MPS is most of the wall time).
- **Learning curve** (relative win rate vs the heuristic, 120 games per size, during training):
  0.30 (it 10) -> 0.47 (30) -> 0.67 (50) -> 1.04 (70) -> 1.10 (80), still rising.
- **Final, 600 games per size vs a heuristic field:**

  | n | win% | relative | its score | heuristic score |
  |---|------|----------|-----------|-----------------|
  | 2 | 38.6 | 0.77 | 9.5 | 5.9 |
  | 3 | 32.9 | 0.99 | 9.7 | 7.8 |
  | 4 | 30.7 | 1.23 | 10.7 | 8.9 |
  | 5 | 24.7 | 1.24 | 10.7 | 9.2 |
  | 6 | 21.0 | 1.26 | 11.7 | 9.5 |
  | mean | | **1.10** | | |

- **Reading:** the pipeline learns, and fast: after 6 minutes the model beats the heuristic at
  4-6 players, is level at 3 and behind heads-up. It wins more than its share *while scoring
  worse on average*: it has learned that the goal is to be lowest when the game ends (when to
  call), not to minimise its hand. Heads-up is its weakest size: the first thing to watch in
  longer runs. (An earlier run with discard draws allowed reached 1.33; the rule was wrong and
  has been removed from the house ruleset.)
- **Next:** the full 500-iteration run; then the rating ladder (ROADMAP 1.2) so progress is
  measured against more than one fixed opponent.
