# Cambio: the rules as the engine plays them

The rules live in one place: `cambio/game/`. `rules.py` defines every knob, `presets/standard.yml`
sets them to the house ruleset below, and `engine.py` is the only code that applies them. A variant
is a preset or an override (`load_rules("standard", snap_owner_first=True)`, or
`cambio --rule snap_owner_first=true ...`), never a code change. The rule a test checks is named in
`tests/test_engine.py`.

## The house ruleset (`standard`)

**Deck and deal.** 52 cards and 2 jokers. Each player gets 4 face-down cards (slots 0–3 of up to
8) and looks once at their two closest cards (slots 0 and 1). One card is flipped to start the
discard pile.

**Values.** Red King −1, Joker 0, Ace 1, 2–10 face value, Jack / Queen / Black King 10. Lowest
total wins.

**A turn.** Draw the top card of the deck (never from the discard pile), then either

1. **swap** it for one of your face-down cards (the old card goes face up on the discard pile and
   triggers nothing), or
2. **discard** it, using its power if it has one and you want to:

| card        | power                                                                   |
|-------------|-------------------------------------------------------------------------|
| 7, 8        | look at one of your own cards                                           |
| 9, 10       | look at one opponent card                                               |
| J, Q        | blind switch: swap one of your cards with an opponent's, without looking |
| Black King  | look at one of your cards and one opponent's, then choose whether to swap |

**Slamming.** After each card lands on the discard pile, players may slam a card of the same rank
onto it: one of their own, which sheds it, or an opponent's, after which the slammer gives that
opponent one of their own cards. Only players who remember a matching card (anyone's) are
offered the slam. Only one card may be slammed per discard; the first correct slam takes it. A
wrong slam shows the card to everyone, returns it, and deals the slammer one penalty card face
down (hands can grow past 4). (Before 2026-12-27, the user's call, you could slam only your own
cards: the `classic` preset, which every earlier run played; see their stamps.)

**Calling Cambio.** Instead of a turn, call Cambio (not in the first round). Everyone else gets one
more turn, then all cards are scored. Lowest total wins; tied winners split the win.

## Assumptions the engine makes (please check)

The written rules leave these open; each is a knob in `Rules` with the default below.

| question | default | knob |
|---|---|---|
| Does a red King have a power? | No, only Black Kings | `powers` |
| Slam on "matching value" or rank? (J and Q are both 10) | Rank: a J matches only a J | `snap_match` |
| Who slams first when several can? | Random each time (reaction speed is luck). The `slam` preset: a player who knows a matching card of their own goes before anyone who would slam someone else's, random within each group | `snap_owner_first` |
| Are players asked to slam when they don't remember a match? | No: only players who remember a matching card are asked, so nobody gambles blind (much faster to simulate). The `slam-open` preset: everyone is asked every time, so a player may slam blind (to learn a card, say) | `snap_prompt: known` / `all` |
| When does the slam window open after a power? | After the power is used | engine |
| Can you slam an opponent's card? | Yes, then you give them one of yours (since 2026-12-27; the `classic` preset: no) | `snap_others` |
| Is the caller's hand protected from switches? | No | `lock_caller` |
| May you call Cambio in the first round? | No | `cambio_min_rounds` |
| Does the first flipped discard open a slam window? | No | engine |
| Ties | split the win | `tie` |
| A game that never ends | scored after 40 turns each | `max_turns_per_player` |
| Most cards in front of one player | 8 (no penalty card past that) | `max_hand` |
| Can a power be skipped? | Yes | `powers_optional` |

A variant lets players take the top discard instead of drawing (`allow_draw_discard: true`); a
taken card is public, and discarding it again uses no power (`powers_from_discard_draw`).

## Memory: perfect, or capped

A player's memory is the set of face-down cards they know. Every movement of face-down cards is
public, so a known card stays known when it is switched around. With perfect memory (the default)
a player never forgets. With a cap of *k* (`Game(..., memory=k)`, per seat, so capped and uncapped
players can share a table) a player who learns a new card while already remembering *k* must
choose one to forget, the new card included. The network has no hidden state of its own (no
RNN), so the cap really binds: what it knows is exactly what it chose to keep. Seeing the discard
pile's contents below the top card is a separate switch (`discard_counts` in a training config).

**Public move history** (ROADMAP 3.11) is another switch, on the network (`net.history`, on in `base.yml` since 2026-12-25): each
seat's last three turns (drew from the deck or the discard, or called; kept the card or threw it,
and the value thrown; which power it used, and whether a king swapped), how recently it slammed or
missed a slam, and for every slot how long its card has been there and how it got there (dealt,
kept from a draw, taken from the discard, moved by a power, given after a slam, a penalty card).
And for every card, which players have looked at it since it got where it is (the opening peek,
peeks, a king's look, a kept drawn card, a card taken from the discard or revealed by a wrong slam):
the table sees who lifts which card, never its value. The marks follow a card when it moves, as
memory does. With perfect memory they are exactly who remembers each card; under a cap a player
may have forgotten a card it is marked as having seen (nobody else can tell).
Everyone sees these moves, and it holds no card values, so a memory cap does not limit it: a
capped player with history still forgets card values, but remembers how the table has been played
recently (a fixed window, not the whole game). The engine always tracks it; a view carries it only
when asked (`Game.view(p, history=True)`).
