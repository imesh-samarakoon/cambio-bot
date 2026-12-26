#!/bin/zsh
# ROADMAP 3.7 scaling sweep: train every config in configs/train/<prefix>/ (seed 0 first, then
# the -s<n> seeds), score each against careful at the table size its config plays as soon as it
# finishes, then one ladder and the keep check beside the earlier references. A sweep is its
# directory: configs/train/sweep/ is the first (4 players, 2026-12-25), configs/train/sweep-1v1/
# the second (2 players, 6 turns of history). `make sweep [SWEEP=<prefix>]` starts it in the
# background, `make sweep-status` shows where it is, `make sweep-stop` stops it. Rerun to resume:
# finished nets (runs/<prefix>-<net>/done) are kept, an unfinished one restarts.
#
# The code runs from a detached worktree (../cambio-bot-sweep) made at main's commit when the
# sweep first starts, so work on main cannot change a sweep mid-way; its runs/ links to this
# checkout's runs/. It is reused on resume and removed when the sweep finishes.
#
# Environment (for a quick end-to-end check): SWEEP_PREFIX (the sweep: its configs' directory
# and its run names, default "sweep"),
# SWEEP_CONFIGS (the configs' directory under configs/train/, default the prefix),
# SWEEP_ITERS (override every net's iterations), SWEEP_GAMES (eval games, default 4000),
# SWEEP_LADDER_GAMES (default 1000), SWEEP_KEEP_GAMES (default 3000), SWEEP_NETS (default all),
# SWEEP_ANY_POWER (set: run on battery too; by default it waits for AC power).
set -u
REPO=${0:A:h:h}
WT=${REPO:h}/cambio-bot-sweep
PREFIX=${SWEEP_PREFIX:-sweep}
CFG=configs/train/${SWEEP_CONFIGS:-$PREFIX}
ALL=($REPO/$CFG/*.yml(N:t:r))
NETS=(${=SWEEP_NETS:-${ALL:#*-s<->} ${(M)ALL:#*-s<->}})   # seed 0 of every net, then the others
(( $#NETS )) || { echo "no configs in $CFG" >&2; exit 1; }
# the table size every config of the sweep trains at (its players: [n])
SIZE=$(sed -nE 's/^players: *\[([0-9]+)\].*/\1/p' $REPO/$CFG/$NETS[1].yml)
[[ -n $SIZE ]] || { echo "$CFG/$NETS[1].yml must train at one table size" >&2; exit 1; }
GAMES=${SWEEP_GAMES:-4000}
LOG=$REPO/runs/$PREFIX-queue.log
PY=$REPO/.venv/bin/python
mkdir -p $REPO/runs
echo $$ > $REPO/runs/$PREFIX.pid
caffeinate -dims -w $$ &            # the Mac stays awake while this runs (lid open)

say() { echo "$(date '+%F %T') $*" >> $LOG; }
wait_ac() { [[ -n ${SWEEP_ANY_POWER:-} ]] && return; while ! pmset -g batt | grep -q "AC Power"; do say "waiting for AC power"; sleep 60; done; }

if [[ ! -d $WT ]]; then
  git -C $REPO worktree add -q --detach $WT main || { say "could not make the worktree"; exit 1; }
  ln -s $REPO/runs $WT/runs
fi
cd $WT
C=($PY -m cambio.cli)               # run from the worktree: python -m puts it first on sys.path
# against careful at the sweep's size; written whole or not at all, so a stopped eval is redone
score() { $C eval $1 careful --games $GAMES --sizes $SIZE > $2.part && mv $2.part $2; }
EV=eval$SIZE-careful.txt
say "start: commit $(git rev-parse --short HEAD), nets $NETS, $SIZE players"

for n in $NETS; do
  r=runs/$PREFIX-$n
  if [[ ! -f $r/done ]]; then
    rm -rf $r; wait_ac
    say "train $n"
    extra=(); [[ -n ${SWEEP_ITERS:-} ]] && extra=(--iterations $SWEEP_ITERS)
    $C train --config $CFG/$n.yml --name $PREFIX-$n $extra \
      > runs/$PREFIX-$n.log 2>&1 && touch $r/done || { say "train $n FAILED (runs/$PREFIX-$n.log)"; exit 1; }
  fi
  if [[ ! -f $r/$EV ]]; then
    wait_ac; say "eval $n"
    score $r/latest.pt $r/$EV
  fi
done

REF=(runs/reward-margin-768/latest.pt runs/history-n24/latest.pt runs/history-n24-s1/latest.pt
     runs/belief-history-n24/latest.pt)
REF=(${^REF}(N))                    # the references present on this machine
SW=(runs/$PREFIX-${^NETS}/latest.pt)
for f in $REF; do
  [[ -f ${f:h}/$EV ]] || { say "eval ${f:h:t}"; score $f ${f:h}/$EV; }
done
say "ladder"
$C ladder $REF $SW --sizes $SIZE --games ${SWEEP_LADDER_GAMES:-1000} \
  --out runs/$PREFIX-ladder.json > runs/$PREFIX-ladder.txt 2>&1 || say "ladder FAILED"
say "keep"
$C keep careful $REF $SW --sizes $SIZE --games ${SWEEP_KEEP_GAMES:-3000} > runs/$PREFIX-keep.txt 2>&1 || say "keep FAILED"
cd $REPO
rm $WT/runs && git worktree remove $WT
rm -f runs/$PREFIX.pid
say "done"
