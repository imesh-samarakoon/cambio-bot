#!/bin/zsh
# `scripts/sweep-ctl.sh status|stop [prefix]`: where the scaling sweep is, or stop it (the queue,
# its training run and that run's worker processes). Used by `make sweep-status` / `sweep-stop`.
REPO=${0:A:h:h}
PREFIX=${2:-${SWEEP_PREFIX:-sweep}}
PIDF=$REPO/runs/$PREFIX.pid
running() { [[ -f $PIDF ]] && kill -0 $(<$PIDF) 2>/dev/null; }

case ${1:-status} in
status)
  running && echo "running (pid $(<$PIDF))" || echo "not running"
  [[ -f $REPO/runs/$PREFIX-queue.log ]] && tail -5 $REPO/runs/$PREFIX-queue.log
  for m in $REPO/runs/$PREFIX-net*/metrics.jsonl(N); do
    r=${m:h:t}; total=$(grep -m1 '^iterations' $REPO/configs/train/$PREFIX/${r#$PREFIX-}.yml | awk '{print $2}')
    [[ -s $m ]] || { echo "  $r: starting"; continue; }
    last=$(tail -1 $m | $REPO/.venv/bin/python -c 'import json,sys; d=json.loads(sys.stdin.read()); print(d["iter"], round(d.get("card_acc", 0), 3))')
    echo "  $r: iteration ${last% *} of $total, belief acc ${last#* }$([[ -f ${m:h}/done ]] && echo ', done')"
  done
  for e in $REPO/runs/$PREFIX-net*/eval<->-careful.txt(N); do
    k=${e:t}; k=${k#eval}; k=${k%-careful.txt}
    echo "  ${e:h:t} vs careful at $k: $(grep 'mean relative' $e | awk '{print $NF}')"
  done ;;
stop)
  running || { echo "not running"; exit 0; }
  q=$(<$PIDF)
  # every process under the queue (training, its workers, caffeinate), found before anything is
  # killed: once the queue is gone they belong to launchd and can no longer be traced to it
  tree() { local c; for c in $(pgrep -P $1); do echo $c; tree $c; done; }
  all=($(tree $q))
  kill $q $all 2>/dev/null
  sleep 2
  kill -9 $q $all 2>/dev/null
  rm -f $PIDF
  echo "stopped; \`make sweep\` resumes (finished nets are kept)" ;;
esac
