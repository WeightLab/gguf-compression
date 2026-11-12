#!/bin/bash
# Retry pod_session.sh over a list of GPUs, cheapest first, every WAIT seconds for up to TRIES rounds, until one pod is
# created (pod_session.sh exits 2 only when creation fails). Same environment as pod_session.sh.
#   pod_retry.sh NAME MAXH "GPU ID|CLOUD" ...
set -uo pipefail
NAME=$1; MAXH=$2; shift 2; WAIT=${WAIT:-600}; TRIES=${TRIES:-12}
D=$(dirname "$0")
for t in $(seq 1 $TRIES); do
  for x in "$@"; do IFS='|' read g c <<< "$x"; tag=$(echo "$g" | tr -cd 'A-Za-z0-9' | tail -c 8)
    OUT=$OUT_BASE/${NAME}_${tag}_${c,,} bash $D/pod_session.sh "${NAME}_${tag}" "$g" $MAXH $c; rc=$?
    echo "[$(date -u +%FT%TZ)] round $t $g $c: session exit $rc"
    [ $rc = 2 ] || exit $rc
  done
  sleep $WAIT
done
echo "no pod created after $TRIES rounds"; exit 2
