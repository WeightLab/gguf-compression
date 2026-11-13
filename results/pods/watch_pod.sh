#!/bin/bash
# pgrep pattern [p]od_run[.]sh: a bare pod_run.sh matched the remote shell running the check, so a stopped script read
# as up and the 2026-11-13 session QC pod idled 47 min until the stall rule.
# Watch a running pod to its end, then fetch its results and delete it. Used by pod_session.sh, and on its own to take
# over a pod whose session stopped. Ends at ALL_DONE in run.log, when pod_run.sh stops, at T0 + MAXH h + 15 min, when
# nothing in /workspace/out (run.log, build logs) has grown, or the pod has not answered, for STALL_MIN minutes (a slow build once looked stalled), or when the account balance falls under FLOOR dollars.
#   watch_pod.sh ID IP PORT OUT T0_EPOCH MAXH   (FETCH_TIMEOUT: seconds for the final fetch, default 600)
set -uo pipefail
ID=$1; IP=$2; PORT=$3; OUT=$4; T0=$5; MAXH=$6; FLOOR=${FLOOR:-1.0}; STALL_MIN=${STALL_MIN:-30}
KEY=$HOME/.runpod/ssh/runpodctl-ssh-key; L=$OUT/session.log; mkdir -p $OUT
log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a $L; }
note() { [ -n "${NTFY:-}" ] && curl -sS -d "$*" "$NTFY" > /dev/null 2>&1; true; }
bal() { runpodctl user 2>/dev/null | python3 -c "import json,sys; print(json.load(sys.stdin)['clientBalance'])"; }
S=(ssh -n -i $KEY -p $PORT -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o LogLevel=ERROR root@$IP)
cleanup() { log "deleting $ID"; runpodctl pod delete $ID >> $L 2>&1; sleep 5; runpodctl pod list 2>/dev/null | grep -q $ID && log "WARNING: $ID still listed" || log "deleted"; }
trap cleanup EXIT
log "watching $ID ($IP:$PORT), started $(date -u -d @$T0 +%T), max $MAXH h"
last=0; still=0; why=""
while true; do
  el=$(( $(date +%s) - T0 ))
  st=$(timeout 60 "${S[@]}" "s=\$(du -sb /workspace/out 2>/dev/null | cut -f1); d=\$(grep -c ALL_DONE /workspace/out/run.log 2>/dev/null); pgrep -f \"[p]od_run[.]sh\" > /dev/null && u=up || u=down; echo \${s:-0} \${d:-0} \$u" 2>/dev/null | tr '\n' ' ')
  b=$(bal)
  log "t=${el}s size/done/state: $st balance \$$b"
  read -r cur done state <<< "$st"
  [ "${done:-0}" -ge 1 ] 2>/dev/null && { why="done"; break; }
  [ -n "$b" ] && python3 -c "import sys; sys.exit(0 if float('$b') < $FLOOR else 1)" && { why="balance under \$$FLOOR"; break; }
  [ $el -gt $(( MAXH * 3600 + 900 )) ] && { why="time limit"; break; }
  [ "${state:-}" = down ] && { why="pod_run.sh stopped"; break; }
  # an unreachable pod (no answer, cur empty) counts as still: until 2026-11-13 it reset the count, so a pod that stopped
  # answering ran to the time limit
  if [ -z "${cur:-}" ] || [ "$cur" = "$last" ]; then still=$((still + 2)); else still=0; last=$cur; fi
  [ $still -ge $STALL_MIN ] && { why="log still or pod unreachable for $STALL_MIN min"; break; }
  sleep 120
done
log "end: $why after $(( ($(date +%s) - T0) / 60 )) min"
timeout ${FETCH_TIMEOUT:-600} "${S[@]}" "cd /workspace && tar czf - out pod_run.out" > $OUT/out.tgz 2>> $L && (cd $OUT && tar xzf out.tgz && rm out.tgz) && log "fetched" || log "fetch failed"
note "Pod $ID acabat ($why), $(( ($(date +%s) - T0) / 60 )) min, saldo \$$(bal)"
