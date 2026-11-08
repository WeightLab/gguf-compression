#!/bin/bash
# One pod session from the controlling machine: create, upload the bundle, start pod_run.sh, watch, fetch, delete. Guards: the pod deletes itself
# after MAXH hours (pod_run.sh); here it is deleted at ALL_DONE, at MAXH + 15 min, when run.log has not grown for STALL_MIN
# minutes, when the script stops, or when the account balance falls under FLOOR dollars.
#   pod_session.sh NAME "GPU ID" MAXH [COMMUNITY|SECURE]
# Needs: runpodctl configured; BUNDLE_DIR with the bundle (pod_run.sh lists it); NTFY (URL, outside the repo) optional.
set -uo pipefail
NAME=$1; GPU=$2; MAXH=$3; CLOUD=${4:-COMMUNITY}
BUNDLE_DIR=${BUNDLE_DIR:?}; OUT=${OUT:?}; FLOOR=${FLOOR:-1.0}; STALL_MIN=${STALL_MIN:-30}
# the official template publishes ssh (22/tcp); a bare image with --ports found no machine on 2026-11-08
TEMPLATE=${TEMPLATE:-runpod-torch-v280}
KEY=$HOME/.runpod/ssh/runpodctl-ssh-key
mkdir -p $OUT; L=$OUT/session.log
log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a $L; }
note() { [ -n "${NTFY:-}" ] && curl -sS -d "$*" "$NTFY" > /dev/null 2>&1; true; }
bal() { runpodctl user 2>/dev/null | python3 -c "import json,sys; print(json.load(sys.stdin)['clientBalance'])"; }
log "start $NAME on $GPU ($CLOUD), max $MAXH h, balance \$$(bal)"
extra=(); [ "$CLOUD" = COMMUNITY ] && extra=(--public-ip)
runpodctl pod create --name "gqz-$NAME" --template-id "$TEMPLATE" --gpu-id "$GPU" --cloud-type $CLOUD "${extra[@]}" --container-disk-in-gb 50 \
  --env "{\"MAXH\":\"$MAXH\"}" --wait --wait-timeout 15m > $OUT/pod_create.json 2> $OUT/pod_create.err
rc=$?
ID=$(python3 -c "import json; print(json.load(open('$OUT/pod_create.json')).get('id',''))" 2>/dev/null)
[ -z "$ID" ] && ID=$(grep -oE '[a-z0-9]{14}' $OUT/pod_create.err | head -1)
if [ $rc != 0 ] || [ -z "$ID" ]; then
  log "create failed (exit $rc): $(head -c 300 $OUT/pod_create.err)"; [ -n "$ID" ] && runpodctl pod delete $ID > /dev/null 2>&1; exit 2
fi
T0=$(date +%s)
cleanup() { log "deleting $ID"; runpodctl pod delete $ID >> $L 2>&1; sleep 5; runpodctl pod list 2>/dev/null | grep -q $ID && log "WARNING: $ID still listed" || log "deleted"; }
trap cleanup EXIT
python3 - $OUT/pod_create.json > $OUT/pod_info.txt <<'PY'
import json, sys
p = json.load(open(sys.argv[1]))
print({k: p.get(k) for k in ("id", "costPerHr", "machineId", "gpuCount", "imageName")})
print({"machine": p.get("machine"), "ports": p.get("portMappings") or p.get("ports"), "ip": p.get("publicIp")})
PY
log "pod $ID: $(head -1 $OUT/pod_info.txt)"
IP=$(python3 -c "import json; p=json.load(open('$OUT/pod_create.json')); print(p.get('publicIp') or '')")
PORT=$(python3 -c "import json; p=json.load(open('$OUT/pod_create.json')); m=p.get('portMappings') or {}; print(m.get('22') or m.get(22) or '')")
if [ -z "$IP" ] || [ -z "$PORT" ]; then runpodctl ssh info $ID > $OUT/ssh_info.json 2>&1
  IP=$(python3 -c "import json; d=json.load(open('$OUT/ssh_info.json')); print(d.get('ip') or d.get('host') or '')" 2>/dev/null)
  PORT=$(python3 -c "import json; d=json.load(open('$OUT/ssh_info.json')); print(d.get('port') or '')" 2>/dev/null); fi
[ -z "$IP" ] && { log "no ssh address"; exit 3; }
S=(ssh -i $KEY -p $PORT -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o ServerAliveInterval=30 root@$IP)
for i in $(seq 1 20); do "${S[@]}" true 2> /dev/null && break; sleep 15; done
tar czf - -C $BUNDLE_DIR . | "${S[@]}" "mkdir -p /workspace/bundle && tar xzf - -C /workspace/bundle && ls /workspace/bundle" >> $L 2>&1 || { log "upload failed"; exit 4; }
"${S[@]}" "cd /workspace && MAXH=$MAXH nohup bash bundle/pod_run.sh > /workspace/pod_run.out 2>&1 < /dev/null &" || { log "start failed"; exit 5; }
log "started pod_run.sh"; note "Pod $NAME ($GPU) en marxa, màxim $MAXH h"
fetch() { "${S[@]}" "cd /workspace && tar czf - out pod_run.out" > $OUT/out.tgz 2>> $L && (cd $OUT && tar xzf out.tgz && rm out.tgz) && log "fetched"; }
last=0; still=0; why=""
while true; do
  sleep 120
  el=$(( $(date +%s) - T0 ))
  sz=$("${S[@]}" "stat -c %s /workspace/out/run.log 2>/dev/null; grep -c ALL_DONE /workspace/out/run.log 2>/dev/null; pgrep -f pod_run.sh > /dev/null && echo up" 2>/dev/null | tr '\n' ' ')
  b=$(bal)
  log "t=${el}s log/done/up: $sz balance \$$b"
  case "$sz" in *" 1 "*) why="done"; break;; esac
  [ -n "$b" ] && python3 -c "import sys; sys.exit(0 if float('$b') < $FLOOR else 1)" && { why="balance under \$$FLOOR"; break; }
  [ $el -gt $(( MAXH * 3600 + 900 )) ] && { why="time limit"; break; }
  case "$sz" in *up*) ;; *) why="pod_run.sh stopped"; break;; esac
  cur=${sz%% *}
  if [ "$cur" = "$last" ]; then still=$((still + 2)); else still=0; last=$cur; fi
  [ $still -ge $STALL_MIN ] && { why="log still for $STALL_MIN min"; break; }
done
log "end: $why after $(( ($(date +%s) - T0) / 60 )) min"
fetch
note "Pod $NAME acabat ($why), $(( ($(date +%s) - T0) / 60 )) min, saldo \$$(bal)"
