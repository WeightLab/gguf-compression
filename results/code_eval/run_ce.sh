#!/bin/bash
# Code tests of one model with the settings autotune chose (section 90 onward; the same script before and after
# re-encoding): perplexity on Flask's source (and the logits saved for a later KLD), six fixed coding prompts, HumanEval
# pass@1, through llama-server of our build.
#   env B=<build dir> M=<model> AT_DIR=<autotune --out dir of this model> CE=<code_eval.py> W=<work dir for inputs>
#       O=<out dir> TAG=<name> COMMIT=<repo commit> [BASE_KLD=<file to write, or to compare with if KLD=1>] bash run_ce.sh
set -uo pipefail
B=${B:?}; M=${M:?}; AT_DIR=${AT_DIR:?}; CE=${CE:?}; W=${W:?}; O=${O:?}; TAG=${TAG:?}; COMMIT=${COMMIT:?}
TK=$HOME/cuda-12.6; [ -d $TK ] && export PATH=$TK/bin:$PATH LD_LIBRARY_PATH=$TK/lib64:${LD_LIBRARY_PATH:-}
mkdir -p $O $W
FLASK=ab8149664182b662453a563161aa89013c806dc9   # pallets/flask tag 3.1.0, BSD-3-Clause
HEVAL=b9453e8f1865df0a0057a1383767caa400acfbcf   # openai/human-eval, MIT
# sha256 prefixes of the inputs as built in section 91 (run_ce.log); a mismatch stops the run (pinned 2026-11-14)
FLASK_SHA=${FLASK_SHA:-7a835856938dcd45}; HEVAL_SHA=${HEVAL_SHA:-b796127e635a67f9}
{
echo "$(date -u +%FT%TZ) $TAG; repo commit $COMMIT; libggml-cuda $(sha256sum $B/bin/libggml-cuda.so | cut -c1-16); $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader); $(sha256sum $M | cut -c1-16) $(basename $M)"
if [ ! -s $W/code_flask.txt ]; then
  curl -sSL https://codeload.github.com/pallets/flask/tar.gz/$FLASK | tar -xz -C $W
  ( cd $W/flask-$FLASK && for f in $(find src/flask -name '*.py' | sort); do echo "# file: $f"; cat $f; echo; done ) > $W/code_flask.txt
fi
[ -s $W/HumanEval.jsonl.gz ] || curl -sSL -o $W/HumanEval.jsonl.gz https://github.com/openai/human-eval/raw/$HEVAL/data/HumanEval.jsonl.gz
fs=$(sha256sum $W/code_flask.txt | cut -c1-16); hs=$(sha256sum $W/HumanEval.jsonl.gz | cut -c1-16)
echo "code_flask.txt $fs ($(wc -c < $W/code_flask.txt) bytes); HumanEval.jsonl.gz $hs"
[ "$fs" = $FLASK_SHA ] && [ "$hs" = $HEVAL_SHA ] || { echo "FATAL: inputs differ from the pinned sha256 ($FLASK_SHA, $HEVAL_SHA)"; exit 1; }
ARGS=$(sed -n 's/.*llama.cpp arguments //p' $AT_DIR/best_plain.env); ENVS=$(grep -v '^#' $AT_DIR/best_plain.env | tr '\n' ' ')
echo "settings from autotune: $ARGS; env: ${ENVS:-none}"
KL=(--kl-divergence-base ${BASE_KLD:-$O/base.kld}); [ "${KLD:-0}" = 1 ] && KL+=(--kl-divergence)
# exit status: 1 if a step failed (until 2026-11-13 it was always 0, and with the server down the tests ran anyway and
# recorded every HumanEval problem as a failed request)
fail=0
t0=$(date +%s); env $ENVS $B/bin/llama-perplexity -m $M $ARGS -fa on -f $W/code_flask.txt -c 2048 --chunks 16 "${KL[@]}" > $O/ppl.out 2> $O/ppl.err; rc=$?
echo "perplexity: exit $rc, $(( $(date +%s) - t0 )) s, $(grep -h -o -E 'Final estimate: PPL = [0-9.]* \+/- [0-9.]*|Mean PPL\(Q\) *: *[0-9.]* *± *[0-9.]*' $O/ppl.out $O/ppl.err | head -1)$(grep -h -m1 -o 'Mean    KLD: *[0-9.]*' $O/ppl.out)"; [ $rc = 0 ] || fail=1
env $ENVS $B/bin/llama-server -m $M $ARGS -fa on -c 4096 -np 1 --host 127.0.0.1 --port 8090 > $O/server.out 2> $O/server.err & SRV=$!
up=0; for i in $(seq 1 120); do curl -sf http://127.0.0.1:8090/health > /dev/null && { up=1; break; }; sleep 5; done
echo "server: $(curl -s http://127.0.0.1:8090/health)"
if [ $up = 1 ]; then
  python3 $CE prompts --server http://127.0.0.1:8090 --out $O/prompts > $O/prompts.log 2>&1; rc=$?; echo "prompts: exit $rc"; [ $rc = 0 ] || fail=1
  t0=$(date +%s); python3 $CE humaneval --server http://127.0.0.1:8090 --data $W/HumanEval.jsonl.gz --out $O/humaneval > $O/humaneval.log 2>&1; rc=$?
  echo "humaneval: exit $rc, $(( $(date +%s) - t0 )) s, $(tail -1 $O/humaneval.log)"; [ $rc = 0 ] || fail=1
else
  echo "server: not up after 600 s (server.err); prompts and HumanEval not run"; fail=1
fi
kill $SRV; wait $SRV 2>/dev/null
echo CE_DONE
exit $fail
} 2>&1 | tee -a $O/run_ce.log
