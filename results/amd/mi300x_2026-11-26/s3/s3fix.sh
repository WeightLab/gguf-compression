#!/bin/bash
for i in $(seq 60); do fuser /var/lib/dpkg/lock-frontend > /dev/null 2>&1 || break; sleep 5; done
apt-get install -y -qq python3-venv > /root/g/apt_venv.log 2>&1; echo "apt exit $?"
python3 -c "import ensurepip" && echo ensurepip-ok
rm -rf /root/x/venv; mkdir -p /root/g/out3/attempt1; mv /root/g/out3/*.log /root/g/out3/attempt1/ 2>/dev/null
cd /root/g/repo; tmux kill-session -t =s3; tmux new-session -d -s s3 "bash results/amd/run_amd_s3.sh > /root/g/s3.out 2>&1"; tmux ls
