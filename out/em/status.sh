#!/bin/bash
# Status of the running simulations on this machine (Mac or GPU box), read-only: status.sh [SECONDS]
# Speed is measured over SECONDS (default 60): model ms per wall s of each run and of all together.
cd "$(dirname "$0")/../.."; W=${1:-60}
logs() { find out/em -name '*.log' -mmin -2 -size +1k; }
pos() { tail -c 400 "$1" | tr '\r' '\n' | grep -a "Model time" | tail -1 | sed 's/.*Model time: \([0-9.]*\) ms.*/\1/' | grep . || grep -ao "Epoch [0-9]*/" "$1" | tail -1 | tr -dc 0-9 | awk '{print $1*500}'; }   # GPU logs: blocks of 500 ms
blk() { grep -ao "Epoch [0-9]*/[0-9]* done" "$1" | tail -1; }
L=$(logs); A=(); for f in $L; do A+=("$(pos $f)"); done; sleep $W; i=0; T=0
echo "== $(date '+%d.%m %H:%M:%S')"
for f in $L; do b=$(pos $f); a=${A[$i]}; i=$((i+1))
  v=$(echo "${a:-x} ${b:-x} $W" | awk '$1!="x" && $2!="x" {printf "%.1f", ($2-$1)/$3}')
  echo "$(basename $f): $(blk $f), speed ${v:-not shown} model ms per s$(grep -aq 'Traceback' $f && echo '  ** FAILED **')"; T=$(echo "$T ${v:-0}" | awk '{print $1+$2}'); done
echo "all together: $T model ms per s"
if command -v nvidia-smi > /dev/null; then nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw --format=csv,noheader; free -g | sed -n 2,3p
else sysctl vm.swapusage; memory_pressure | tail -1; fi
ps -axo pid,rss,%cpu,etime,command | grep "[p]ython.* \(replay_scaled\|cortex_probe\).py" | awk '{printf "pid %s  memory %.1f GB  cpu %s%%  running %s\n", $1, $2/1048576, $3, $4}'
