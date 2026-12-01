#!/usr/bin/env bash
# usage: bash tools/card181/run.sh <seconds> <command...>   capped Crafter run (CHARTER rule 5) in the poetry venv that has crafter
set -euo pipefail
T=$1; shift
cd "$(dirname "$0")/../.."
V="$HOME/.cache/pypoetry/virtualenvs/worldmodel-iVGTe5yi-py3.13"
export GPU_FRAC=${GPU_FRAC:-0.5}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
export PYTHONPATH="$PWD/tools/card197:$PWD/tools/card196:$PWD/tools/card195:$PWD/tools/card194:$PWD/tools/card193:$PWD/tools/card192:$PWD/tools/card191:$PWD/tools/card190:$PWD/tools/card189:$PWD/tools/card188:$PWD/tools/card187:$PWD/tools/card186:$PWD/tools/card185:$PWD/tools/card184:$PWD/tools/card183:$PWD/tools/card182:$PWD/tools/card181${PYTHONPATH:+:$PYTHONPATH}"
exec timeout "$T" systemd-run --user --scope -q -p MemoryMax=${MEMMAX:-8G} -p MemorySwapMax=0 -p CPUQuota=${CPUQ:-800}% \
  nice -n 10 bin/prun env PATH="$V/bin:$PATH" "$@"
