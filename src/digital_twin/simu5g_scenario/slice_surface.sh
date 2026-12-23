#!/bin/bash
# Runs a list of partition points inside the opp_env session; one JSON line per point is appended to the output file.
# Job file lines: class n_rb msg_bytes ues offered_mbps seed sim_seconds
# opp_env run simu5g-1.7.0 -c "bash slice_surface.sh jobs.txt out.jsonl 16"
JOBS=$1; OUT=$2; PAR=${3:-16}
HERE=$(cd "$(dirname "$0")" && pwd); export HERE OUT
# the patched build (header_fix.patch); set SIMU5G to run another one
export SIMU5G_ROOT=${SIMU5G:-$HOME/6g-sim-workspace/simu5g-1.7.0-headerfix}
cd "$SIMU5G_ROOT/simulations/nr/standalone" || exit 1
cp "$HERE/slicesurface.ini" .
point() { c=$1; n=$2; m=$3; u=$4; r=$5; s=$6; T=$7
  d=/dev/shm/ss_${c}_${n}_${r}_${s}; mkdir -p "$d"
  iv=$(python3 -c "print(f'{$m*8*$u/($r*1e6):.9f}')")
  ../../../bin/simu5g -u Cmdenv -f slicesurface.ini -c SliceSurface --seed-set="$s" --sim-time-limit="${T}s" --result-dir="$d" \
    "--**.numBands=$n" "--**.numerologyIndex=1" "--**.mac.schedulingDisciplineDl=\"PF\"" "--*.numUe=$u" "--*.server.numApps=$u" \
    "--*.server.app[*].messageLength=${m}B" "--*.server.app[*].sendInterval=exponential(${iv}s)" > "$d/log" 2>&1
  j=$(python3 "$HERE/summarise_vec.py" "$d/s.vec" "$r" "$m" "$T" 0.5)
  [ -z "$j" ] && j="{\"error\": \"$(grep -i -m1 error "$d/log" | tr -d '"' | cut -c1-150)\"}"
  echo "{\"cls\": \"$c\", \"n\": $n, \"seed\": $s, \"sim_s\": $T, \"r\": $j}" >> "$OUT"
  rm -rf "$d"; }
export -f point
xargs -P "$PAR" -L 1 bash -c 'point "$@"' _ < "$JOBS"
echo finished
