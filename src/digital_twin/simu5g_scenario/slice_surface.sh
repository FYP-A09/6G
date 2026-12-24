#!/bin/bash
# Runs a list of partition points inside the opp_env session; one JSON line per point is appended to the output file.
# Job file lines: class n_rb msg_bytes ues offered_mbps seed sim_seconds
# opp_env run simu5g-1.7.0 -c "bash slice_surface.sh jobs.txt out.jsonl 16"
JOBS=$1; OUT=$2; PAR=${3:-16}
HERE=$(cd "$(dirname "$0")" && pwd); export HERE OUT
# VARIANT selects the simulated network: base, burst (on/off arrivals, 20 ms bursts at twice the mean rate, the pauses set for the same mean load),
# slot (15 kHz subcarriers: 1 ms slots) or maxci (maximum-C/I scheduler instead of proportional fair).
export VARIANT=${VARIANT:-base}
# the patched build (header_fix.patch); set SIMU5G to run another one
export SIMU5G_ROOT=${SIMU5G:-$HOME/6g-sim-workspace/simu5g-1.7.0-headerfix}
cd "$SIMU5G_ROOT/simulations/nr/standalone" || exit 1
cp "$HERE/slicesurface.ini" .
point() { c=$1; n=$2; m=$3; u=$4; r=$5; s=$6; T=$7
  d=/dev/shm/ss_${VARIANT}_${c}_${n}_${r}_${s}; mkdir -p "$d"
  iv=$(python3 -c "print(f'{$m*8*$u/($r*1e6):.9f}')")
  mu=1; sched=PF; extra=()
  case $VARIANT in
    burst) off=$(python3 -c "print(f'{0.02+$iv:.9f}')"); iv=$(python3 -c "print(f'{$iv/2:.9f}')")     # a burst opens with a packet, so 1 + 20 ms/iv packets per cycle
           extra=("--*.server.app[*].typename=\"UdpBasicBurst\"" "--*.server.app[*].chooseDestAddrMode=\"once\""
                  "--*.server.app[*].burstDuration=exponential(20ms)" "--*.server.app[*].sleepDuration=exponential(${off}s)");;
    slot) mu=0;;
    maxci) sched=MAXCI;;
  esac
  ../../../bin/simu5g -u Cmdenv -f slicesurface.ini -c SliceSurface --seed-set="$s" --sim-time-limit="${T}s" --result-dir="$d" \
    "--**.numBands=$n" "--**.numerologyIndex=$mu" "--**.mac.schedulingDisciplineDl=\"$sched\"" "--*.numUe=$u" "--*.server.numApps=$u" \
    "--*.server.app[*].messageLength=${m}B" "--*.server.app[*].sendInterval=exponential(${iv}s)" "${extra[@]}" > "$d/log" 2>&1
  j=$(python3 "$HERE/summarise_vec.py" "$d/s.vec" "$r" "$m" "$T" 0.5)
  [ -z "$j" ] && j="{\"error\": \"$(grep -i -m1 error "$d/log" | tr -d '"' | cut -c1-150)\"}"
  echo "{\"cls\": \"$c\", \"n\": $n, \"seed\": $s, \"sim_s\": $T, \"r\": $j}" >> "$OUT"
  rm -rf "$d"; }
export -f point
xargs -P "$PAR" -L 1 bash -c 'point "$@"' _ < "$JOBS"
echo finished
