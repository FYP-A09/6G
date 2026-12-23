# the paper's load sweep (50 RB, 15 kHz, MAXCI, periodic 1000 B), points in parallel, for both simulator builds
B=/mnt/c/Users/keert/Downloads/fy/6G/src/digital_twin/simu5g_scenario; export B
one() { export SIMU5G_ROOT=$HOME/6g-sim-workspace/$1; cd $SIMU5G_ROOT/simulations/nr/standalone; cp -n $B/loadsweep.ini . 2>/dev/null
 d=/dev/shm/os_$1_$2_$3; mkdir -p $d; iv=$(python3 -c "print(f'{1000*8*10/($2*1e6):.8f}')")
 ../../../bin/simu5g -u Cmdenv -f loadsweep.ini -c LoadSweep --seed-set=$3 --sim-time-limit=6s --result-dir=$d "--*.server.app[*].sendInterval=${iv}s" "--output-vector-file=$d/v.vec" "--output-scalar-file=$d/s.sca" "--**.app[*].endToEndDelay:vector.vector-recording=true" "--**.vector-recording=false" > $d/log 2>&1
 echo "{\"build\": \"$1\", \"seed\": $3, \"r\": $(python3 $B/summarise_vec.py $d/v.vec $2 1000 6 1.0)}" >> $OUT; rm -rf $d; }
export -f one; export OUT=$1
for b in simu5g-1.7.0-headerfix simu5g-1.7.0; do for r in 6 12 20 30 38 44 48 52 56 60 70; do for s in 0 1 2; do echo $b $r $s; done; done; done | xargs -P 14 -L 1 bash -c 'one "$@"' _
