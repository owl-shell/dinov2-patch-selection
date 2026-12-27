#!/usr/bin/env bash
set -u
cd "$(dirname "$0")/../.."
A=${EGL_A:-1}; B=${EGL_B:-2}; CK=${1:-checkpoints_cube_method_s42/best_success_rate.pt}
if [ "$A" = 0 ] || [ "$B" = 0 ]; then echo "EGL device 0 is not used here"; exit 2; fi
O=results/secondary/rendering; PY=.venv_cube/bin/python; P=scripts/diagnostics/cube_render_probe.py
mkdir -p $O
export CUDA_VISIBLE_DEVICES="" EVAL_TORCH_SEED=1000
export EVAL_ADAPTIVE_K=1 EVAL_ADAPTIVE_K_TEMPERATURE=0.1 EVAL_ADAPTIVE_K_MIN=8 EVAL_ADAPTIVE_K_MAX=160

backend() {   # backend egl <device> | backend osmesa
  if [ "$1" = egl ]; then export MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=$2; unset PYOPENGL_PLATFORM
  else export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa; unset MUJOCO_EGL_DEVICE_ID; fi
}
probe() {     # probe <name> <threads> egl <device> | osmesa   [-- extra arguments of "run"]
  local n=$1 t=$2 be=$3 dev=""; shift 3
  if [ "$be" = egl ]; then dev=$1; shift; fi
  if [ "${1:-}" = "--" ]; then shift; fi
  [ -e $O/$n.json ] && { echo "exists: $O/$n.json"; return 0; }
  ( backend $be $dev; export OMP_NUM_THREADS=$t MKL_NUM_THREADS=$t
    $PY -u $P run --checkpoint $CK --out $O/$n.json "$@" > $O/$n.log 2>&1 )
  echo "$(date '+%F %T') $n rc=$? $(grep -c '^episode' $O/$n.log) episodes"
}
rep() {       # rep <name> <backend ...>
  local n=$1; shift
  [ -e $O/$n.json ] && { echo "exists: $O/$n.json"; return 0; }
  ( backend "$@"; $PY -u $P repeat --out $O/$n.json > $O/$n.log 2>&1 )
  echo "$(date '+%F %T') $n rc=$? $(tail -n 1 $O/$n.log)"
}

echo "start $(date '+%F %T')"
probe probe_egl_a 4 egl $A -- --states $O/probe_egl_a_states.npz
probe probe_egl_b 4 egl $A -- --states $O/probe_egl_b_states.npz
probe probe_egl_dev2 4 egl $B
probe probe_osmesa_a 4 osmesa -- --states $O/probe_osmesa_a_states.npz
probe probe_osmesa_b 4 osmesa -- --states $O/probe_osmesa_b_states.npz
probe probe_egl_1thread 1 egl $A
# 2. ten at once on one device
pids=""
for i in 0 1 2 3 4 5 6 7 8 9; do probe probe_egl_par$i 4 egl $A & pids="$pids $!"; done
wait $pids
# 3. no policy: every state rendered ten times
rep repeat_egl_a egl $A
rep repeat_egl_b egl $A
rep repeat_egl_dev2 egl $B
rep repeat_osmesa_a osmesa
rep repeat_osmesa_b osmesa
# 4. comparisons
$PY $P compare $O/probe_egl_a.json $O/probe_egl_b.json $O/probe_egl_dev2.json $O/probe_egl_par?.json \
    --out $O/compare_probes_egl.json | tee $O/compare_probes_egl.txt
$PY $P compare $O/probe_egl_a.json $O/probe_egl_1thread.json --out $O/compare_probes_egl_1thread.json | tee $O/compare_probes_egl_1thread.txt
$PY $P compare $O/probe_osmesa_a.json $O/probe_osmesa_b.json --out $O/compare_probes_osmesa.json | tee $O/compare_probes_osmesa.txt
$PY $P compare $O/repeat_egl_a.json $O/repeat_egl_b.json $O/repeat_egl_dev2.json --out $O/compare_repeat_egl.json | tee $O/compare_repeat_egl.txt
$PY $P compare $O/repeat_osmesa_a.json $O/repeat_osmesa_b.json --out $O/compare_repeat_osmesa.json | tee $O/compare_repeat_osmesa.txt
$PY $P compare $O/repeat_egl_a.json $O/repeat_osmesa_a.json --out $O/compare_repeat_egl_osmesa.json | tee $O/compare_repeat_egl_osmesa.txt
$PY $P states $O/probe_egl_a_states.npz $O/probe_egl_b_states.npz --out $O/states_egl_a_b.json > /dev/null
$PY $P states $O/probe_osmesa_a_states.npz $O/probe_osmesa_b_states.npz --out $O/states_osmesa_a_b.json > /dev/null
# 5. static pixels of the demonstrations against a render
( backend egl $A; $PY $P dataset --out $O/dataset_pixels_egl.json > $O/dataset_pixels_egl.log 2>&1 ); echo "dataset egl rc=$?"
( backend osmesa; $PY $P dataset --out $O/dataset_pixels_osmesa.json > $O/dataset_pixels_osmesa.log 2>&1 ); echo "dataset osmesa rc=$?"
echo "done $(date '+%F %T')"
