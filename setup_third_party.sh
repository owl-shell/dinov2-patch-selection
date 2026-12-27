#!/usr/bin/env bash
# Fetches the third-party code that this repository uses but does not redistribute, at the versions with which the
# reported runs were made. Run it once from the repository root, after creating .venv (see README, Environments).
#
#   bash setup_third_party.sh
#
# SKIP_PIP=1 skips the two pip steps. REF_URL and LIBERO_URL can point to local clones.
set -euo pipefail
cd "$(dirname "$0")"

PY=${PY:-.venv/bin/python}
REF_URL=${REF_URL:-https://github.com/gaoyuezhou/patch_policy.git}
REF_COMMIT=55ccb4f705d465560e332ff6bd14d9d6c9b26cea
LIBERO_URL=${LIBERO_URL:-https://github.com/Lifelong-Robot-Learning/LIBERO.git}
LIBERO_COMMIT=8f1084e3132a39270c3a13ebe37270a43ece2a01

# 1. Block Pushing and Cube environments of the reference Patch Policy code (MIT licence), unmodified
if [ ! -d third_party_envs/envs ]; then
    tmp=$(mktemp -d)
    trap 'rm -rf "$tmp"' EXIT
    git clone --quiet "$REF_URL" "$tmp/ref"
    git -C "$tmp/ref" checkout --quiet "$REF_COMMIT"
    mkdir -p third_party_envs/envs
    cp "$tmp/ref/envs/__init__.py" third_party_envs/envs/
    cp -r "$tmp/ref/envs/assets" "$tmp/ref/envs/block_pushing" "$tmp/ref/envs/cube" third_party_envs/envs/
    cp "$tmp/ref/LICENSE" third_party_envs/LICENSE
    echo "third_party_envs/envs: reference Patch Policy code at $REF_COMMIT"
fi

# 2. LIBERO (MIT licence) at the pinned commit. The empty libero/__init__.py makes the top-level directory a
#    regular package, which the editable install needs.
if [ ! -d LIBERO ]; then
    git clone --quiet "$LIBERO_URL" LIBERO
    git -C LIBERO checkout --quiet "$LIBERO_COMMIT"
    touch LIBERO/libero/__init__.py
    echo "LIBERO: $LIBERO_COMMIT"
fi

if [ "${SKIP_PIP:-0}" != 1 ]; then
    "$PY" -m pip install -e LIBERO
    # 3. The simulator versions with which the LIBERO-Goal dataset of the reference code was rendered. They are kept
    #    in a directory of their own and put first on PYTHONPATH for LIBERO runs only; .venv itself keeps the
    #    versions of requirements.txt (mujoco 2.3.2, robosuite 1.4.0).
    "$PY" -m pip install --no-deps --target third_party_sim_ref mujoco==3.2.7 robosuite==1.4.1
fi
mkdir -p third_party_sim_ref
cat > third_party_sim_ref/README.txt <<'TXT'
mujoco 3.2.7 and robosuite 1.4.1, the simulator versions of the reference Patch Policy environment, installed with
  .venv/bin/python -m pip install --no-deps --target third_party_sim_ref mujoco==3.2.7 robosuite==1.4.1
LIBERO-Goal training and rollouts must be run with this directory first on PYTHONPATH:
  PYTHONPATH=third_party_sim_ref .venv/bin/python ...
With the versions of .venv (mujoco 2.3.2, robosuite 1.4.0) the scene is rendered differently from the dataset, and a
policy trained on the dataset fails in it; src/inference/libero_env_wrapper.py therefore refuses other versions.
TXT
echo "done"
