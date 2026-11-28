#!/usr/bin/env bash
set -euo pipefail
if [ "$#" -ne 4 ]; then
  echo "usage: $0 NAME CHECKPOINT EVAL_SEED {validation|test}" >&2
  exit 2
fi
name=$1
checkpoint=$2
eval_seed=$3
split=$4
case "$split" in validation|test) ;; *) echo "split must be validation or test" >&2; exit 2 ;; esac
repo=/home/rl-group4/Projects/Untapped/RL_Demo
run=/home/rl-group4/waffle_runs/RL_Demo-20261126T161914Z
eval_root=$run/evaluations/finished_candidates_20261129
profile=$run/mission/profiles/waffle_gazebo_illustrative_safe_clearance_diverse_v5_500x3.json
model=$run/upstream/turtlebot3_simulations/turtlebot3_gazebo/models/turtlebot3_waffle_pi/model.sdf
worker=$run/build/waffle_gazebo_worker
detector=$run/models/dr_spaam/ckpt_jrdb_ann_dr_spaam_e20.pth
source /home/rl-group4/.venvs/fedqcl-sync-py312/bin/activate
export PYTHONPATH="$run/python-deps-np126:$repo:$run/python-deps:$run/upstream/2D_lidar_person_detection/dr_spaam"
export WAFFLE_GAZEBO_PODMAN_IMAGE=localhost/waffle-gazebo-harmonic:mission-20261126
export WAFFLE_GAZEBO_RESOURCE_PATH="$run/upstream/turtlebot3_simulations/turtlebot3_gazebo/models"
export WAFFLE_GAZEBO_CONTAINER_WORKER=/usr/local/bin/waffle_gazebo_worker
mkdir -p "$eval_root"
json="$eval_root/${name}-${split}.json"
traces="$eval_root/${name}-${split}-traces"
logs="$eval_root/${name}-${split}-gazebo-logs"
if [ -e "$json" ] || [ -e "$traces" ]; then
  echo "refusing to overwrite evaluation outputs for $name/$split" >&2
  exit 3
fi
cd "$repo"
exec python -u train.py --waffle-pi --waffle-gazebo --waffle-native-action \
  --waffle-fidelity-profile "$profile" --waffle-gazebo-model "$model" \
  --waffle-gazebo-worker "$worker" --waffle-gazebo-logs "$logs" \
  --waffle-gazebo-detector-device learner --waffle-detector-weights "$detector" \
  --waffle-gazebo-timeout 120 --waffle-humans 4 --waffle-scene-split "$split" \
  --waffle-eval-episodes 500 --waffle-eval-json "$json" \
  --waffle-eval-trace-dir "$traces" --load-path "$checkpoint" \
  --num-processes 8 --seed "$eval_seed"
