#!/bin/sh
# Runs the distributed demo on this machine: one process per node on 127.0.0.1.
#
#   examples/distributed_host/run_local.sh <build-dir> [nodes] [train|inference]
#
#   <build-dir>   CMake build directory, e.g. build/host-release
#   nodes         2 to 4 (default 3); the demo model has 4 layers
#   train         train on the 5-record MNIST fixture, commit a checkpoint (default)
#   inference     inference-only session (the only mode of an inference-only build)
#
# Environment:
#   EDGEIST_DEMO_BASE_PORT   first TCP port (default 47310); node k listens on base + k
#   EDGEIST_DEMO_WORK_DIR    where the model, peer file, checkpoints and logs go
#   EDGEIST_DEMO_DATA        packed MNIST file used for training and testing
#   EDGEIST_DEMO_MODEL       NMCF model with 784 inputs to use instead of the generated MLP,
#   EDGEIST_DEMO_TRAINABLE   and its trainable image
set -eu

if [ $# -lt 1 ]; then
    sed -n '2,15p' "$0" | sed 's/^# \{0,1\}//'
    exit 2
fi
BUILD=$1
NODES=${2:-3}
MODE=${3:-train}
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
BIN=$BUILD/examples/distributed_host
BASE_PORT=${EDGEIST_DEMO_BASE_PORT:-47310}
WORK=${EDGEIST_DEMO_WORK_DIR:-$BIN/demo}
DATA=${EDGEIST_DEMO_DATA:-$ROOT/examples/mnist_training/mnist_train_all_random.bin}

rm -rf "$WORK"
mkdir -p "$WORK"

if [ -n "${EDGEIST_DEMO_MODEL:-}" ]; then
    MODEL=$EDGEIST_DEMO_MODEL
    TRAINABLE=${EDGEIST_DEMO_TRAINABLE:?EDGEIST_DEMO_MODEL needs EDGEIST_DEMO_TRAINABLE}
else
    # Linear(784,32) ReLU Linear(32,10) Softmax with reproducible random weights.
    MODEL=$WORK/mlp.hex
    TRAINABLE=$WORK/mlp_trainable.hex
    "$BIN/edgeist-make-mlp-model" --layers 784,32,10 --seed 1 --model "$MODEL" --trainable "$TRAINABLE"
fi

# Peer table: the same file for every node.
i=0
while [ "$i" -lt "$NODES" ]; do
    echo "$i 127.0.0.1:$((BASE_PORT + i))" >> "$WORK/peers.txt"
    i=$((i + 1))
done

COMMON="--peers $WORK/peers.txt --model $MODEL --trainable $TRAINABLE --learning-rate 0.05"
if [ "$MODE" = "inference" ]; then
    COMMON="$COMMON --inference-only"
    COORDINATOR="--test-images $DATA --verify"
else
    COMMON="$COMMON --checkpoint-dir $WORK/checkpoints"
    COORDINATOR="--train-images $DATA --test-images $DATA --epochs 20 --batch-size 5 --verify"
fi

# Workers in the background, coordinator (node 0) in the foreground.
PIDS=""
i=1
while [ "$i" -lt "$NODES" ]; do
    # shellcheck disable=SC2086
    "$BIN/edgeist-distributed-host" --node "$i" $COMMON > "$WORK/node$i.log" 2>&1 &
    PIDS="$PIDS $!"
    i=$((i + 1))
done

STATUS=0
# shellcheck disable=SC2086
"$BIN/edgeist-distributed-host" --node 0 $COMMON $COORDINATOR || STATUS=$?

for PID in $PIDS; do
    wait "$PID" || STATUS=$?
done
i=1
while [ "$i" -lt "$NODES" ]; do
    cat "$WORK/node$i.log"
    i=$((i + 1))
done
exit "$STATUS"
