#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# Reduced-scale reproduction of Table 1 of the MCR^2 paper (Yu et al., 2020):
#   {MCR^2, CE} x {0%, 50%} corrupted labels, on MNIST with the ResNet-10 of
#   this repository, on 2 CPU cores.
#
# Both objectives get the same budget of SGD steps (EPO x train_size / bs).
#   MCR^2: lr 0.3 + gradient clipping (0.1 oscillates, 1.0 collapses the
#          expansion term; see experiments/pilot_lr.py)
#   CE   : lr 1.0, linear head on the L2-normalized features
# ---------------------------------------------------------------------------
set -e
cd "$(dirname "$0")/.."
mkdir -p logs
PY=.venv/bin/python

ARCH=${ARCH:-resnet10mnist}
DATA=${DATA:-mnist}
FD=${FD:-128}
BS=${BS:-500}
TRAIN_SIZE=${TRAIN_SIZE:-12000}
EPO=${EPO:-17}                 # 17 epochs x 24 steps = ~400 SGD steps
LR_MCR2=${LR_MCR2:-0.1}
CLIP=${CLIP:-0.0}     # 0 = no clipping
LR_CE=${LR_CE:-1.0}
HEAD_SCALE=${HEAD_SCALE:-1.0}
TAIL=${TAIL:-_repro}

COMMON="--arch $ARCH --data $DATA --fd $FD --epo $EPO --bs $BS --mom 0.9 --wd 5e-4 \
        --gam1 1 --gam2 1 --eps 0.5 --transform default --train_size $TRAIN_SIZE \
        --subset_seed 0 --channels_last --num_threads 2 --tail $TAIL"

train_one() {  # $1 loss, $2 lcr
    local loss=$1 lcr=$2 extra="" lr=$LR_MCR2
    [ "$loss" = "ce" ] && extra="--loss ce --head_scale $HEAD_SCALE" && lr=$LR_CE
    [ "$loss" = "mcr2" ] && extra="--clip $CLIP"
    local log=logs/train_${DATA}_${loss}_lcr${lcr}_lr${lr}.log
    echo "[$(date '+%F %T')] training loss=$loss lcr=$lcr epo=$EPO lr=$lr -> $log"
    $PY train_sup.py $COMMON --lcr $lcr --lr $lr $extra > "$log" 2>&1
    echo "[$(date '+%F %T')] finished loss=$loss lcr=$lcr"
}

train_one mcr2 0.0
train_one mcr2 0.5
train_one ce   0.0
train_one ce   0.5
echo ALL_TRAINING_DONE
