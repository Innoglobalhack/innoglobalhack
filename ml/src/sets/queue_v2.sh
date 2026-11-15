#!/bin/bash
# Очередь обучения на трёх вариантах трейна v2 (GPU-сервер, папка ~/innoglobalhack-ml/v2/ml).
# finetune.py называет артефакт без учёта набора данных, поэтому после каждого прогона папка переименовывается.
cd ~/innoglobalhack-ml/v2/ml || exit 1
export TOKENIZERS_PARALLELISM=false CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=../../.venv/bin/python
run() {
  v=$1; e=$2; shift 2
  [ -d "artifacts/ft-$e-$v" ] && return
  $PY src/finetune.py --data "../data/$v" --encoder "$e" --epochs 3 "$@" > "runs/ft-$e-$v.log" 2>&1 \
    && mv artifacts/ft-"$e"-lora16*-newdata "artifacts/ft-$e-$v"
}
for v in v2 v2-old v2-agree; do run $v tiny2; done
for v in v2 v2-old v2-agree; do run $v user-base --grad-ckpt; done
$PY src/sets/eval_sets.py ../data/v2 artifacts ../../ml/artifacts > runs/eval_sets.log 2>&1
for v in v2 v2-old v2-agree; do run $v rumodernbert --amp --chunk-chars 20000 --max-len 2048 --grad-ckpt; done
$PY src/sets/eval_sets.py ../data/v2 artifacts ../../ml/artifacts > runs/eval_sets.log 2>&1
echo done > runs/queue_v2.done
