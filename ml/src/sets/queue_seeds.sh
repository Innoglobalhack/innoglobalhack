#!/bin/bash
# Сиды 1 и 2 для user-base и rumodernbert на трейне v2, затем оценка ансамблей (папка ~/innoglobalhack-ml/v2/ml).
cd ~/innoglobalhack-ml/v2/ml || exit 1
export TOKENIZERS_PARALLELISM=false CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=../../.venv/bin/python
run() {
  s=$1; e=$2; shift 2
  [ -d "artifacts/ft-$e-v2-s$s" ] && return
  $PY src/finetune.py --data ../data/v2 --encoder "$e" --epochs 3 --seed "$s" "$@" > "runs/ft-$e-v2-s$s.log" 2>&1 \
    && mv artifacts/ft-"$e"-lora16*-newdata "artifacts/ft-$e-v2-s$s"
}
for s in 1 2; do run $s user-base --grad-ckpt; done
for s in 1 2; do run $s rumodernbert --amp --chunk-chars 20000 --max-len 2048 --grad-ckpt; done
U=artifacts/ft-user-base-v2; R=artifacts/ft-rumodernbert-v2
$PY src/sets/ens_eval.py ../data/v2 "user-base=$U,$U-s1,$U-s2" "rumodernbert=$R,$R-s1,$R-s2" \
  "оба=$U,$U-s1,$U-s2,$R,$R-s1,$R-s2" "по_одному=$U,$R" > runs/ens_eval.log 2>&1
echo done > runs/queue_seeds.done
