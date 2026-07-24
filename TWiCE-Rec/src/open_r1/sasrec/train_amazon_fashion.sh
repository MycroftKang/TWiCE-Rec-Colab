#!/bin/bash
# SASRec baseline 학습 — Amazon_Fashion (연구 계획 2주차, 보상모델 겸용)
# 원본 train_amazon.sh와 동일 하이퍼파라미터. 차이점:
#   - 1 GPU 실행 (Colab) → per_device 2048 유지 + grad_accum 2로 유효 배치 4096 보존
#   - 산출물(체크포인트·로그)은 구글 드라이브 Dev/TWiCE-Rec 아래 실행별 하위 폴더에 저장
# 실행 위치: TWiCE-Rec/src/open_r1/sasrec/
# 환경변수:
#   TWICE_OUT_ROOT  기본 /content/drive/MyDrive/Dev/TWiCE-Rec (Colab 드라이브 마운트 기준)
#   RUN_NAME        기본 sasrec_<timestamp>. 중단된 실행을 이어가려면 같은 값을 다시 지정.
set -e
DOMAIN_NAME="Amazon_Fashion"

OUT_ROOT="${TWICE_OUT_ROOT:-/content/drive/MyDrive/Dev/TWiCE-Rec}"
if [ ! -d "$(dirname "$OUT_ROOT")" ]; then
  echo "오류: $OUT_ROOT 의 상위 경로가 없습니다. 드라이브를 마운트했는지 확인하거나 TWICE_OUT_ROOT를 지정하세요." >&2
  exit 1
fi
RUN_NAME="${RUN_NAME:-sasrec_${DOMAIN_NAME}_$(date +%Y%m%d_%H%M%S)}"
OUT_DIR="$OUT_ROOT/$RUN_NAME"
mkdir -p "$OUT_DIR"
echo "산출물 저장 위치: $OUT_DIR"

python train_reco.py \
--data_name 'amazon' \
--domain "$DOMAIN_NAME" \
--bf16 True \
--num_train_epochs 20 \
--per_device_train_batch_size 2048 \
--per_device_eval_batch_size 4 \
--gradient_accumulation_steps 2 \
--save_strategy "steps" \
--save_steps 20 \
--save_total_limit 1 \
--weight_decay 0. \
--warmup_ratio 0.03 \
--lr_scheduler_type "cosine" \
--logging_steps 1 \
--logging_strategy "steps" \
--tf32 True \
--learning_rate 1e-3 \
--model_max_length 100 \
--neg_sample_type 'basic' \
--data_path "./amazon_dataset/sasrec_dataset/amazon_"$DOMAIN_NAME"_sasrec_train_20250521.json" \
--output_dir "$OUT_DIR/" 2>&1 | tee "$OUT_DIR/train.log"

echo "완료. 체크포인트: $OUT_DIR/checkpoint-60 (Stage 3의 rewards.py 사용 시 로컬 output_dir/$DOMAIN_NAME/으로 복사 필요)"
