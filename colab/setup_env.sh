#!/bin/bash
# Colab GPU 런타임 환경 셋업 (TWiCE-Rec requirements.txt의 핵심 패키지만, 버전 고정)
# vllm==0.8.4가 torch==2.6.0을 요구하므로 함께 설치된다 (P1 생성 평가에 필요).
set -e

pip install -q \
  "numpy==1.26.4" \
  "huggingface_hub==0.30.2" \
  "torch==2.6.0" \
  "vllm==0.8.4" \
  "transformers==4.51.3" \
  "trl==0.16.1" \
  "peft==0.15.2" \
  "datasets==3.6.0" \
  "accelerate==1.7.0" \
  "liger-kernel==0.5.8" \
  "bitsandbytes==0.45.5" \
  "safetensors" \
  "wandb"

# protobuf는 메인 설치와 합치면 pip 해석기가 소스 빌드를 시도하다 실패 → 별도 설치
# (Colab 기본 protobuf가 구버전이라 transformers/vllm import가 깨지는 문제의 해결책)
pip install -q "protobuf==5.29.3"

python - <<'EOF'
import torch, transformers, trl, peft, vllm
print("torch", torch.__version__, "| cuda", torch.cuda.is_available(),
      "|", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "no-gpu")
print("transformers", transformers.__version__, "| trl", trl.__version__,
      "| peft", peft.__version__, "| vllm", vllm.__version__)
EOF
echo "완료. 다음: export HF_TOKEN=<Gemma 라이선스 동의된 계정 토큰>"
