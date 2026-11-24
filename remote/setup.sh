#!/bin/bash
# Environment setup for the RSI handover experiment (Vast.ai instance).
set -uo pipefail
source /venv/main/bin/activate
export HF_HOME=/workspace/.hf_home
export UV_LINK_MODE=copy

echo "=== $(date -u) pip install start ==="
uv pip install --python /venv/main/bin/python \
  vllm transformers accelerate peft bitsandbytes datasets huggingface_hub hf_transfer sentencepiece
rc=$?
echo "=== $(date -u) pip install rc=$rc ==="
if [ $rc -ne 0 ]; then exit $rc; fi

python - <<'PY'
from huggingface_hub import snapshot_download
for m in ["Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen2.5-3B-Instruct"]:
    for attempt in range(3):
        try:
            p = snapshot_download(m)
            print("OK", m, p, flush=True)
            break
        except Exception as e:
            print("RETRY", m, repr(e), flush=True)
PY
echo "=== $(date -u) models done ==="

python - <<'PY'
import torch, transformers, peft
try:
    import vllm
    print("vllm", vllm.__version__)
except Exception as e:
    print("VLLM IMPORT FAIL:", repr(e))
print("torch", torch.__version__, "cuda", torch.version.cuda, "gpu", torch.cuda.get_device_name(0))
print("transformers", transformers.__version__, "| peft", peft.__version__)
PY

pip freeze > /workspace/rsi/requirements_freeze.txt
uv cache clean >/dev/null 2>&1 || true
df -h / | tail -1
echo "=== $(date -u) setup done ==="
