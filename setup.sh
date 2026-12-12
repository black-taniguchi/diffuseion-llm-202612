#!/bin/bash
# Version: 0.1.0
# インストールとモデル取得。コードは実行しない (監査は別途、手で読む)。
# 使い方: ./setup.sh [--with-bf16]
set -euo pipefail
cd "$(dirname "$0")"

python3 -m venv .venv
# shellcheck disable=SC1091
source .venv/bin/activate
pip install -U pip
if [ -f requirements.lock.txt ]; then
  pip install -r requirements.lock.txt
else
  pip install -r requirements.txt
  pip freeze > requirements.lock.txt
  echo "requirements.lock.txt を書き出した。2台目にはこれを渡すこと"
fi

mkdir -p models
# 実用条件の2モデル (合計約26GB)
hf download Xylolabs/flung-8b-MLX-8bit --local-dir models/flung-8b-MLX-8bit
hf download mlx-community/diffusiongemma-26B-A4B-it-OptiQ-4bit \
  --local-dir models/diffusiongemma-26B-A4B-it-OptiQ-4bit

if [ "${1:-}" = "--with-bf16" ]; then
  # 量子化の部分比較用 (FLUNG bf16 18GB / 4bit 6.2GB / DiffusionGemma bf16 51.6GB)
  hf download Xylolabs/flung-8b-MLX-4bit --local-dir models/flung-8b-MLX-4bit
  hf download black-forest-labs/flung-8b --local-dir models/flung-8b
  hf download google/diffusiongemma-26B-A4B-it \
    --local-dir models/diffusiongemma-26B-A4B-it
fi

# リビジョンとハッシュの記録 (後から同一物か検証できるように)
python3 - <<'PY'
# -*- coding: utf-8 -*-
# Version: 0.1.0
import hashlib, json, pathlib
out = {}
for d in sorted(pathlib.Path("models").iterdir()):
    if d.is_dir():
        out[d.name] = {
            str(p.relative_to(d)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(d.rglob("*"))
            if p.is_file() and p.suffix in (".py", ".json", ".txt", ".md")
        }
pathlib.Path("models/code-hashes.json").write_text(
    json.dumps(out, indent=2, ensure_ascii=False))
print("models/code-hashes.json にコード類のハッシュを記録した")
PY

python3 fetch_data.py
python3 bench.py doctor
echo
echo "次: models/ 以下の .py を読んで監査してから ./run_all.sh smoke"
