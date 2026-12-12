#!/bin/bash
# Version: 0.2.0
# インストールとモデル取得。モデルコードは実行しない (監査は別途、手で読む)。
# 使い方: ./setup.sh [--with-bf16]
#
# FLUNG 側は transformers==4.57.6、DiffusionGemma 側 (mlx-optiq/mlx-lm) は
# transformers 5.x を要求し、1つの venv では解決できないため venv を分ける。
#   .venv-flung  (requirements-flung.txt)
#   .venv-dg     (requirements-dg.txt)
set -euo pipefail
cd "$(dirname "$0")"

make_venv() {
  local venv="$1" req="$2" lock="$3"
  if [ ! -x "$venv/bin/python" ]; then
    python3 -m venv "$venv"
  fi
  "$venv/bin/pip" install -U pip
  if [ -f "$lock" ]; then
    "$venv/bin/pip" install -r "$lock"
  else
    "$venv/bin/pip" install -r "$req"
    "$venv/bin/pip" freeze > "$lock"
    echo "$lock を書き出した。2台目にはこれを渡すこと"
  fi
}

make_venv .venv-flung requirements-flung.txt requirements-flung.lock.txt
make_venv .venv-dg requirements-dg.txt requirements-dg.lock.txt

HF=.venv-flung/bin/hf
mkdir -p models
# 実用条件の2モデル (合計約26GB)
"$HF" download Xylolabs/flung-8b-MLX-8bit --local-dir models/flung-8b-MLX-8bit
"$HF" download mlx-community/diffusiongemma-26B-A4B-it-OptiQ-4bit \
  --local-dir models/diffusiongemma-26B-A4B-it-OptiQ-4bit

if [ "${1:-}" = "--with-bf16" ]; then
  # 量子化の部分比較用 (FLUNG bf16 18GB / 4bit 6.2GB / DiffusionGemma bf16 51.6GB)
  "$HF" download Xylolabs/flung-8b-MLX-4bit --local-dir models/flung-8b-MLX-4bit
  "$HF" download black-forest-labs/flung-8b --local-dir models/flung-8b
  "$HF" download google/diffusiongemma-26B-A4B-it \
    --local-dir models/diffusiongemma-26B-A4B-it
fi

# リビジョンとハッシュの記録 (後から同一物か検証できるように)
.venv-flung/bin/python - <<'PY'
# -*- coding: utf-8 -*-
# Version: 0.2.0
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

.venv-flung/bin/python fetch_data.py
python3 verify_install.py --quick
echo
echo "次: models/ 以下の .py を読んで監査してから"
echo "    python3 verify_install.py --models --i-audited"
echo "    ./run_all.sh smoke"
