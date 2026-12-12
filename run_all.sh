#!/bin/bash
# Version: 0.2.0
# 各種テストを時間計測つきで一気に走らせる。
# 使い方: ./run_all.sh [smoke|pilot|full|quant]   (既定 pilot)
# full の前に smoke と pilot を通すこと。生成時はネットワークを切るのが望ましい。
# bench.py 本体は標準ライブラリのみで動き、variant ごとに
# .venv-flung / .venv-dg の python で worker を起動する。
set -euo pipefail
cd "$(dirname "$0")"

PROFILE="${1:-pilot}"
LOG="results/run-${PROFILE}-$(hostname -s)-$(date +%Y%m%d-%H%M%S).log"
mkdir -p results

echo "=== verify (quick) ===" | tee "$LOG"
python3 verify_install.py --quick 2>&1 | tee -a "$LOG"
echo "=== ${PROFILE} ===" | tee -a "$LOG"
time python3 bench.py run --profile "$PROFILE" 2>&1 | tee -a "$LOG"
echo "=== report ===" | tee -a "$LOG"
python3 report.py 2>&1 | tee -a "$LOG"
echo "ログ: $LOG"
