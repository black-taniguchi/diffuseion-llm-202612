#!/bin/bash
# Version: 0.1.0
# 各種テストを時間計測つきで一気に走らせる。
# 使い方: ./run_all.sh [smoke|pilot|full|quant]   (既定 pilot)
# full の前に smoke と pilot を通すこと。生成時はネットワークを切るのが望ましい。
set -euo pipefail
cd "$(dirname "$0")"
# shellcheck disable=SC1091
source .venv/bin/activate

PROFILE="${1:-pilot}"
LOG="results/run-${PROFILE}-$(hostname -s)-$(date +%Y%m%d-%H%M%S).log"
mkdir -p results

echo "=== doctor ===" | tee "$LOG"
python3 bench.py doctor 2>&1 | tee -a "$LOG"
echo "=== ${PROFILE} ===" | tee -a "$LOG"
time python3 bench.py run --profile "$PROFILE" 2>&1 | tee -a "$LOG"
echo "=== report ===" | tee -a "$LOG"
python3 report.py 2>&1 | tee -a "$LOG"
echo "ログ: $LOG"
