# -*- coding: utf-8 -*-
# Version: 0.1.0
"""実行中のベンチの進捗を、止めずに別ターミナルから見るための読み取り専用スクリプト。

使い方 (キットのディレクトリに置いて):
    python3 progress.py            # results/ 配下で一番新しい実行を見る
    python3 progress.py <results.jsonl のパス>
    watch -n 60 python3 progress.py   # 1分ごとに更新表示 (watch があれば)

bench.py は生成1件ごとに results.jsonl へ追記するので、行数がそのまま
進捗になる。標準ライブラリのみ。実行中のプロセスには一切触らない。
"""
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

# full プロファイルの総生成数: 2 variant x スイープ5点 x シード3 x 764問
# (764 = GSM8K 200 + HumanEval 164 + IFEval 200 + 日本語 50 + 制約 50 + 対訳 100)
FULL_TOTAL = 2 * 5 * 3 * 764
PER_CFG = 3 * 764  # 1 variant・1設定あたり (シード3回分)
PRIMARY = ("gsm8k", "humaneval", "ifeval")


def find_latest():
    for base in (Path.cwd(), Path(__file__).resolve().parent):
        cands = sorted((base / "results").glob("*/results.jsonl"),
                       key=lambda p: p.stat().st_mtime)
        if cands:
            return cands[-1]
    return None


def fmt_h(sec):
    if sec is None:
        return "?"
    h, m = divmod(int(sec) // 60, 60)
    return f"{h}時間{m:02d}分" if h else f"{m}分"


def main():
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else find_latest()
    if path is None or not path.exists():
        print("results/*/results.jsonl が見つからない。"
              "キットのディレクトリで実行するか、パスを引数で渡すこと")
        return 1

    rows, bad = [], 0
    for line in path.read_text(errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            bad += 1  # 書き込み途中の最終行など
    gen = [r for r in rows if "task" in r]
    errors = [r for r in rows if r.get("error")]

    now = time.time()
    mtime = path.stat().st_mtime
    env = path.parent / "env.json"
    start = env.stat().st_mtime if env.exists() else None
    profile = "?"
    if env.exists():
        try:
            profile = json.loads(env.read_text()).get("profile", "?")
        except Exception:
            pass

    print(f"実行: {path.parent.name} (profile={profile})")
    total = FULL_TOTAL if profile == "full" else None
    if total:
        print(f"進捗: {len(gen):,} / {total:,} 生成 "
              f"({100 * len(gen) / total:.1f}%)")
    else:
        print(f"生成: {len(gen):,} 件")
    if start:
        elapsed = now - start
        print(f"経過: {fmt_h(elapsed)} / 最終書き込み: "
              f"{int(now - mtime)}秒前")
        if total and gen and elapsed > 60:
            rate = len(gen) / elapsed  # 生成/秒
            eta = (total - len(gen)) / rate
            finish = time.strftime("%m/%d %H:%M",
                                   time.localtime(now + eta))
            print(f"単純換算の残り: 約{fmt_h(eta)} (終了目安 {finish})")
            print("  ※ 設定ごとに速度が違う (ステップ減・Gemma側は速い) "
                  "ので、後半ほど前倒しになる粗い見積もり")
    if now - mtime > 900:
        print(f"⚠ {fmt_h(now - mtime)} 書き込みがない。"
              "長い生成か、止まっている可能性がある")
    if errors:
        print(f"error: {len(errors)} 件 (最新: "
              f"{str(errors[-1].get('error'))[:120]})")
    if bad:
        print(f"(読めなかった行: {bad} 件。書き込み途中なら無視してよい)")

    # variant・設定ごとの内訳と、主判定タスクの途中経過
    groups = defaultdict(list)
    for r in gen:
        groups[(r["variant"], json.dumps(r["cfg"], sort_keys=True))].append(r)
    print()
    for (variant, cfg), rs in groups.items():
        scored = [r for r in rs if r.get("correct") is not None
                  and r["task"] in PRIMARY]
        acc = (f"主判定途中 {100 * sum(r['correct'] for r in scored) / len(scored):.1f}点"
               f" (n={len(scored)})" if scored else "主判定 n=0")
        done = "完了" if len(rs) >= PER_CFG else f"{len(rs):,}/{PER_CFG:,}"
        print(f"- {variant} {cfg}: {done}, {acc}")
    if gen:
        last = gen[-1]
        print(f"\n直近: {last['variant']} seed={last.get('seed')} "
              f"{last['task']} wall={last.get('wall_sec')}s "
              f"correct={last.get('correct')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
