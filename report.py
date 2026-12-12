# -*- coding: utf-8 -*-
# Version: 0.2.0
"""results/*/results.jsonl を集計し、note 用詳細原稿と X 投稿原稿を作る。

投稿はしない。原稿を results/report-*/ に書き出すだけ。
判定基準はプロトコル v1 の事前登録に従う:
  H1: ステップ半減時の品質低下が FLUNG < DiffusionGemma か。
"""
import json
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def load_all():
    rows = []
    for p in sorted((ROOT / "results").glob("*/results.jsonl")):
        env = {}
        ep = p.parent / "env.json"
        if ep.exists():
            env = json.loads(ep.read_text())
        for line in p.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                r["_run"] = p.parent.name
                r["_profile"] = env.get("profile", "?")
                r["_host"] = env.get("hostname", "?")
                r["_cpu"] = env.get("cpu", "?")
                rows.append(r)
    return rows


def summarize(rows):
    """(host, profile, variant, cfg) ごとに品質と速度を集計。

    profile を分けないと、smoke の生成が pilot/full の集計に混ざり、
    内蔵タスクの先頭問題が二重計上される (smoke と pilot は同じ
    host/variant/cfg/seed で先頭問題を共有するため)。
    """
    groups = defaultdict(list)
    for r in rows:
        if "task" not in r:
            continue
        key = (r["_host"], r.get("_profile", "?"), r["variant"],
               json.dumps(r["cfg"], sort_keys=True))
        groups[key].append(r)
    out = []
    for (host, profile, variant, cfg), rs in sorted(groups.items()):
        scored = [r for r in rs if r.get("correct") is not None]
        by_task = {}
        for t in sorted({r["task"] for r in scored}):
            trs = [r for r in scored if r["task"] == t]
            by_task[t] = round(100 * sum(r["correct"] for r in trs) / len(trs), 1)
        by_lang = {}
        for lang in ("ja", "en"):
            lrs = [r for r in scored if r.get("lang") == lang]
            if lrs:
                by_lang[lang] = round(100 * sum(r["correct"] for r in lrs) / len(lrs), 1)
        speeds = [r["chars_per_sec"] for r in rs if r.get("chars_per_sec")]
        toks = [r["tok_per_sec"] for r in rs if r.get("tok_per_sec")]
        # 主判定 (H1) は英語タスクのみ。日本語系は FLUNG が公式に
        # 未評価・英語中心のため、実用参考値として分けて出す。
        primary = [v for k, v in by_task.items()
                   if k in ("gsm8k", "humaneval", "ifeval")]
        out.append({
            "host": host, "profile": profile, "variant": variant,
            "cfg": cfg, "n": len(rs),
            "runs": sorted({r["_run"] for r in rs}),
            "errors": sum(1 for r in rs if r.get("error")),
            "by_task": by_task, "by_lang": by_lang,
            "mean_score": round(statistics.mean(primary), 1) if primary else None,
            "chars_per_sec_median": round(statistics.median(speeds), 1) if speeds else None,
            "tok_per_sec_median": round(statistics.median(toks), 1) if toks else None,
        })
    return out


def main():
    rows = load_all()
    if not rows:
        print("results/ に結果がない")
        return
    summary = summarize(rows)
    outdir = ROOT / "results" / "report-latest"
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2))

    lines = ["# FLUNG 8B vs DiffusionGemma 比較実験 結果", "",
             "## 条件", "",
             "- 同一スクリプト・同一問題集合・batch=1。詳細はプロトコル参照。",
             "- 品質は自動採点分のみ (手採点分は別途)。速度は中央値。", "",
             "## 集計", ""]
    for s in summary:
        lines.append(
            f"- {s['host']} / {s['profile']} / {s['variant']} / {s['cfg']}: "
            f"平均 {s['mean_score']} 点 {s['by_task']} 言語別 {s['by_lang']}, "
            f"{s['chars_per_sec_median']} 文字/秒, "
            f"{s['tok_per_sec_median']} tok/秒, n={s['n']}, error={s['errors']}")
    lines += ["", "## 判定 (事前登録 H1)", "",
              "ステップ半減時の品質低下を既定設定と比較して記入すること。",
              "支持 / 不支持 / 判定不能 と根拠の数字をここに書く。", "",
              "## 失敗例と所見", "",
              "results.jsonl の error / score_detail から代表例を引く。"]
    (outdir / "note.md").write_text("\n".join(lines) + "\n")

    # X 原稿の代表値は smoke を除き、full > quant > pilot の優先で選ぶ。
    # 同じ profile 内では主判定平均の高い設定を代表にする。
    priority = {"full": 3, "quant": 2, "pilot": 1}
    best = {}
    for s in summary:
        if s["mean_score"] is None or s["profile"] not in priority:
            continue
        cur = best.get(s["variant"])
        if cur is None or (priority[s["profile"]], s["mean_score"]) > \
                (priority[cur["profile"]], cur["mean_score"]):
            best[s["variant"]] = s
    x = ["FLUNG 8B（flow）とDiffusionGemma（離散拡散）を同じMac・同じ問題で比較しました。"]
    for v, s in sorted(best.items()):
        x.append(f"{v}: 平均{s['mean_score']}点 / {s['chars_per_sec_median']}文字/秒")
    x.append("ステップを削ったときの品質の粘りが論文の主張通りか、詳細はnoteに書きました。")
    (outdir / "x_post.txt").write_text("\n".join(x) + "\n")
    print(f"書き出した: {outdir}/note.md, x_post.txt, summary.json")


if __name__ == "__main__":
    main()
