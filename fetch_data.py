# -*- coding: utf-8 -*-
# Version: 0.1.0
"""GSM8K / HumanEval / IFEval を固定シードで抽出して data/*.jsonl に落とす。

両マシン・両モデルで同一の問題集合を使うため、抽出は一度だけ行い、
生成された jsonl をそのまま共有する (再抽出しない)。
"""
import json
import random
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"
SEED = 20261212


def dump(name, rows):
    DATA.mkdir(exist_ok=True)
    path = DATA / f"{name}.jsonl"
    if path.exists():
        print(f"{path} は既にある。再抽出しない (消すなら手で)")
        return
    with path.open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{path}: {len(rows)} 件")


def main():
    from datasets import load_dataset
    rng = random.Random(SEED)

    gsm = list(load_dataset("openai/gsm8k", "main", split="test"))
    rng.shuffle(gsm)
    dump("gsm8k", [{
        "task": "gsm8k", "id": f"gsm8k-{i}",
        "prompt": r["question"] + "\nGive the final answer as a single number.",
        "answer": r["answer"].split("####")[-1].strip().replace(",", ""),
    } for i, r in enumerate(gsm[:200])])

    he = list(load_dataset("openai/openai_humaneval", split="test"))
    dump("humaneval", [{
        "task": "humaneval", "id": r["task_id"],
        "prompt": "Complete the following Python function. "
                  "Return only the function body code.\n\n" + r["prompt"],
        "prompt_for_scoring": r["prompt"], "test": r["test"],
        "entry_point": r["entry_point"],
    } for r in he])

    ifeval = list(load_dataset("google/IFEval", split="train"))
    rng.shuffle(ifeval)
    dump("ifeval", [{
        "task": "ifeval", "id": f"ifeval-{r['key']}",
        "prompt": r["prompt"],
        "instruction_id_list": r["instruction_id_list"],
        "kwargs": r["kwargs"],
        # 公式チェッカ未組み込みのため自動採点は None (手採点/後段処理)。
        # 公式実装を入れる場合はここに checker を変換する。
    } for r in ifeval[:200]])


if __name__ == "__main__":
    main()
