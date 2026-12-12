# -*- coding: utf-8 -*-
# Version: 0.1.0
"""インストール確認: 環境・依存・データ・採点・モデル生成を一通り点検する。

使い方:
  python3 verify_install.py --quick
      モデル生成なし。venv・パッケージ・データ・採点系だけ確認する。
  python3 verify_install.py --models --i-audited
      実用条件の2モデルを実際にロードして短い生成まで確認する。
      モデル同梱コード (flung_mlx.py / OptiQ デコーダ) を実行するので、
      監査済みであることを --i-audited で明示すること。
  python3 verify_install.py --models --all-variants --i-audited
      bf16 / 4bit を含む全 variant を確認する (未取得は SKIP)。
  python3 verify_install.py --mock
      モデルなしで生成経路 (worker 起動・採点・記録) だけ確認する。

結果は画面と results/install-check-<host>-<日時>.json に残す。
終了コード: 0 = FAIL なし / 1 = FAIL あり。
"""
import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

RESULTS = []


def record(name, status, detail=""):
    RESULTS.append({"name": name, "status": status, "detail": str(detail)[:500]})
    mark = {"PASS": "ok  ", "WARN": "warn", "FAIL": "FAIL", "SKIP": "skip"}[status]
    print(f"[{mark}] {name}" + (f" -- {detail}" if detail else ""))


def run_snippet(python, code, timeout=120):
    """venv の python で小さなコードを実行し (rc, stdout, stderr) を返す。"""
    try:
        r = subprocess.run([str(python), "-c", code], capture_output=True,
                           text=True, timeout=timeout, cwd=ROOT)
        return r.returncode, r.stdout.strip(), r.stderr.strip()
    except subprocess.TimeoutExpired:
        return -1, "", f"timeout {timeout}s"
    except Exception as e:
        return -1, "", str(e)


# ---- 環境・ファイル -------------------------------------------------------
def check_env():
    record("platform", "PASS",
           f"{platform.platform()} / {platform.machine()} / "
           f"python {sys.version.split()[0]}")
    if platform.system() == "Darwin" and platform.machine() != "arm64":
        record("apple-silicon", "FAIL", "MLX は Apple Silicon が必要")
    free_gb = shutil.disk_usage(ROOT).free / 1e9
    record("disk-free", "PASS" if free_gb > 30 else "WARN",
           f"{free_gb:.0f} GB free (実用2モデルで約26GB、bf16込みで約102GB)")
    for name in ("bench.py", "report.py", "fetch_data.py", "ifeval_check.py",
                 "setup.sh", "run_all.sh",
                 "requirements-flung.txt", "requirements-dg.txt"):
        p = ROOT / name
        record(f"file:{name}", "PASS" if p.exists() else "FAIL",
               "" if p.exists() else "ない")
    for name in ("bench.py", "report.py", "fetch_data.py", "ifeval_check.py",
                 "verify_install.py"):
        rc, _, err = run_snippet(
            sys.executable,
            f"import py_compile; py_compile.compile({name!r}, doraise=True)")
        record(f"compile:{name}", "PASS" if rc == 0 else "FAIL", err[-200:])


def check_data(strict):
    expect = {"japanese": 50, "constraint": 50, "bilingual": 100}
    for name, n in expect.items():
        p = ROOT / "data" / f"{name}.jsonl"
        if not p.exists():
            record(f"data:{name}", "FAIL", "ない")
            continue
        rows = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
        uniq = len({r["prompt"] for r in rows})
        ok = len(rows) == n and uniq == n
        record(f"data:{name}", "PASS" if ok else "FAIL",
               f"{len(rows)} rows / {uniq} unique prompts (期待 {n})")
    for name, n in (("gsm8k", 200), ("humaneval", 164), ("ifeval", 200)):
        p = ROOT / "data" / f"{name}.jsonl"
        if not p.exists():
            record(f"data:{name}", "FAIL" if strict else "WARN",
                   "ない。fetch_data.py を実行すること")
            continue
        rows = [l for l in p.read_text().splitlines() if l.strip()]
        record(f"data:{name}", "PASS" if len(rows) == n else "WARN",
               f"{len(rows)} rows (期待 {n})")


# ---- 採点系 ---------------------------------------------------------------
def check_scoring():
    import bench
    cases = [
        ("gsm8k", {"task": "gsm8k", "answer": "42"}, "The answer is 42.", True),
        ("ifeval", {"task": "ifeval",
                    "instruction_id_list": ["keywords:existence"],
                    "kwargs": [{"keywords": ["apple"]}]},
         "I ate an apple.", True),
        ("ifeval-ng", {"task": "ifeval",
                       "instruction_id_list": ["keywords:existence"],
                       "kwargs": [{"keywords": ["apple"]}]},
         "I ate a banana.", False),
        ("checker", {"task": "constraint",
                     "checker": {"type": "contains_all", "words": ["猫"]}},
         "猫がいる。", True),
        ("humaneval", {"task": "humaneval", "prompt": "def f():\n",
                       "prompt_for_scoring": "def f():\n",
                       "test": "def check(f):\n    assert f() == 1\n",
                       "entry_point": "f"},
         "```python\n    return 1\n```", True),
    ]
    for name, task, text, want in cases:
        try:
            got, detail = bench.score(task, text)
            record(f"score:{name}", "PASS" if got == want else "FAIL",
                   f"got={got} want={want} {detail}")
        except Exception as e:
            record(f"score:{name}", "FAIL", e)
    try:
        import report  # noqa: F401
        record("import:report", "PASS")
    except Exception as e:
        record("import:report", "FAIL", e)


# ---- venv / パッケージ ------------------------------------------------------
FAMILY_CHECKS = {
    "flung": {
        "venv": ROOT / ".venv-flung" / "bin" / "python",
        "env": "FLUNG_PYTHON",
        "imports": ["mlx", "transformers", "torch", "numpy",
                    "huggingface_hub", "datasets"],
        "code": """
import importlib, json
out = {}
for m in ["mlx", "transformers", "torch", "numpy", "huggingface_hub", "datasets"]:
    mod = importlib.import_module(m)
    out[m] = getattr(mod, "__version__", "ok")
import mlx.core as mx
out["mlx_sum"] = float(mx.sum(mx.array([1.0, 2.0, 3.0])).item())
import torch
out["mps"] = bool(torch.backends.mps.is_available())
print(json.dumps(out))
""",
    },
    "diffusiongemma": {
        "venv": ROOT / ".venv-dg" / "bin" / "python",
        "env": "DG_PYTHON",
        "imports": ["mlx", "optiq", "transformers", "numpy",
                    "huggingface_hub", "datasets"],
        "code": """
import importlib, json
out = {}
for m in ["mlx", "optiq", "transformers", "numpy", "huggingface_hub", "datasets"]:
    mod = importlib.import_module(m)
    out[m] = getattr(mod, "__version__", "ok")
import mlx.core as mx
out["mlx_sum"] = float(mx.sum(mx.array([1.0, 2.0, 3.0])).item())
from optiq.vlm.diffusion_gemma import load, generate  # noqa: F401
out["optiq_decoder"] = "import ok"
print(json.dumps(out))
""",
    },
}


def family_python(family):
    return Path(os.environ.get(FAMILY_CHECKS[family]["env"],
                               FAMILY_CHECKS[family]["venv"]))


def check_venvs():
    for family, spec in FAMILY_CHECKS.items():
        py = family_python(family)
        if not py.exists():
            record(f"venv:{family}", "FAIL", f"{py} がない。./setup.sh を実行")
            continue
        record(f"venv:{family}", "PASS", str(py))
        rc, out, err = run_snippet(py, spec["code"], timeout=300)
        if rc != 0:
            record(f"packages:{family}", "FAIL", err[-300:])
            continue
        try:
            info = json.loads(out.splitlines()[-1])
        except Exception:
            record(f"packages:{family}", "FAIL", f"出力が読めない: {out[-200:]}")
            continue
        record(f"packages:{family}", "PASS",
               ", ".join(f"{k}={v}" for k, v in info.items()))
        if family == "flung" and info.get("transformers") != "4.57.6":
            record("transformers-pin", "WARN",
                   f"FLUNG 側は 4.57.6 固定のはずが {info.get('transformers')}")
        # pip check: 依存の矛盾が残っていないか
        rc, out, err = run_snippet(
            py, "import subprocess,sys; "
                "r=subprocess.run([sys.executable,'-m','pip','check'],"
                "capture_output=True,text=True); "
                "print(r.stdout.strip() or r.stderr.strip()); "
                "sys.exit(r.returncode)", timeout=300)
        record(f"pip-check:{family}", "PASS" if rc == 0 else "FAIL",
               (out or err)[-300:])


# ---- モデル -----------------------------------------------------------------
def check_model_files(all_variants):
    import bench
    for vname, var in bench.VARIANTS.items():
        practical = var["regime"] == "practical"
        if not practical and not all_variants:
            continue
        d = bench.MODELS_DIR / var["repo"].split("/")[-1]
        if not d.exists():
            record(f"model:{vname}", "FAIL" if practical else "SKIP",
                   f"{d} がない")
            continue
        weights = list(d.rglob("*.safetensors"))
        size_gb = sum(p.stat().st_size for p in d.rglob("*") if p.is_file()) / 1e9
        detail = f"{size_gb:.1f} GB, safetensors {len(weights)} files"
        if var["adapter"] == "flung_mlx":
            script = d / "flung_mlx.py"
            detail += f", flung_mlx.py={'yes' if script.exists() else 'NO'}"
            if not script.exists():
                record(f"model:{vname}", "FAIL", detail)
                continue
        record(f"model:{vname}", "PASS" if weights else "FAIL", detail)


WORKER_CODE = """
import json, sys, time
sys.path.insert(0, {root!r})
import bench
bench.MAX_NEW_TOKENS = 32
vname = {vname!r}
var = bench.VARIANTS[vname]
t0 = time.perf_counter()
adapter = bench.ADAPTERS[var["adapter"]](var["repo"])
load_sec = time.perf_counter() - t0
cfg = bench.SWEEPS[var["family"]][0]
t0 = time.perf_counter()
out = adapter.generate("Reply with exactly: OK", cfg, seed=1)
gen_sec = time.perf_counter() - t0
print("VERIFY_JSON " + json.dumps({{
    "load_sec": round(load_sec, 2), "gen_sec": round(gen_sec, 2),
    "text": out["text"][:200], "tokens": out.get("tokens")}}))
"""


def check_generation(all_variants, timeout):
    import bench
    for vname, var in bench.VARIANTS.items():
        practical = var["regime"] == "practical"
        if not practical and not all_variants:
            continue
        d = bench.MODELS_DIR / var["repo"].split("/")[-1]
        if not d.exists():
            record(f"generate:{vname}", "FAIL" if practical else "SKIP",
                   "モデル未取得")
            continue
        py = family_python(var["family"])
        if not py.exists():
            record(f"generate:{vname}", "FAIL", f"{py} がない")
            continue
        code = WORKER_CODE.format(root=str(ROOT), vname=vname)
        rc, out, err = run_snippet(py, code, timeout=timeout)
        line = [l for l in out.splitlines() if l.startswith("VERIFY_JSON ")]
        if rc != 0 or not line:
            record(f"generate:{vname}", "FAIL", (err or out)[-400:])
            continue
        info = json.loads(line[-1][len("VERIFY_JSON "):])
        ok = bool(info["text"].strip())
        record(f"generate:{vname}", "PASS" if ok else "FAIL",
               f"load {info['load_sec']}s, gen {info['gen_sec']}s, "
               f"out={info['text']!r}")


def check_mock():
    import bench
    prof = bench.PROFILES["smoke"]
    tasks = bench.load_tasks(prof["tasks"], prof["limit"])
    log = ROOT / "results" / "verify-mock.jsonl"
    log.parent.mkdir(exist_ok=True)
    if log.exists():
        log.unlink()
    for vname in prof["variants"]:
        bench.run_variant(vname, prof, tasks, log, mock=True)
    rows = [json.loads(l) for l in log.read_text().splitlines() if l.strip()]
    ok = len(rows) == len(tasks) * len(prof["variants"]) and \
        all("correct" in r for r in rows)
    record("mock-generation", "PASS" if ok else "FAIL",
           f"{len(rows)} rows -> {log}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--quick", action="store_true",
                    help="モデル生成なし (既定)")
    ap.add_argument("--models", action="store_true",
                    help="実モデルをロードして短い生成まで確認")
    ap.add_argument("--all-variants", action="store_true",
                    help="bf16/4bit を含む全 variant (未取得は SKIP)")
    ap.add_argument("--i-audited", action="store_true",
                    help="モデル同梱コードを監査済みであることの明示")
    ap.add_argument("--mock", action="store_true",
                    help="モデルなしで生成経路だけ確認")
    ap.add_argument("--strict", action="store_true",
                    help="外部データ未取得も FAIL にする")
    ap.add_argument("--timeout", type=int, default=1800,
                    help="1モデルあたりの生成確認タイムアウト秒")
    args = ap.parse_args()

    if args.models and not args.i_audited:
        sys.exit("--models はモデル同梱コードを実行します。"
                 "models/ 以下の .py を監査してから --i-audited を付けてください。")

    t0 = time.perf_counter()
    check_env()
    check_data(strict=args.strict or args.models)
    check_scoring()
    check_venvs()
    check_model_files(args.all_variants)
    if args.mock:
        check_mock()
    if args.models:
        check_generation(args.all_variants, args.timeout)

    counts = {s: sum(1 for r in RESULTS if r["status"] == s)
              for s in ("PASS", "WARN", "FAIL", "SKIP")}
    outdir = ROOT / "results"
    outdir.mkdir(exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    report = outdir / f"install-check-{platform.node()}-{stamp}.json"
    report.write_text(json.dumps(
        {"host": platform.node(), "platform": platform.platform(),
         "counts": counts, "checks": RESULTS},
        ensure_ascii=False, indent=2))
    print(f"\nPASS {counts['PASS']} / WARN {counts['WARN']} / "
          f"FAIL {counts['FAIL']} / SKIP {counts['SKIP']} "
          f"({time.perf_counter() - t0:.1f}s)")
    print(f"記録: {report}")
    sys.exit(1 if counts["FAIL"] else 0)


if __name__ == "__main__":
    main()
