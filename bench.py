# -*- coding: utf-8 -*-
# Version: 0.5.1
"""FLUNG 8B vs DiffusionGemma 比較実験ハーネス。

両マシン (M1 Ultra / M5 Max) で同一条件を回すための単一スクリプト。
サブコマンド: doctor / smoke / run / report
生成は 1 件 1 行 JSONL に全記録する。採点は生成と同時に行い、
失敗 (クラッシュ・空出力・打ち切り) も行として残す。
"""
import argparse
import hashlib
import inspect
import json
import os
import platform
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / "models"
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"

# ---- 実験条件の定義 -------------------------------------------------------
# variant: 実際にロードする重み。regime: practical (推奨量子化) /
# quant (bf16 と 8/4bit の部分比較)
VARIANTS = {
    "flung-8bit": {
        "family": "flung", "regime": "practical",
        "repo": "Xylolabs/flung-8b-MLX-8bit", "adapter": "flung_mlx",
    },
    "flung-4bit": {
        "family": "flung", "regime": "quant",
        "repo": "Xylolabs/flung-8b-MLX-4bit", "adapter": "flung_mlx",
    },
    "flung-bf16": {
        "family": "flung", "regime": "quant",
        "repo": "black-forest-labs/flung-8b", "adapter": "flung_torch",
    },
    "dg-optiq4": {
        "family": "diffusiongemma", "regime": "practical",
        "repo": "mlx-community/diffusiongemma-26B-A4B-it-OptiQ-4bit",
        "adapter": "optiq",
    },
    "dg-bf16": {
        "family": "diffusiongemma", "regime": "quant",
        "repo": "google/diffusiongemma-26B-A4B-it", "adapter": "optiq",
    },
    # 対照実験: 拡散化していない dense AR (Gemma 4 31B)。
    # ローカル配置は models/google/gemma-4-31B-it (シンボリックリンク可)。
    "gemma31-bf16": {
        "family": "gemma", "regime": "control",
        "repo": "google/gemma-4-31B-it", "adapter": "mlx_vlm",
    },
    # CUDA (Colab G4 / RTX PRO 6000 Blackwell) 用。
    "dg-bf16-cuda": {
        "family": "diffusiongemma_cuda", "regime": "cuda",
        "repo": "google/diffusiongemma-26B-A4B-it",
        "adapter": "dg_transformers",
    },
    "gemma31-bf16-cuda": {
        "family": "gemma_cuda", "regime": "cuda",
        "repo": "google/gemma-4-31B-it", "adapter": "gemma_transformers",
    },
}

# スイープ軸。既定設定を先頭に置く (品質低下の基準点)。
SWEEPS = {
    "flung": [
        {"steps": 64, "stable_stop": 4},
        {"steps": 32, "stable_stop": 4},
        {"steps": 16, "stable_stop": 4},
        {"steps": 32, "stable_stop": 0},
        {"steps": 64, "stable_stop": 0},
    ],
    "gemma": [
        {"temperature": 0.0},
    ],
    "gemma_cuda": [
        {"temperature": 0.0},
    ],
    "diffusiongemma_cuda": [
        {"sampler": "entropy-bound", "max_steps": 48},
        {"sampler": "entropy-bound", "max_steps": 24},
        {"sampler": "entropy-bound", "max_steps": 12},
    ],
    "diffusiongemma": [
        {"sampler": "confidence-threshold", "max_steps": 48},
        {"sampler": "confidence-threshold", "max_steps": 24},
        {"sampler": "confidence-threshold", "max_steps": 12},
        {"sampler": "entropy-bound", "max_steps": 48},
        {"sampler": "entropy-bound", "max_steps": 24},
    ],
}

PROFILES = {
    # 初期テスト: 既定設定のみ、内蔵タスク数問。動くかどうかの確認用。
    "smoke": {"variants": ["flung-bf16", "dg-bf16"], "sweep": 1,
              "tasks": "builtin", "limit": 4, "seeds": [1]},
    # パイロット: 既定設定のみ各タスク 20 問。数字で結論を言わない。
    "pilot": {"variants": ["flung-bf16", "dg-bf16"], "sweep": 1,
              "tasks": "all", "limit": 20, "seeds": [1]},
    # 本番: bf16 同士が基本。スイープ全点、シード 3 回。
    "full": {"variants": ["flung-bf16", "dg-bf16"], "sweep": None,
             "tasks": "all", "limit": None, "seeds": [1, 2, 3]},
    # 量子化の部分比較: bf16 vs 8/4bit、既定設定・サブセットのみ。
    "quant": {"variants": ["flung-bf16", "flung-8bit", "flung-4bit",
                           "dg-bf16", "dg-optiq4"],
              "sweep": 1, "tasks": "all", "limit": 50, "seeds": [1, 2, 3]},
}

TASK_LIMITS = {"gsm8k": 200, "humaneval": 164, "ifeval": 200,
               "japanese": 50, "constraint": 50, "bilingual": 100}
MAX_NEW_TOKENS = 512

# FLUNG 側は transformers==4.57.6、DiffusionGemma 側 (mlx-optiq/mlx-lm) は
# transformers 5.x を要求し、1つの venv では解決できない。family ごとに
# venv を分け、variant の実行はその venv の python で worker として回す。
FAMILY_PYTHON = {
    "flung": Path(os.environ.get(
        "FLUNG_PYTHON", ROOT / ".venv-flung" / "bin" / "python")),
    "diffusiongemma": Path(os.environ.get(
        "DG_PYTHON", ROOT / ".venv-dg" / "bin" / "python")),
    "gemma": Path(os.environ.get(
        "GEMMA_PYTHON", ROOT / ".venv-dg" / "bin" / "python")),
    "diffusiongemma_cuda": Path(os.environ.get("DG_CUDA_PYTHON", sys.executable)),
    "gemma_cuda": Path(os.environ.get("GEMMA_CUDA_PYTHON", sys.executable)),
}


def local_model_path(repo):
    """setup.sh が落としたローカルコピーがあればそちらを使う (オフライン可)。"""
    nested = MODELS_DIR / repo
    if nested.exists():
        return str(nested)
    d = MODELS_DIR / repo.split("/")[-1]
    return str(d) if d.exists() else repo


# ---- タスク ---------------------------------------------------------------
def load_tasks(kind, limit):
    tasks = []
    if kind in ("builtin", "all"):
        for name in ("japanese", "constraint", "bilingual"):
            path = DATA_DIR / f"{name}.jsonl"
            if path.exists():
                tasks += [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    if kind == "all":
        for name in ("gsm8k", "humaneval", "ifeval"):
            path = DATA_DIR / f"{name}.jsonl"
            if path.exists():
                tasks += [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
            else:
                print(f"[warn] data/{name}.jsonl がない。fetch_data.py を先に実行すること",
                      file=sys.stderr)
    if limit:
        per = {}
        out = []
        for t in tasks:
            per[t["task"]] = per.get(t["task"], 0) + 1
            if per[t["task"]] <= limit:
                out.append(t)
        tasks = out
    else:
        per, out = {}, []
        for t in tasks:
            cap = TASK_LIMITS.get(t["task"], 10**9)
            per[t["task"]] = per.get(t["task"], 0) + 1
            if per[t["task"]] <= cap:
                out.append(t)
        tasks = out
    return tasks


# ---- 採点 -----------------------------------------------------------------
def score(task, text):
    """(正誤 or None, 詳細) を返す。None は自動採点不能 (手採点対象)。"""
    kind = task["task"]
    if not text.strip():
        return False, "empty"
    if kind == "gsm8k":
        nums = re.findall(r"-?\d[\d,]*\.?\d*", text.replace("$", ""))
        if not nums:
            return False, "no_number"
        got = float(nums[-1].replace(",", ""))
        return abs(got - float(task["answer"])) < 1e-6, f"got={got}"
    if kind == "humaneval":
        code = extract_code(text)
        if not code:
            return False, "no_code"
        prog = task.get("prompt_for_scoring", task["prompt"]) + code + "\n" + task["test"] + \
            f"\ncheck({task['entry_point']})\n"
        try:
            r = subprocess.run([sys.executable, "-c", prog],
                               capture_output=True, text=True, timeout=30)
            return r.returncode == 0, (r.stderr.strip().splitlines() or [""])[-1][:200]
        except subprocess.TimeoutExpired:
            return False, "timeout"
    if kind == "ifeval":
        from ifeval_check import score_ifeval
        return score_ifeval(task, text)
    checker = task.get("checker")
    if checker:
        return run_checker(checker, text)
    return None, "manual"


def extract_code(text):
    m = re.search(r"```(?:python)?\n(.*?)```", text, re.S)
    if m:
        return m.group(1)
    # コードブロックがない場合は def 以降を拾う
    i = text.find("def ")
    return text[i:] if i >= 0 else ""


def run_checker(checker, text):
    """内蔵タスク用の機械判定。checker は {"type": ..., ...}"""
    t = checker["type"]
    body = text.strip()
    if t == "contains_all":
        missing = [w for w in checker["words"] if w.lower() not in body.lower()]
        return not missing, f"missing={missing}"
    if t == "char_count":
        n = len(re.sub(r"\s", "", body))
        return abs(n - checker["target"]) <= checker.get("tol", 0), f"chars={n}"
    if t == "bullet_count":
        n = len(re.findall(r"^\s*[-・*]\s", body, re.M))
        return n == checker["count"], f"bullets={n}"
    if t == "max_chars":
        n = len(re.sub(r"\s", "", body))
        return n <= checker["limit"], f"chars={n}"
    if t == "max_words":
        n = len(body.split())
        return n <= checker["limit"], f"words={n}"
    if t == "regex":
        return bool(re.search(checker["pattern"], body, re.S)), ""
    if t == "line_heads":
        heads = "".join(l.strip()[0] for l in body.splitlines() if l.strip())
        return heads.startswith(checker["heads"]), f"heads={heads[:20]}"
    if t == "exact":
        return body == checker["value"], ""
    return None, f"unknown_checker={t}"


# ---- モデルアダプタ ---------------------------------------------------------
class MockAdapter:
    """ハーネス自体の動作確認用。モデルなしで全経路を通す。"""
    def generate(self, prompt, cfg, seed):
        time.sleep(0.01)
        return {"text": "モック回答です。答えは 42 です。", "tokens": 12}


def patch_flung_rope_for_mps(model):
    """公式 modeling_flung._rope を MPS で動く形に差し替える (数値は不変)。

    公式 _rope は torch.arange(..., dtype=torch.float64, device=pos.device)
    で周波数を float64 で作る。Metal には float64 がなく、MPS では
    TypeError になる (PyTorch MPS backend の既知の制限)。同じ float64
    計算を CPU で行い、公式実装が最後に .float() で返す float32 の
    結果だけを元のデバイスへ戻すので、角度の精度は公式通り保たれる。
    ダウンロードしたモデル側コード自体は書き換えない。
    """
    try:
        device = next(model.parameters()).device
    except StopIteration:
        return False
    if device.type != "mps":
        return False
    module = sys.modules.get(type(model).__module__)
    original = getattr(module, "_rope", None) if module else None
    if original is None or getattr(original, "_mps_safe", False):
        return False

    def _rope_mps_safe(pos, dim, theta):
        return original(pos.detach().to("cpu"), dim, theta).to(pos.device)

    _rope_mps_safe._mps_safe = True
    module._rope = _rope_mps_safe
    return True


class FlungTorchAdapter:
    """公式 bf16 (transformers + trust_remote_code)。Mac では MPS。"""
    def __init__(self, repo):
        import torch
        from transformers import AutoModel, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(
            local_model_path(repo), trust_remote_code=True)
        self.model = AutoModel.from_pretrained(
            local_model_path(repo), trust_remote_code=True,
            dtype=torch.bfloat16)
        dev = ("cuda" if torch.cuda.is_available() else
               "mps" if torch.backends.mps.is_available() else "cpu")
        self.model = self.model.to(dev).eval()
        patch_flung_rope_for_mps(self.model)

    def generate(self, prompt, cfg, seed):
        msgs = [{"role": "user", "content": prompt}]
        out = self.model.generate_chat(
            msgs, self.tok, steps=cfg["steps"], stable_stop=cfg["stable_stop"],
            max_new_tokens=MAX_NEW_TOKENS, seed=seed)
        text = out["text"] if isinstance(out, dict) else str(out)
        result = {"text": text,
                  "tokens": out.get("n_tokens") if isinstance(out, dict)
                  else len(self.tok.encode(text))}
        if isinstance(out, dict) and out.get("nfe_per_block") is not None:
            result["nfe_per_block"] = out["nfe_per_block"]
        return result


_FLUNG_STATS_RE = re.compile(
    r"\n\[(\d+) tokens \| ([0-9.]+) NFE/blk \| ([0-9.]+)s\]\s*$")


def parse_flung_mlx_stdout(stdout):
    """flung_mlx.py の stdout 末尾の統計行を本文から分離する。

    統計行 "[n tokens | x NFE/blk | y s]" を残すと GSM8K の
    「最後の数値」抽出が経過秒数を答えとして拾う (2026-12-12 監査で発見)。
    """
    m = _FLUNG_STATS_RE.search(stdout)
    if not m:
        return {"text": stdout.strip(), "tokens": None}
    return {"text": stdout[:m.start()].strip(),
            "tokens": int(m.group(1)),
            "nfe_per_block": float(m.group(2)),
            "gen_sec": float(m.group(3))}


class FlungMlxAdapter:
    """Xylolabs MLX ビルド同梱の flung_mlx.py をサブプロセスで呼ぶ。

    CLI の詳細は監査時に --help で確認し、必要ならここを直す。
    ロード時間を生成時間に含めないため、smoke で単発呼び出しの
    オーバーヘッドを測って記録する (本番前に要確認事項)。
    """
    def __init__(self, repo):
        self.dir = MODELS_DIR / repo.split("/")[-1]
        self.script = self.dir / "flung_mlx.py"
        if not self.script.exists():
            raise FileNotFoundError(
                f"{self.script} がない。setup.sh でダウンロードし、監査してから実行すること")

    def generate(self, prompt, cfg, seed):
        cmd = [sys.executable, str(self.script), "--model", str(self.dir),
               "--prompt", prompt, "--steps", str(cfg["steps"]),
               "--stable-stop", str(cfg["stable_stop"]),
               "--max-new-tokens", str(MAX_NEW_TOKENS), "--seed", str(seed)]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
        if r.returncode != 0:
            raise RuntimeError(r.stderr.strip()[-500:])
        return parse_flung_mlx_stdout(r.stdout)


def strip_gemma_channels(text):
    """Gemma の channel マーカーと思考ブロックを本文から除く。

    実機確認 (2026-12-12) で出力が "<|channel>thought\n<channel|>OK" の
    形で返った。思考本文が入ると採点 (数値抽出・制約判定) を汚すため、
    thought ブロックごと落とし、残った特殊トークン表記も除く。
    """
    text = re.sub(r"<\|channel>thought.*?<channel\|>", "", text, flags=re.S)
    text = re.sub(r"<\|[^>]*>", "", text)
    text = re.sub(r"<channel\|>", "", text)
    return text.strip()


class OptiqAdapter:
    """DiffusionGemma (mlx-optiq 同梱デコーダ)。

    公開 API の generate() は max_denoising_steps と seed を受け付けない
    (mlx-optiq 0.3.2 / 0.8.11 とも確認。2026-12-12 監査)。そのまま使うと
    ステップ上限スイープ 48/24/12 が全て generation_config の 48 になり、
    シードも効かない。内部の stream_diffusion_generate を直接呼び、
    mx.random.seed でキャンバス初期化の乱数を固定する。
    temperature は公開 API の既定 0.0 (greedy) に合わせる。温度スケジュール
    (t_max 0.8 -> t_min 0.4) は generation_config 側で内部適用される。
    """
    def __init__(self, repo):
        import mlx.core as mx
        from optiq.vlm.diffusion_gemma import load
        from optiq.vlm._mlxvlm.generate.diffusion import (
            stream_diffusion_generate)
        self._mx = mx
        self._stream = stream_diffusion_generate
        self.model, self.tok = load(local_model_path(repo))

    def generate(self, prompt, cfg, seed):
        text_prompt = self.tok.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False, add_generation_prompt=True)
        ids = self.tok.encode(text_prompt, add_special_tokens=True)
        input_ids = self._mx.array(ids, dtype=self._mx.int32)[None]
        # 公開 generate() と同じく、空出力 (キャンバス崩壊) は最大3回まで再試行。
        # シードは最初に1回だけ固定し、再試行では乱数列を進める。
        self._mx.random.seed(seed)
        text, last = "", None
        for _attempt in range(3):
            text = ""
            for r in self._stream(
                    self.model, self.tok, self.tok, input_ids, None, None,
                    max_tokens=MAX_NEW_TOKENS, skip_special_token_ids=set(),
                    temperature=0.0,
                    max_denoising_steps=cfg["max_steps"],
                    diffusion_sampler=cfg["sampler"]):
                last = r
                if not getattr(r, "is_draft", False):
                    text += r.text
            if text.strip():
                break
        return {"text": strip_gemma_channels(text),
                "tokens": getattr(last, "generation_tokens", None) or None,
                "denoising_steps": getattr(
                    last, "diffusion_denoising_steps", None)}


class MlxVlmAdapter:
    """Gemma 4 31B dense AR (mlx-vlm)。対照実験用。

    temperature=0 (greedy) で DiffusionGemma 側の既定に合わせる。
    thinking は使わない (チャットテンプレート既定)。
    """
    def __init__(self, repo):
        import mlx.core as mx
        from mlx_vlm import load, generate
        from mlx_vlm.prompt_utils import apply_chat_template
        self._mx = mx
        self._generate = generate
        self._apply = apply_chat_template
        self.model, self.processor = load(local_model_path(repo))

    def generate(self, prompt, cfg, seed):
        self._mx.random.seed(seed)
        formatted = self._apply(self.processor, self.model.config, prompt)
        out = self._generate(
            model=self.model, processor=self.processor, prompt=formatted,
            max_tokens=MAX_NEW_TOKENS,
            temperature=cfg.get("temperature", 0.0), verbose=False)
        text = getattr(out, "text", None)
        if text is None:
            text = str(out)
        return {"text": strip_gemma_channels(text),
                "tokens": getattr(out, "generation_tokens", None)}


class DgTransformersAdapter:
    """DiffusionGemma bf16 (transformers 公式経路、CUDA)。"""
    def __init__(self, repo):
        import torch
        from transformers import DiffusionGemmaForBlockDiffusion, AutoProcessor
        self._torch = torch
        self.processor = AutoProcessor.from_pretrained(repo)
        self.model = DiffusionGemmaForBlockDiffusion.from_pretrained(
            repo, dtype=torch.bfloat16).to("cuda").eval()

    def generate(self, prompt, cfg, seed):
        self._torch.manual_seed(seed)
        inputs = self.processor.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=True,
            add_generation_prompt=True, return_dict=True,
            return_tensors="pt").to("cuda")
        gen_cfg = self.model.generation_config
        gen_cfg.max_denoising_steps = cfg["max_steps"]
        out = self.model.generate(
            **inputs, max_new_tokens=MAX_NEW_TOKENS,
            generation_config=gen_cfg)
        seq = out.sequences[0] if hasattr(out, "sequences") else out[0]
        # sequences はプロンプト込み (公式例も [input_len:] で切る)。
        # 切らないと採点・jp_ratio・tok/sec がプロンプトで汚れる。
        seq = seq[inputs["input_ids"].shape[-1]:]
        text = self.processor.decode(seq, skip_special_tokens=True)
        return {"text": strip_gemma_channels(text),
                "tokens": int(seq.shape[-1])}


class GemmaTransformersAdapter:
    """Gemma 4 31B bf16 (transformers、CUDA)。対照実験用。"""
    def __init__(self, repo):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor
        self._torch = torch
        self.processor = AutoProcessor.from_pretrained(repo)
        self.model = AutoModelForImageTextToText.from_pretrained(
            repo, dtype=torch.bfloat16).to("cuda").eval()

    def generate(self, prompt, cfg, seed):
        self._torch.manual_seed(seed)
        inputs = self.processor.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=True,
            add_generation_prompt=True, return_dict=True,
            return_tensors="pt").to("cuda")
        out = self.model.generate(
            **inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)
        seq = out[0][inputs["input_ids"].shape[-1]:]
        text = self.processor.decode(seq, skip_special_tokens=True)
        return {"text": strip_gemma_channels(text),
                "tokens": int(seq.shape[-1])}


ADAPTERS = {"flung_torch": FlungTorchAdapter, "flung_mlx": FlungMlxAdapter,
            "optiq": OptiqAdapter, "mlx_vlm": MlxVlmAdapter,
            "dg_transformers": DgTransformersAdapter,
            "gemma_transformers": GemmaTransformersAdapter}


# ---- 実行 -----------------------------------------------------------------
def env_info():
    info = {"platform": platform.platform(), "machine": platform.machine(),
            "python": sys.version.split()[0], "hostname": platform.node()}
    for cmd, key in [(["sysctl", "-n", "machdep.cpu.brand_string"], "cpu"),
                     (["sysctl", "-n", "hw.memsize"], "mem_bytes")]:
        try:
            info[key] = subprocess.run(cmd, capture_output=True, text=True,
                                       timeout=5).stdout.strip()
        except Exception:
            pass
    return info


def run_variant(vname, prof, tasks, log_path, mock=False):
    """1 variant 分をこのプロセスで実行し、結果を log_path に追記する。"""
    var = VARIANTS[vname]
    sweeps = SWEEPS[var["family"]]
    if prof["sweep"]:
        sweeps = sweeps[:prof["sweep"]]
    try:
        adapter = MockAdapter() if mock else ADAPTERS[var["adapter"]](var["repo"])
    except Exception as e:  # ロード失敗も結果として残す
        with log_path.open("a") as f:
            f.write(json.dumps({"variant": vname, "error": f"load: {e}"},
                               ensure_ascii=False) + "\n")
        print(f"[error] {vname} load failed: {e}", file=sys.stderr)
        return
    # ウォームアップ (計測に入れない)
    try:
        adapter.generate("Say OK.", sweeps[0], seed=0)
    except Exception as e:
        print(f"[warn] {vname} warmup failed: {e}", file=sys.stderr)
    for cfg in sweeps:
        for seed in prof["seeds"]:
            for task in tasks:
                rec = {"variant": vname, "repo": var["repo"],
                       "regime": var["regime"], "cfg": cfg, "seed": seed,
                       "task": task["task"], "task_id": task["id"],
                       "lang": task.get("lang"), "pair_id": task.get("pair_id"),
                       "prompt_sha": hashlib.sha256(
                           task["prompt"].encode()).hexdigest()[:12]}
                t0 = time.perf_counter()
                try:
                    out = adapter.generate(task["prompt"], cfg, seed)
                    rec["wall_sec"] = round(time.perf_counter() - t0, 3)
                    rec["output"] = out["text"]
                    rec["out_tokens"] = out.get("tokens")
                    for k in ("gen_sec", "nfe_per_block", "denoising_steps"):
                        if out.get(k) is not None:
                            rec[k] = out[k]
                    rec["out_chars"] = len(out["text"])
                    # 日本語崩壊の観測用: 出力中の日本語文字比率。
                    # 英語化・言語切替が起きるとここが落ちる。
                    jp = len(re.findall(r"[ぁ-んァ-ヶ一-龠]", out["text"]))
                    rec["jp_ratio"] = round(jp / max(1, rec["out_chars"]), 3)
                    if rec["wall_sec"] > 0:
                        rec["chars_per_sec"] = round(
                            rec["out_chars"] / rec["wall_sec"], 2)
                        if out.get("tokens"):
                            rec["tok_per_sec"] = round(
                                out["tokens"] / rec["wall_sec"], 2)
                    ok, detail = score(task, out["text"])
                    rec["correct"], rec["score_detail"] = ok, detail
                except Exception as e:
                    rec["wall_sec"] = round(time.perf_counter() - t0, 3)
                    rec["error"] = str(e)[:500]
                    rec["correct"] = False
                with log_path.open("a") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"done {vname} cfg={cfg}", flush=True)


def run_profile(profile_name, mock=False, variants=None):
    prof = PROFILES[profile_name]
    tasks = load_tasks(prof["tasks"], prof["limit"])
    if not tasks:
        sys.exit("タスクが空。data/ を確認すること")
    stamp = time.strftime("%Y%m%d-%H%M%S")
    outdir = RESULTS_DIR / f"{platform.node()}-{profile_name}-{stamp}"
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "env.json").write_text(json.dumps(
        {"profile": profile_name, "mock": mock, **env_info(),
         "family_python": {k: str(v) for k, v in FAMILY_PYTHON.items()}},
        ensure_ascii=False, indent=2))
    log_path = outdir / "results.jsonl"
    print(f"profile={profile_name} tasks={len(tasks)} -> {log_path}")
    for vname in (variants or prof["variants"]):
        if mock:
            run_variant(vname, prof, tasks, log_path, mock=True)
            continue
        py = FAMILY_PYTHON[VARIANTS[vname]["family"]]
        if not py.exists():
            msg = f"{py} がない。./setup.sh で venv を作ること"
            with log_path.open("a") as f:
                f.write(json.dumps({"variant": vname, "error": msg},
                                   ensure_ascii=False) + "\n")
            print(f"[error] {vname}: {msg}", file=sys.stderr)
            continue
        # family 専用 venv の python で worker として実行する。
        r = subprocess.run(
            [str(py), str(ROOT / "bench.py"), "worker",
             "--profile", profile_name, "--variant", vname,
             "--log", str(log_path)])
        if r.returncode != 0:
            print(f"[error] {vname} worker exited {r.returncode}",
                  file=sys.stderr)
    print(f"完了: {log_path}")
    return outdir


def doctor():
    print(json.dumps(env_info(), ensure_ascii=False, indent=2))
    for mod in ("mlx", "transformers", "torch", "numpy", "optiq", "datasets"):
        try:
            m = __import__(mod)
            print(f"{mod}: {getattr(m, '__version__', 'ok')}")
        except Exception as e:
            print(f"{mod}: NOT INSTALLED ({e})")
    for fam, py in FAMILY_PYTHON.items():
        print(f"venv[{fam}]: {py} exists={'yes' if py.exists() else 'no'}")
    for vname, var in VARIANTS.items():
        d = MODELS_DIR / var["repo"].split("/")[-1]
        print(f"{vname}: {var['repo']} local={'yes' if d.exists() else 'no'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("doctor")
    w = sub.add_parser("worker", help="family 専用 venv 内で1 variant を実行")
    w.add_argument("--profile", required=True, choices=list(PROFILES))
    w.add_argument("--variant", required=True, choices=list(VARIANTS))
    w.add_argument("--log", required=True)
    for name in ("smoke", "run"):
        p = sub.add_parser(name)
        p.add_argument("--profile", default="smoke" if name == "smoke" else "pilot",
                       choices=list(PROFILES))
        p.add_argument("--mock", action="store_true", help="モデルなしで経路確認")
        p.add_argument("--variants", nargs="*", choices=list(VARIANTS))
    args = ap.parse_args()
    if args.cmd == "doctor":
        doctor()
    elif args.cmd == "worker":
        prof = PROFILES[args.profile]
        run_variant(args.variant, prof,
                    load_tasks(prof["tasks"], prof["limit"]),
                    Path(args.log))
    else:
        run_profile(args.profile, mock=args.mock, variants=args.variants)
