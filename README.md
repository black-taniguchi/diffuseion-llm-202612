# FLUNG 8B vs DiffusionGemma 比較実験

flow matching 言語モデル FLUNG 8B（Black Forest Labs）と
離散拡散モデル DiffusionGemma 26B A4B（Google DeepMind）を、
同じ Mac・同じ問題集合・同じスクリプトで比較する実験キット。
M4 Max と M1 Ultra の両方で同一条件で回すことを前提にしている。

検証する主仮説（事前登録）:
ステップを半分に削ったときの品質低下が、FLUNG の方が小さいか。
詳細は [PROTOCOL.md](PROTOCOL.md)。

## 段取り

```bash
./setup.sh --with-bf16  # 基本条件 (bf16同士) + 量子化の部分比較用モデル取得
```

setup はコードを実行しない。ダウンロード後、`models/` 以下の `.py`
（FLUNG 側は `flung_mlx.py`、DiffusionGemma 側は mlx-optiq のデコーダ）を
読んで監査してから実行すること。ハッシュは `models/code-hashes.json` に残る。

FLUNG 側は transformers==4.57.6、DiffusionGemma 側 (mlx-optiq/mlx-lm) は
transformers 5.x を要求し、1つの venv では解決できない。そのため venv を
`.venv-flung` / `.venv-dg` に分け、`bench.py` が variant ごとに専用 venv の
python で worker を起動する。依存バージョンは初回 setup で
`requirements-flung.lock.txt` / `requirements-dg.lock.txt` に固定される。
2台目には lock ファイル2つを渡して同一環境にする。

インストール確認:

```bash
python3 verify_install.py --quick            # venv・依存・データ・採点系
python3 verify_install.py --mock             # モデルなしで生成経路
python3 verify_install.py --models --i-audited          # 実モデルで短い生成
python3 verify_install.py --models --all-variants --i-audited
```

`--models` はモデル同梱コードを実行するので、監査後に `--i-audited` を付ける。
結果は `results/install-check-*.json` に残る。

```bash
./run_all.sh smoke   # 初期テスト: 既定設定・内蔵タスク数問
./run_all.sh pilot   # パイロット: 既定設定・各タスク20問
./run_all.sh full    # 本番: スイープ全点・シード3回
./run_all.sh quant   # bf16 vs 8/4bit の部分比較 (サブセット)
```

生成時はネットワークを切るのが望ましい。結果は
`results/<hostname>-<profile>-<日時>/results.jsonl` に1生成1行で全記録され、
`report.py` が `results/report-latest/` に集計・note 用原稿・X 投稿原稿を書き出す。
投稿自体はスクリプトでは行わない。

## 条件の内訳

- 基本条件: FLUNG bf16 / DiffusionGemma bf16（量子化で精度を落とした版を基本にしない）
- 量子化の部分比較: FLUNG 8bit・4bit / DiffusionGemma OptiQ-4bit（bf16との差を見る）
- スイープ: FLUNG は steps 16/32/64 × early stop 有無、
  DiffusionGemma は sampler 2種 × ステップ上限 12/24/48
- タスク: GSM8K 200 / HumanEval 164 / IFEval 200 / 日本語指示 50 /
  制約付き生成 50 / 日英対訳ペア 50組 (100問、主判定には入れない)
  （問題集合は `fetch_data.py` が固定シードで一度だけ抽出する。再抽出しない）

## 注意

- FLUNG は CC BY-NC 4.0（研究用・非商用）、DiffusionGemma は Apache 2.0。
- `data/japanese.jsonl` / `data/constraint.jsonl` は各50問・全プロンプト
  一意で、`data/build_builtin_tasks.py` で再生成できる（同型問題の
  パラメータ変種。日本語は要約・指定語・日付抽出・金額抽出・題材作文の
  5タイプ×10、制約は指定語20・文字数15・行頭15）。
- 出力中の日本語文字比率 `jp_ratio` を各生成行に記録する。ステップを
  削ったときに日本語が英語より先に崩れるかを見る観測指標。
- IFEval は `ifeval_check.py`（標準ライブラリのみの再実装、公式
  instruction_id 25種対応）で自動採点する。公式 strict との完全一致は
  保証しない（response_language は文字種+ストップワード判定で近似）。
  両モデルに同一チェッカを当てる対応比較なので絶対値のずれは相殺される。
  対応外の指示は False でなく None（採点不能）として表に出る。
- FLUNG MLX アダプタは単発サブプロセス呼び出しのため、ロード時間が
  生成時間に混ざる可能性がある。smoke で実測し、本番前に常駐化を検討すること。
- HumanEval の採点は生成コードをサブプロセスで実行する。
  専用 venv・ネットワーク遮断の状態で回すこと。

## 結果の公開

詳細は note に書き、評価を X に投稿する（原稿は `report.py` が生成し、
投稿は手動で確認してから）。

## CUDA / Colab 版

Mac 版に加え、CUDA 環境 (設計通りの公式経路) でも同一問題集合・同一スクリプトで回せる。
`colab_cuda.ipynb` を Google Colab で開き、VRAM 80GB 級 (G4 96GB / H100 80GB / A100 80GB) の
ランタイムで上から実行する。bf16 基本条件は Mac 版と同じで、モデルは自動ダウンロードされる
(FLUNG 約18GB / DiffusionGemma 約52GB / Gemma 4 31B 約62GB)。
モデルキャッシュ (`HF_HOME`) と結果 (`results/`) は Google Drive 側
(`MyDrive/diffuseion-llm-202612/`) に置くので、ランタイム切り替えで消えない。
VRAM が足りないランタイムでは、ダウンロード前に assert で止まる。

対象 variant: `flung-bf16` (CUDA 優先、steps 16/32/64 × early stop 有無)、
`dg-bf16-cuda` (transformers 公式経路、entropy-bound、ステップ上限 12/24/48)、
`gemma31-bf16-cuda` (Gemma 4 31B dense AR 対照、greedy)。
Colab では venv を作らないため `FLUNG_PYTHON=$(which python3)` で上書きする。
