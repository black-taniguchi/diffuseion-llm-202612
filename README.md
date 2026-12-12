# FLUNG 8B vs DiffusionGemma 比較実験

flow matching 言語モデル FLUNG 8B（Black Forest Labs）と
離散拡散モデル DiffusionGemma 26B A4B（Google DeepMind）を、
同じ Mac・同じ問題集合・同じスクリプトで比較する実験キット。
M1 Ultra と M5 Max の両方で同一条件で回すことを前提にしている。

検証する主仮説（事前登録）:
ステップを半分に削ったときの品質低下が、FLUNG の方が小さいか。
詳細は [PROTOCOL.md](PROTOCOL.md)。

## 段取り

```bash
./setup.sh              # venv + 依存 + 実用条件の2モデル取得 (約26GB)
./setup.sh --with-bf16  # 量子化の部分比較もやる場合 (追加で約76GB)
```

setup はコードを実行しない。ダウンロード後、`models/` 以下の `.py`
（FLUNG 側は `flung_mlx.py`、DiffusionGemma 側は mlx-optiq のデコーダ）を
読んで監査してから実行すること。ハッシュは `models/code-hashes.json` に残る。

依存バージョンは初回 setup で `requirements.lock.txt` に固定される。
2台目には lock ファイルを渡して同一環境にする。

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

- 実用条件: FLUNG MLX 8bit（9.61GB）/ DiffusionGemma OptiQ-4bit（16.7GB）
- 量子化の部分比較: FLUNG bf16・8bit・4bit / DiffusionGemma bf16・OptiQ-4bit
- スイープ: FLUNG は steps 16/32/64 × early stop 有無、
  DiffusionGemma は sampler 2種 × ステップ上限 12/24/48
- タスク: GSM8K 200 / HumanEval 164 / IFEval 200 / 日本語指示 50 / 制約付き生成 50
  （問題集合は `fetch_data.py` が固定シードで一度だけ抽出する。再抽出しない）

## 注意

- FLUNG は CC BY-NC 4.0（研究用・非商用）、DiffusionGemma は Apache 2.0。
- `data/japanese.jsonl` / `data/constraint.jsonl` は各50問・全プロンプト
  一意で、`data/build_builtin_tasks.py` で再生成できる（同型問題の
  パラメータ変種。日本語は要約・指定語・日付抽出・金額抽出・題材作文の
  5タイプ×10、制約は指定語20・文字数15・行頭15）。
- 出力中の日本語文字比率 `jp_ratio` を各生成行に記録する。ステップを
  削ったときに日本語が英語より先に崩れるかを見る観測指標。
- IFEval の公式チェッカは未組み込み（自動採点は None になる）。
  公式実装を入れるか、手採点に回すかは本番前に決める。
- FLUNG MLX アダプタは単発サブプロセス呼び出しのため、ロード時間が
  生成時間に混ざる可能性がある。smoke で実測し、本番前に常駐化を検討すること。
- HumanEval の採点は生成コードをサブプロセスで実行する。
  専用 venv・ネットワーク遮断の状態で回すこと。

## 結果の公開

詳細は note に書き、評価を X に投稿する（原稿は `report.py` が生成し、
投稿は手動で確認してから）。
