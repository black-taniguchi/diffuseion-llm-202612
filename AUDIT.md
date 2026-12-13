# コード監査記録（2026-12-12）

重み（約26GB）を落とさず、コードファイルだけを取得して読んだ記録。
対象は実行経路に乗るものだけ。モデルコードは実行していない。

## 対象と固定した版

- `Xylolabs/flung-8b-MLX-8bit` rev `9b229c8eaaf75fd056b8b2a7b526f24673c1c76e`
  の `flung_mlx.py`（769行、sha256 `5052bf37…e26`）。
  4bit 版 rev `5fc17dda…` の同ファイルはバイト一致。
- `black-forest-labs/flung-8b` rev `38e2406e4850e04e78f2032a7ad4c07e57ce81fe`
  の `configuration_flung.py` / `generation_flung.py` / `modeling_flung.py`。
- `mlx-community/diffusiongemma-26B-A4B-it-OptiQ-4bit`
  rev `30f3c7c7746bf41cfd1a290155cc3b777ab588b9`（同梱コードなし。
  `generation_config.json` の `max_denoising_steps` は 48）。
- PyPI `mlx-optiq` 0.8.11 wheel（sha256 `3f8bb392…a0f`、PyPI 公表値と一致）。
  比較のため 0.3.2 も読んだ。公開 API は両版とも同じ。

`setup.sh` のダウンロードは上記リビジョンに固定し、
`requirements-dg.txt` は `mlx-optiq==0.8.11` に固定した。

## 安全性の確認

- `flung_mlx.py`: import は argparse/json/math/time/pathlib/typing と
  mlx/numpy、遅延 import の transformers のみ。ネットワーク、ファイル
  書き込み、subprocess、eval/exec、pickle はなし（`mx.eval` は MLX の
  遅延評価の確定）。重みはローカルの safetensors を `mx.load` で読むだけ。
  トークナイザはローカルディレクトリから読む（`trust_remote_code` なし）。
- mlx-optiq の DiffusionGemma 経路
  （`optiq/vlm/diffusion_gemma/{generate,loader}.py` と
  `optiq/vlm/_mlxvlm/generate/diffusion.py`、モデル定義）:
  ネットワークは「ローカルに無い場合の snapshot_download」だけ。
  eval/exec/subprocess/pickle/書き込みは実行経路にない
  （convert/lora/sidecar 構築など、呼ばないモジュールにはある）。
  ただし `import optiq` で mlx-lm へのモデル型登録パッチが走り、
  `optiq.vlm` の import で各アーキテクチャの frontend が一通り import される。
  0.8.11 は flask / openai / pygame / ddgs 等をコア依存に持つ
  （0.3.2 のコア依存ははるかに小さい）。専用 venv 前提なら許容範囲だが、
  生成時はネットワーク遮断が望ましい、という既存方針はそのまま。
- 公式 FLUNG bf16 経路は `trust_remote_code=True` が必須（既知）。
  上記3ファイルにネットワーク・書き込み・eval 系はない。

## 見つけた不具合と修正（bench.py 0.3.1）

1. **FLUNG の統計行が本文に混ざっていた。**
   `flung_mlx.py --prompt` は本文の後に
   `[n tokens | x NFE/blk | y s]` を stdout に出す。旧アダプタは
   stdout 全体を回答として採点していたため、GSM8K の「最後の数値」
   抽出が経過秒数を答えとして拾い、ほぼ全問誤判定になる状態だった。
   統計行を分離し、`tokens` / `nfe_per_block` / `gen_sec` として記録する
   ようにした（単体確認済み）。
2. **DiffusionGemma のステップ上限とシードが効いていなかった。**
   mlx-optiq の公開 `generate()` は `max_denoising_steps` も `seed` も
   受け付けない（0.3.2 / 0.8.11 とも）。旧アダプタは受け付ける引数だけ
   渡す作りだったので、スイープ 48/24/12 が全て
   `generation_config.json` の 48 になり、H1 の判定材料が取れない
   状態だった。内部の `stream_diffusion_generate` を直接呼び、
   `max_denoising_steps` と `diffusion_sampler` を渡し、
   `mx.random.seed(seed)` でキャンバス初期化を固定するよう変更。
   実際の `denoising_steps` と生成トークン数も記録する。
   temperature は公開 API 既定の 0.0（greedy）に合わせた。
   温度スケジュール（0.8→0.4）は generation_config から内部適用される。
   空出力時の最大3回再試行は公開 API の挙動を踏襲した。

## 残る未確認事項

- 実機での動作（依存解決、両モデルのロード、生成）は未確認。
  `verify_install.py --models --i-audited` と smoke で確認する。
- FLUNG MLX アダプタは1生成ごとにサブプロセスでモデルをロードする。
  `wall_sec` にはロード時間が混ざる。`gen_sec`（スクリプト内部計測）を
  併記するので、速度比較はそちらを主に見ること。常駐化は smoke の
  実測を見て判断する。
- DiffusionGemma bf16（`google/diffusiongemma-26B-A4B-it`）を
  mlx-optiq ローダで読めるかは未確認（quant 比較をやる場合のみ）。
  リビジョンも未固定。
- mlx-optiq 0.8.11 のローダは vision sidecar のテンソルが
  モデル側に対応しない場合に例外を出す（0.3.2 は黙って読み飛ばしていた）。
  テキスト生成でも sidecar は読み込まれるため、ロード時にここで
  落ちる可能性は実機確認まで残る。

## 追記（2026-12-13、bf16 基本条件への切り替えに伴う再監査）

基本条件を bf16 同士に直したため、未確認だった bf16 経路2本を
コードで再確認した。重みは落としていない。

- **FLUNG bf16 は MPS でそのままでは落ちる。**
  公式 `modeling_flung.py` の `_rope` が
  `torch.arange(0, dim, 2, dtype=torch.float64, device=pos.device)`
  で周波数を float64 で作る。Metal に float64 はなく、PyTorch の
  MPS backend は float64 テンソルの確保自体を TypeError で拒否する
  （公式ドキュメント明記、fallback も効かない）。つまり
  `verify_install.py --models --all-variants` の flung-bf16 生成確認は
  最初の forward で落ちるはずだった。
  対策は bench.py 0.3.4 の `patch_flung_rope_for_mps`:
  同じ float64 計算を CPU で行い、公式実装が最後に `.float()` で
  返す float32 結果だけを MPS へ戻す。角度の精度は公式通りで、
  ダウンロードしたモデル側コードは書き換えない。CPU/CUDA では
  何もしない。あわせて公式 `generate_chat` が返す `n_tokens` /
  `nfe_per_block` を記録するようになった（従来は捨てていた）。
  実機での生成確認は未実施（帰宅後の verify が最初の実測）。
- **DiffusionGemma bf16 は mlx-optiq ローダで読める設計になっている。**
  ローダ `load_diffusion_gemma` は config に `quantization` が
  無ければ量子化を適用せず、`model.sanitize` して `load_weights`
  する。convert 側の `_load_bf16_lazy` が Google 公式 bf16 に対して
  まったく同じ構築＋sanitize＋load_weights を行っており、量子化は
  そこから始まる。つまり bf16 ロードは convert の前提として
  通っている経路。vision tower は公式チェックポイントでは
  シャード内に inline で、sidecar は無いので sidecar 解決は
  None になる。残る実機確認は、51.6GB の `mx.eval` 実体化と
  生成そのものだけ。
- `google/diffusiongemma-26B-A4B-it` のリビジョンを
  `f7f5b7f5fa82ffc52addd066915886d497f5517b` に固定した
  （setup.sh 0.2.2）。複数の独立した派生モデルが同じ値を
  上流リビジョンとして明記していることを確認済み。
