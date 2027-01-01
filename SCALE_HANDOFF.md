# 学習データ拡大の引き継ぎ

2026-12-20に実行ID `scale-v1` を開始した。全候補の実行台帳は manifest.parquet（ローカル出力 `runs/scale-v1/manifest.parquet`）、現在の取得件数と比較結果は PROGRESS.md（ローカル出力 `runs/scale-v1/PROGRESS.md`）。最初のパイロットの結果は [RESULTS.md](RESULTS.md) にある。

## 入力と検証分割

- 既存の学習・検証空域分割を維持し、重複候補とMaNGA・xGASS候補を隔離した。学習246,483件、検証29,790件まで台帳を作成。BGS Groupの恒星質量を学習48,898件・検証5,841件で利用できる。条件と原本ハッシュは audit.json（ローカル出力 `runs/scale-v1/audit.json`）。
- 実画像の比較は予め選んだ検証512件の取得を先行させ、3件の取得失敗を記録して509件を固定した。このうち恒星質量ラベルのある113件で全手法・全サイズを比較する。学習側は前回の有効256画像を先頭に再利用し、今回の層化順で候補を追加する。各サイズは同じ順番の入れ子。検証画像には対応する質量ラベルがなくても検索評価に使う。
- RAW画像はDR9の128×128、0.262秒角/画素、grzの線形フラックスFITS。各バッチで画像・URL・チェックサム・品質・派生特徴を確定する。CNN用の校正は固定したasinh尺度0.04、4×4区画平均による32×32。PCA・CCA・回帰器はサイズごとの学習集合で適合。CNNの早期停止は学習空域内の別ブロックで決め、外側の固定検証は早期停止に使用しない。
- 大標本の参照比較はBGS Groupの静止系g−r色と分光を用い、画像ピクセルの比較とは別に記録した。学習29件〜48,898件、同じ検証5,841件、12段階。比較対象の質量はFastSpecFit由来のカタログ値である。
- MaNGAはDR17公開MAPSを取得し、Dₙ4000、Hα等価幅、Hδₐを4つの半径帯で測定。主ラベルは外環1.2–1.5 Rₑと内環0.3–0.6 RₑのDₙ4000差。両環に5つ以上の有効な独立DAPビンを要求し、MAPSのDAPQUALとDRP3QUALがともに0の観測を採用。繰り返し撮像は解像度・有効ビン数で一銀河一観測にした。DAPallから開口カバレッジRCOV90も照合。最終評価側のDESI銀河36件はMAPS取得・比較の対象から除いた。[SDSS DR17データアクセス](https://www.sdss4.org/dr17/manga/manga-data/data-access/) · [DAPall仕様](https://sdss-mangadap.readthedocs.io/en/3.0.1/metadatamodel.html)
- MaNGAの予測比較は粗い空域（NSIDE=8）または既知の銀河群を共有する対象をまとめて5分割する。各ブロックを評価側に回し、誤差差の区間を2,000回のブロック再標本化で推定。外部対象は今回の画像モデルの学習から隔離済み。131件は既存DESI分光VAEの学習集合に含まれる。

## 取得と再開

最初の4,096件の画像取得プロセスの後、全学習候補246,483件まで同じキューを継続するローカルプロセスを起動した。進捗は `runs/scale-v1/acquisition.jsonl` にバッチ単位で追記される。1,024から8,192件まではCNNを含む比較を行い、それ以降の自動チェックポイントではA〜Eを比較する。学習画像一式はFITSだけで約46 GiBと見積もった。ローカルに保存し、空き容量を監視する。実測の約1.4〜1.7件/秒では全件取得は約40〜50時間で、PCや接続の停止時は再開が必要。

取得を再開する場合は、まず同じキューの既存プロセスを確認する。再起動時はプロセスID依存の引数を空にする。共有ボリュームに切り替える場合は `GALAXY_TAXONOMY_RAW` を設定し、キャッシュの入力原本と既存FITSのディレクトリを引き継ぐ。

```sh
uv pip sync requirements.txt
.venv/bin/python -m pytest -q
.venv/bin/python scripts/01_manifest.py --config configs/scale.yaml
.venv/bin/python scripts/09_acquire_scale.py --config configs/scale.yaml --reuse-pilot
caffeinate -i sh scripts/run_scale.sh "" 246483
```

個別工程の再実行。

```sh
.venv/bin/python scripts/10_manga_labels.py --config configs/scale.yaml --retry-failed
.venv/bin/python scripts/11_learning_curves.py --config configs/scale.yaml --mode catalog
.venv/bin/python scripts/11_learning_curves.py --config configs/scale.yaml --mode image --max-size 1024 --neural
.venv/bin/python scripts/12_manga_comparison.py --config configs/scale.yaml
.venv/bin/python scripts/13_manga_pixel_validation.py --config configs/scale.yaml --training-size 512 --retry-failed
.venv/bin/python scripts/14_scale_report.py --config configs/scale.yaml
```

## 画像データの利用

`image_shards/part-*.parquet` と `pilot_reused.parquet` を `targetid` と `split` で台帳に結合する。再試行した行は同じIDの最新バッチを取り、パイロット再利用分は取得時の先頭順序を維持する。 `status == "ok"` の行に `fits_path`、`sha256`、`cx`、`cy`、開口測光特徴がある。FITSのg・r・z線形フラックスと学習向けの32×32入力を両方保存した。

```python
pixels = np.frombuffer(row.cnn32, dtype="<f2").reshape(3, 32, 32)
mask = np.unpackbits(np.frombuffer(row.cnn32_mask, dtype=np.uint8), count=3072)
mask = mask.reshape(3, 32, 32).astype(bool)
```

## 失敗と修正

- CCAのカタログ側が1列のとき、予測配列の形状が一次元になり、残差計算が行数の二乗に放送される問題を発見した。行列の形状を復元して再実行し、全12段階の完走を確認した。
- MaNGAの初回観測表では空表との連結でTARGETIDがfloat64に変換された。PLATEIFUから元の厳密なint64 IDを台帳で復元し、集計と照合を再実行した。外部ラベルに丸めたIDは残していない。
- 有効半径がないMaNGA観測は、DAPの形状異常フラグに基づき無効として監査表に記録。配信エラーの残数、採用・除外理由は manga_label_summary.json（ローカル出力 `runs/scale-v1/manga_label_summary.json`） に記録した。
- MaNGAの実画像転用スクリプトは初回にCLI関数とローカル変数の名前が衝突。修正後に再実行し、初回ログは実行ディレクトリに保管した。

## 配信と外部結果の解釈

今回の作業領域ではDR9の線形FITSを取得した。公開のDR9フルcoadd、既存の大規模切り出し、他リリースの画像配布も確認した。既存のDR9画像セットはGlobus上の巨大なHDF5単位で、分光母集団との一致率や同一カットアウト仕様を確認できるまでは切り替えていない。DR10やDR8の画像を混ぜると配信元・バンド・処理の差が学習サイズと交絡する。全件取得の制約はディスク容量より画像配信の速度にある。[Legacy Surveys DR9仕様](https://www.legacysurvey.org/dr9/description/) · [既存のDR9大規模切り出し](https://github.com/georgestein/ssl-legacysurvey)

質量カタログとMaNGAは別の評価量。前者の学習曲線は恒星質量の予測を確認し、後者は別装置で観測した半径方向の分光勾配を予測する。独立取得したMaNGAラベルを使っても、既存VAEの事前学習に含まれる天体は明示する。xGASSのH I比較は対象数の不足で保留。


## 2,048件と4,096件の節目

既存の画像取得・学習プロセスはそのまま継続し、監視スクリプトは学習結果の公開を待ってMaNGAの比較を行う。MaNGAの検証149件、目的値、57空域・群ブロック、5分割は512件モデルの比較から固定した。2,048件・4,096件の結果は CCA改善幅の報告（ローカル出力 `runs/scale-v1/cca_size_comparison/REPORT.md`） に集約する。DESIは同じ113件・90ブロックで恒星質量を比較。区間は対応あり2,000回のブロック再標本化に基づく。改善幅から1,024件での改善幅を引いた値も、同じ対象で評価する。各サイズのMaNGA個別予測と重みのハッシュは `runs/scale-v1/manga_pixel_curve/n件数/` に保存する。

ローカルの4,096件監視は `scripts/run_cca_milestones.sh`。実行ログは `runs/scale-v1/cca-milestones.log`。画像取得プロセスとは別で、完了済みのMaNGA評価を再計算せず、指標を集約する。

## 70,000件の比較

2026-12-21、取得済み画像から学習ペア70,000件を固定した。比較には前回と同じ検証画像509件を使い、BGS Groupの恒星質量が有効な113銀河でMAEを計算した。MaNGA側も既報と同じ149銀河、57空域・群ブロック、5分割を使用した。70,000件の学習IDは `curves_image/n70000-training.parquet`。学習側の恒星質量有効件数は13,880。最終評価分割は使用していない。

- 65,536件・70,000件でA〜Eを実行。以前の65,536件に向けた自動評価は実際には65,484件で始まったため、今回、厳密に65,536件でも評価した。過去の65,484件の行は実際の学習数として保存した。
- MaNGAの比較を8,192・16,384・32,768・65,536・70,000件に拡張した。CCA・画像PCAはDESI側で固定し、MaNGAの予測器は元のブロック分割で適合した。
- 70,000件のCNN–MLPは初期値42・43・44。先行実験に合わせて最大25 epoch、早期停止5 epoch、学習時バッチ64を維持。4,096件の計算ベンチマークではCPUが速かったためCPUで実行した。MaNGAのCNNは既報と同じ初期値42を使う。
- 手法別学習曲線（ローカル出力 `runs/scale-v1/curves_image/learning_curves.png`） · 手法別精度（ローカル出力 `runs/scale-v1/curves_image/metrics.csv`） · DESIとMaNGAのCCA改善幅（ローカル出力 `runs/scale-v1/cca_size_comparison/REPORT.md`） · 全候補の画像取得・索引状況（ローカル出力 `runs/scale-v1/database_coverage.json`）

```sh
.venv/bin/python scripts/11_learning_curves.py --config configs/scale.yaml --mode image --min-size 70000 --max-size 70000 --neural --append --device cpu
.venv/bin/python scripts/13_manga_pixel_validation.py --config configs/scale.yaml --training-size 70000 --fixed-cohort
.venv/bin/python scripts/15_cca_size_comparison.py --config configs/scale.yaml
.venv/bin/python scripts/14_scale_report.py --config configs/scale.yaml
```

## 全規模解析・改良版マルチモーダル・分類・方位角対照（2026-12-23）

全開発候補の画像取得完了（学習243,195件・検証29,076件、SQLite索引済み、ディスク残約23 GiBのため新規FITS取得は実施せず）を受け、以下の4工程を実行した。DESI最終評価分割（`test`）は引き続き未開封。詳細は 全規模解析報告（ローカル出力 `runs/scale-v1/FULL_SCALE_REPORT.md`）。

1. **全規模ベンチマーク（`scripts/17_full_scale_benchmark.py`）**：学習243,195件・検証29,076件（`group_logmstar` 5,716件・460ブロック、FastSpecFit 29,076件・1,305ブロック）およびMaNGA 149件（`Dn4000`、`Hα EW`、`Hδₐ` 勾配）で `A0_z_total_grz`〜`E_cca4_common` を2分光シード（20261218 / 20261219）で評価。`D_concat`（0.1049 dex）は画像単独（0.1256）・分光単独（0.1268）を明確に上回り、`E_cca2_residual` との差は +0.00000 dex に収束。
2. **改良版マルチモーダルエンコーダ `SharedPrivateNetV2`（`scripts/18_improved_multimodal.py`）**：球面正規化を対照射影ヘッドへ分離し、残差CNN＋測光MLP＋交差モーダル復元＋スケール不変直交化・分散下限を導入。学習91,641件（内部HEALPix停止検証4,096件）・3初期値（42・43・44）で、双方向検索 Recall@10 が **62.3% / 62.2%**（CCA 38.1% / 42.5%）、$R^2(c_{\text{img}} \to c_{\text{spec}}) = 0.924$、$\max|\rho(c, u)| \le 0.082$ を達成。検証29,076件では `fs_age`（+0.058 Gyr）、`fs_log_ssfr`（+0.017 dex）、`fs_tauv`（+0.003）、`observed_dn4000`（+0.0037）で12次元 `V2_joint` が44次元 `D_concat` を有意に上回った。MaNGA 149件では95%区間がゼロを含み優位未確定。
3. **全規模連続分類体系・双方向実画像アトラス（`scripts/19_scale_taxonomy.py`）**：内在次元は `shared=3.98`、`paired=8.22`、`image=6.25`、`spectrum=5.52`。GMM（`k=1..10`）はBICが単調減少・空域ARI 0.57–0.60 で連続多様体が主構造であることを確認。`common` は質量・年齢・$D_n4000$・色、`img_private` は非対称性・集中度・サイズ、`spec_private` は減光・分光残差へ綺麗に分離。画像のみからの10成分割当一致率は 67.0%（高信頼度帯で 92.6%）。双方向実画像＋DESI実スペクトル例を examples_bidirectional.png（ローカル出力 `runs/scale-v1/taxonomy_v2/examples_bidirectional.png`） に出力。
4. **大規模方位角対照実験（`scripts/20_scale_ablation.py`）**：学習2,000件・検証1,000件（368ブロック、128×128 FITS、3乱数）。`image_only` の恒星質量では空間分解された銀河（`r50 > 8 px`）で `global` `+0.0010` に対し `all` 環別スクランブルが **`+0.0179 [+0.0049, +0.0374]`** 有意に悪化、顔向き銀河（`q > 0.7`）でも `all` **`+0.0069 [+0.0012, +0.0160]`** 悪化。一方 `observed_dn4000` では `radial_only` が最良だった。

```sh
HOME=/tmp MPLCONFIGDIR=/tmp .venv/bin/python scripts/17_full_scale_benchmark.py --config configs/scale.yaml
HOME=/tmp MPLCONFIGDIR=/tmp .venv/bin/python scripts/18_improved_multimodal.py --config configs/scale.yaml --max-train 100000 --epochs 20 --patience 5 --seeds 42 43 44
HOME=/tmp MPLCONFIGDIR=/tmp .venv/bin/python scripts/19_scale_taxonomy.py --config configs/scale.yaml
HOME=/tmp MPLCONFIGDIR=/tmp .venv/bin/python scripts/20_scale_ablation.py --config configs/scale.yaml --n-train 2000 --n-val 1000 --seeds 42 43 44
```

## 形態照合・64×64 CNN方位角試験・DESI最終テスト1回評価（2026-12-23 完了）

- **最終評価を実行したか**：**はい**（事前登録 FINAL_TEST_PROTOCOL.md（ローカル出力 `runs/scale-v1/FINAL_TEST_PROTOCOL.md`） に基づく1回限りの凍結評価を完了。再学習・調整なし）。
- **総合報告**：FINAL_RESULTS_SUMMARY.md（ローカル出力 `runs/scale-v1/FINAL_RESULTS_SUMMARY.md`）
- **形態照合（`21_morphology_crossmatch.py`）**：DESI検証3,000件のCAS/Gini/$M_{20}$ と MaNGA視覚形態148/149件一致（未照合率0.7%）。`img_private_4D` が非対称性 $A$（$R^2=0.532$）・Gini（0.352）・$S$（0.391）を、`common_4D` が速度分散（0.601）・静穏性（0.652）・T-Type（0.536）・Sérsic指数（0.615）を担うことを確認。
- **64×64 CNN方位角試験（`22_cnn64_ablation.py`）**：学習3,000・検証1,000・3初期値。固定感度・再学習とも `all` 環別スクランブルの悪化は95%区間がゼロを含み、DR9解像度では半径方向プロファイルが支配的であることを確認。
- **DESI最終テスト1回評価（`23_freeze_test_manifest.py` → `24_final_test_eval.py`）**：929/1,024件成功（597独立HEALPixブロック）。`group_logmstar`（172件）で `D_concat` 0.0997 dex、`V2_joint` 0.1149 dex（`B_image` 0.1207・`C_spectrum` 0.1294 を上回る）、双方向検索 Recall@10 は `V2` 3初期値平均 **47.2% / 47.0%**（CCA 26.6% / 26.7%, 偶然 9.0%）、画像のみ転用 $R^2(c_{\text{img}} \to c_{\text{spec}}) = \mathbf{0.933}$、10成分GMM一致率 **68.1%**（高信頼度帯 **93.4%**）を達成。

```sh
HOME=/tmp MPLCONFIGDIR=/tmp .venv/bin/python scripts/21_morphology_crossmatch.py --config configs/scale.yaml
HOME=/tmp MPLCONFIGDIR=/tmp .venv/bin/python scripts/22_cnn64_ablation.py --config configs/scale.yaml --n-train 3000 --n-val 1000 --epochs 22 --seeds 42 43 44
HOME=/tmp MPLCONFIGDIR=/tmp .venv/bin/python scripts/23_freeze_test_manifest.py --config configs/scale.yaml
HOME=/tmp MPLCONFIGDIR=/tmp .venv/bin/python scripts/24_final_test_eval.py --config configs/scale.yaml --fetch --workers 4
HOME=/tmp MPLCONFIGDIR=/tmp .venv/bin/python scripts/24_final_test_eval.py --config configs/scale.yaml --evaluate
```
