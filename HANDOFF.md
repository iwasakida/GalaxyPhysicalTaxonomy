# 実装と引き継ぎ

拡大実験の最新状況は [SCALE_HANDOFF.md](SCALE_HANDOFF.md) と scale-v1 の結果（ローカル出力 `runs/scale-v1/PROGRESS.md`） に記録した。

最終更新 2026-12-20 JST。実行ID `pilot-v1`。Mac arm64上のPython 3.12.16、Torch 2.16.0、scikit-learn 1.10.0。依存ライブラリは [requirements.txt](requirements.txt) に固定した。コードは新規ディレクトリに置き、実行開始時の版は audit.json（ローカル出力 `runs/pilot-v1/audit.json`） のファイル別SHA-256、最終版は `verification.json` のSHA-256で識別できる。

## 完了

- DESIと既存分光VAE・物理カタログをint64 TARGETIDで照合、既存HEALPix分割と重複を監査。xGASS・MaNGA候補を学習・検証から隔離し、学習256・検証64件を固定した。
- DR9 FITSを学習1件、32件、学習256・検証64件の順で確認。全320件取得。画像の測光特徴・縮小画素PCA、A〜E回帰、ペア交換対照、分光初期値の再試験を完了。
- CNN–MLPの12条件を学習し、別入力モードの質量予測と検索を比較。連続座標、初期値間分散、探索的GMM所属確率、実画像・対応分光の図を保存した。
- 同一銀河に方位角の対照摂動を適用し、固定回帰器と再学習の両条件を検証した。xGASS・MaNGAの外部照合と必要件数を記録した。DESI最終評価の成績は未算出。

[README.md](README.md) の順番で `01_manifest.py`、`08_evaluate.py`、`02_cutouts.py --preview 1`、`--preview 32`、全件の `02_cutouts.py`、`03_features.py`、`04_baselines.py`（2つの分光初期値）、`05_train.py --skip-existing`、`06_taxonomy.py`、`07_ablation.py` を実行し、同じIDで出力を作った。テストは `.venv/bin/python -m pytest -q` で8件通過。[結果](RESULTS.md) · 実行ログと出力（ローカル出力 `runs/pilot-v1`）

## 入力と変更点

- 既存の3 Parquetに加え、全307,276件のID・HEALPix・分割名の台帳を重複監査に使用した。最終評価用の潜在座標や物理推定量は読み込んでいない。
- 既存の物理Parquetに学習ラベルがなかったため、公式BGS Group v1.0を取得して学習ラベル51件を追加した。公式SHA-256に一致し、検証13件は既存Parquetの値と一致した。カタログの対数尺度をそのまま使った。SHA-256と入手先は監査表とREADMEに記録した。
- 当初仕様の画像、抽出数、シード、分光VAE主系統を維持した。層化はBGS区分×赤方偏移0.03幅。近接照合はDESI側1秒角、外部標本3秒角かつ赤方偏移差0.001。探索用のCNNには128画素のFITSを4×4平均して32画素相当で入力し、CPUで反復を回した。物理用途の腕・棒の解像度には追加評価が必要。
- 観測条件Aでは画像開口のr等級・正フラックス半光半径を代用。PSFとLegacy Surveys公式maskbitsは未照合。背景輪、固定円環、変換係数を `features_definition.json` に記録した。CNNが出力する共通・固有の分散と転用性能は保存済みで、測定誤差の伝播は未実施。
- xGASSの外部評価は、確定100件・各クラス25件・10空域または群ブロックを探索的な実行下限として設定した。検出力計算による必要数は未推定。保留条件は設定と外部監査に保存した。
- データキャッシュは約437 MiB（画像ディレクトリ約69 MiB）、本実行出力は約85 MiB。ローカル容量で足りたためGoogle Driveは使用していない。

## 失敗と修正

| 発生 | 回避と確認 |
| --- | --- |
| 3軸FITSヘッダーのWCS補完警告で初回1枚が失敗 | 天球WCSを2軸で明示して再実行。最終320件のWCSとFITS取得検査を通過。 |
| MaNGA隔離前のプレビューでHTTP 429が1件残留 | 試行を `runs/preview-before-manga/` に保管。配信リクエスト間隔と再試行待ちを追加。MaNGA隔離後の32件と全320件は成功。 |
| MaNGAのSDSS配信元がタイムアウト | MAST公式ミラーで取得。xGASSの整数IDとMaNGAの文字IDは外部監査表の文字列に統一し、DESI TARGETIDはint64で保持。 |
| DESI BGS Groupの最初の全体取得が時間切れ | HTTP Rangeで再開し、ファイルのSHA-256を公式値と照合。 |
| A〜Eの初回コマンドで変数名がCLIの関数名と衝突 | 変数名を変更して2分光初期値で再実行。初回エラーは `04-baseline-first-error.log`。 |
| 方位角の同一角度0の対照に丸めによる差 | 静止画素の座標と浮動小数点精度を元の特徴計算にそろえた。元画像と固定回帰器の同一角度0のMAEは両方0.152760 dex。 |

## 次の実行

```sh
.venv/bin/python scripts/08_evaluate.py
```

現在の入力では `external_evaluation.json` にxGASSの不足数とMaNGAの照合件数を再生成する。MaNGAの293件についてDAP品質・角分解能・観測開口を監査し、0.3–0.6 / 1.2–1.5 Rₑ のDₙ4000を得ることが、外部評価に向けた次の作業になる。xGASSで実行下限を満たす新標本を確保した場合は、外部対象から独立に固定した2表現を `--frozen-representations` で渡す。入力Parquetは `targetid` と `D__*`、`proposed__*` を含む。主比較の対応ありブロック再標本化は2,000回。

開発標本を数千件へ拡大する実行は、新しい設定・実行IDで画像のPSF・マスク・近接天体を監査してから進める。Galaxy Zoo形態指標と分類の照合、画像だけの座標の校正、観測誤差による不確かさ、独立物理検証、固定したDESI最終評価はこのパイロット以降の工程。
