# 銀河データベース

本研究のDESI DR1 BGS母集団から、重複・外部検証対象を隔離した**学習246,483銀河・検証29,790銀河**の全候補を登録した。SQLite本体（ローカル出力 `runs/scale-v1/galaxy_database.sqlite3`） · 最新の収録件数（ローカル出力 `runs/scale-v1/database_coverage.json`） · 学習曲線と外部評価（ローカル出力 `runs/scale-v1/PROGRESS.md`）

候補台帳、取得済み画像、分光、物理量をTARGETIDで結び付けた。整数IDはSQLiteの64ビットINTEGERで保持する。最終評価分割の画像や分光特徴は開発用データベースに収録していない。外部カタログとの照合監査は対象がどの分割と対応したかを記録する。既定の画像検証509銀河は固定し、残りの検証候補を取得しても評価対象は変更しない。

## 主な表

| 表またはビュー | 内容 |
| --- | --- |
| `galaxies` | 全開発候補、座標、HEALPix、分割、取得順、分光シャードと行、2モデルの分光PCA座標、BGS Groupの恒星質量 |
| `development_images` | 画像取得状況、FITSの保存先・URL・SHA-256、WCS中心・無効画素率、開口測光、32×32の学習用データとマスク |
| `ready_development` | 品質確認済み画像と台帳の結合。固定検証対象には `fixed_validation=1` |
| `spectral_diagnostics` | 既存の分光VAE座標・不確かさと連続光・輝線指標 |
| `fastspecfit` | 既存FastSpecFitの恒星質量・SFR・年齢・減光推定。TARGETID、HEALPix、赤方偏移差0.0001以内を再確認 |
| `physical_catalog` | 既存の検証対象に照合済みのカタログ物理量・輝線強度・品質指標 |
| `external_catalog` / `external_matches` | MaNGA・xGASSの候補と座標照合記録 |
| `manga_labels` / `manga_images` / `manga_map_audit` | 外部149銀河の半径方向の分光指標・対応画像と観測ごとの判定 |
| `development_coverage` | 候補数、利用可能FITS、再試行候補、未着手件数、質量ラベルの件数 |
| `sources` / `image_shards` | 保存元Parquetとハッシュ、索引済みバッチ |

```sh
sqlite3 -readonly runs/scale-v1/galaxy_database.sqlite3
```

```sql
SELECT * FROM development_coverage;
SELECT targetid, z, group_logmstar, fits_path
FROM ready_development
WHERE split = 'train' AND group_logmstar IS NOT NULL
ORDER BY sample_order LIMIT 10;
```

線形フラックスのFITSはローカルに1組だけ保管し、SQLiteからパスで参照する。別環境に移す場合は、画像と分光シャードもコピーし、保存先のパスを対応づける。書き込み中のSQLiteを複製する際は、ファイル単体のコピーに代えてSQLiteの `.backup` を使う。

```python
import numpy as np
# row は ready_development または development_images の1行
pixels = np.frombuffer(row["cnn32"], dtype="<f2").reshape(3, 32, 32)
valid = np.unpackbits(np.frombuffer(row["cnn32_mask"], dtype=np.uint8), count=3072)
valid = valid.reshape(3, 32, 32).astype(bool)
```

## 取得の継続と容量

学習246,483件の既存ジョブはそのまま稼働。終了後、追跡ジョブが失敗分を再試行し、固定検証セット以外の検証候補29,278件も順に取得する。ローカルの追跡ジョブは取得中およそ5分間隔で新規Parquetバッチを索引に反映する。初回の集計では追加のFITS・データベース領域が約40 GiB、空きが約64 GiBだった。Google Driveは使用していない。

手動で索引を最新にする場合は次を実行する。PCの再起動などで取得と追跡の両プロセスが停止した場合は、取得済みのFITS・Parquetを再利用して追跡ジョブを再開できる。

```sh
.venv/bin/python scripts/16_database.py --config configs/scale.yaml
caffeinate -i sh scripts/run_database.sh
```

取得記録は `09-acquire-full.log`（学習候補）と `09-acquire-all-development.log`（残る開発候補）、データベースの更新記録は `16-database.log`。対象を拡大して学習曲線のサイズごとに手法が異なる場合も、未評価欄をダッシュとして進捗表を更新する。

## 元のFITSを別媒体に保管するとき

SQLiteの `fits_path` は取得時の相対パスを保持する。128×128画像の再解析には対象のTARGETIDのFITSをそのパスに復元する。SQLite内の32×32画像は直接利用できる。取得手順は[再現ガイド](REPRODUCING.md)を参照。
