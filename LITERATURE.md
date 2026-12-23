# 先行研究と比較

| 研究 | 対象と入力 | 表現・比較 | 本計画で加える検証 |
| --- | --- | --- | --- |
| AstroCLIP | DESI銀河の多バンド画像と光学分光 | モダリティ別の事前学習と対照学習。画像・分光検索、赤方偏移、物理量、Galaxy Zoo形態を評価 | 共通・画像固有・分光固有座標の寄与を比較。事前に隔離したH Iまたは空間分解分光で検証。[論文](https://academic.oup.com/mnras/article/531/4/4990/7697182) |
| Self-Supervised Representation Learning for Astronomical Images | SDSS多バンド銀河画像 | 画像対照学習、Galaxy Zoo 2、測光赤方偏移 | 分光なしで使える座標の精度と、画像入力だけの教師なし表現を比較。[論文](https://arxiv.org/abs/2012.13083) |
| Domain Separation Networks | ドメイン適応の画像分類 | 共通・固有を分け、復元と直交性の正則化を併用 | 同じ銀河の異種観測に適用し、分光・画像をそれぞれ落とした場合を測る。[論文](https://proceedings.neurips.cc/paper_files/paper/2016/hash/45fbc6d3e05ebd93369ce542e8f2322d-Abstract.html) |
| Disentangled Cross-Modal Representation Learning with Enhanced Mutual Supervision | 汎用のマルチモーダルデータ | モダリティ共通因子と固有因子を分けるための相互監督を導入 | 小型の復元・対照学習を初期対照に使い、共分散項の有無を比較。[論文](https://papers.neurips.cc/paper_files/paper/2025/file/543fd5a4158ff14c2c7efdcdd64d9b82-Paper-Conference.pdf) |
| A multiwavelength study of spiral structure in galaxies | 近傍渦巻銀河の多波長画像 | 腕のピッチ角、幅、腕に属する光の割合と色を測る | 楕円環内の配置を変える摂動と全体回転を比較し、検証標本の予測誤差を測る。[論文](https://academic.oup.com/mnras/article/493/1/390/5716684) |

AstroCLIPは画像と分光の共通表現および銀河物理量の予測をすでに報告している。本計画の主比較は同一対象・同一次元の比較を含む単純連結対共通・固有表現で、評価対象はH I質量比またはMaNGAの半径方向の分光指標とする。画像アブレーションは既存の渦巻腕測定とは異なる問いを扱う。補間がPSF・接続境界・雑音に与える変化も同時に測る。
