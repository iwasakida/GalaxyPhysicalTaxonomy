# GalaxyPhysicalTaxonomy — ハッブル系列を超えて

[English](README.md) | **日本語 (Japanese)**

> **DESIの画像・分光表現** · [論文PDF](paper/manuscript.pdf) · [LaTeX](paper/manuscript.tex) · [図表](paper/README.md) · [再現手順](REPRODUCING.md)
>
> **MaNGAの半径別星形成履歴** · [英語草稿PDF](paper/radial-histories/manuscript.pdf) · [LaTeX](paper/radial-histories/manuscript.tex) · [日本語の結果](runs/scale-v1/sfh_controls/REPORT.md) · [再現手順](paper/radial-histories/README.ja.md)

![DESIの検証用銀河で画像からスペクトル、スペクトルから画像を検索した例](paper/figures/fig3_bidirectional_atlas.png)

銀河の画像からスペクトルをどこまで推測できるか。中間年齢の星が銀河の内側と外側のどちらに多いかを、どの程度確かに判定できるか。DESI DR1とLegacy Surveys DR9を組み合わせ、MaNGAの空間分解分光を使って検証した研究です。

## 主な成果

### DESIの画像とスペクトルの対応

- **273,200銀河**を空域で分け、学習243,195件、検証29,076件、凍結テスト929件を使用しました。共有・画像固有・分光固有の各4座標を学習し、座標群間の相関も測定しました。各群が表す物理量には重なりがあります。
- **双方向検索**では、凍結テストの検索対象921件で正解が上位10件に入る割合は47.2%と47.0%でした。線形CCAは26.6%と26.7%、同じ候補集合の偶然水準は9.0%です。
- **恒星質量の予測**では、群カタログに測定値があるテスト172件で単純連結の平均絶対誤差が12次元モデルより小さくなりました（0.0997対0.1148 dex）。単純連結に対するCCA＋残差の検証時の改善は、学習1,024件で0.0076 dex、243,195件ではほぼゼロでした。[学習曲線](paper/tables/cca_paired_gains.csv) · [テスト成績](paper/tables/final_test_metrics.csv)
- **方位角方向の構造**を崩すと、線形画像モデルでは質量予測の誤差が増えました。再学習した畳み込みネットワークでは変化の区間にゼロを含みました。[比較図](paper/figures/fig4_azimuthal_ablation.pdf)

### MaNGAの標本全体の傾向と個別判定

![二つの恒星集団モデルで測った内外差と、3種類の重みで外側優位となった割合](paper/radial-histories/figures/catalogue.png)

当初の149銀河は画像・マルチモーダル学習から除外しましたが、131銀河が分光VAEの事前学習に含まれました。拡張検証では表現学習と重ならない**2,126銀河・118ブロック**を使用しました。Dₙ4000の外−内の差の平均絶対誤差は単純連結0.075553、CCA＋残差0.076071、改善幅は−0.000518（95%区間−0.000862〜−0.000225）でした。[外部検証](runs/scale-v1/manga_expanded/metrics.csv) · [潜在軸の条件付き検証](runs/scale-v1/axis_rotation/conditional.csv)

| 問い | 対象と結果 |
| --- | --- |
| 1億年超〜10億年の星の質量寄与は外側で大きいか | 実銀河1,930件中1,066件で、FIREFLYの2モデルと3重みの全6条件が外側優位でした（55.2%、95%区間52.9〜57.4%）。 |
| 2モデルが一致すれば方向は正しいか | 真の差がある模擬3,090組のうち縮小版の2設定が一致したのは1,789組。そのうち正答は1,079組でした（60.3%、57.7〜62.9%）。 |
| 真の差がゼロのときも方向を判定してしまうか | 模擬770組中426組で同じ非ゼロ方向を選びました（55.3%、50.7〜59.8%）。採用の3条件を同時に満たす閾値は5分割のどの訓練部分でも見つかりませんでした。 |
| 別の観測指標から何が分かるか | 判定が逆転した356銀河のうち、内外の測定が揃った28件中23件でHα/HβとW3/近紫外線がともに外側で低く、減光が弱いという解釈と整合しました。 |

模擬実験の成績は入力履歴・分解能・雑音に依存するため、個々の実銀河の判定が正しい確率には換算できません。輝線と測光が反映する時間尺度も異なります。

[観測集計](runs/scale-v1/sfh_controls/observed.csv) · [回収成績](runs/scale-v1/sfh_controls/scores.csv) · [判定保留](runs/scale-v1/sfh_controls/policy.csv) · [内外環の検証](runs/scale-v1/ff_uv_ir/ring_checks.csv) · [研究サイト](https://iwasakida.github.io/research/?lang=ja#radial-histories-ja)

## 構成と再現手順

| パス | 内容 |
| --- | --- |
| [paper/](paper/) | DESI論文・図・集計表 |
| [paper/radial-histories/](paper/radial-histories/) | MaNGA英語草稿・図・再現手順 |
| [runs/scale-v1/](runs/scale-v1/) | 公開用の測定値・模擬実験の結果・検証表 |
| [scripts/](scripts/) | DESI解析01〜25、MaNGA追加検証26〜66、対照実験と公開用ツール67〜73 |
| [tests/](tests/) | 数値計算と標本分割のテスト |

[再現ガイド](REPRODUCING.md)から始めてください。MaNGA草稿の図の再生成と比較表の照合は同梱データで実行できます。観測画像・学習済みモデル・第三者の恒星テンプレートは同梱していません。
