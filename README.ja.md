# GalaxyPhysicalTaxonomy — ハッブル系列を超えて

**273,000 天体の DESI DR1 BGS 分光と Legacy Surveys DR9 画像による共有・固有マルチモーダル表現**

[English](README.md) | **日本語 (Japanese)**

> **論文へのクイックアクセス:** [**論文 PDF を開く (`paper/manuscript.pdf`)**](paper/manuscript.pdf) · [LaTeX 原稿 (`paper/manuscript.tex`)](paper/manuscript.tex) · [図表一覧 (`paper/README.md`)](paper/README.md) · [再現手順 (`REPRODUCING.md`)](REPRODUCING.md)

![Legacy Surveys DR9 grz 画像と DESI DR1 可視光スペクトルの双方向実銀河アトラス](paper/figures/fig3_bidirectional_atlas.png)

---

## 使用データ

- **DESI DR1 BGS 分光 × Legacy Surveys DR9 線形画像ペア**：近傍銀河 **273,200 天体**（$0.03 \le z < 0.15$）について、DESI 分光 VAE の 6 次元潜在座標と DR9 $grz$ 線形フラックス FITS 画像（$128\times 128$, $0.262''/\mathrm{px}$）を統合。絶対光度・色を保つグローバル $\operatorname{arcsinh}$ 変換と厳格な品質ゲート（WCS ずれ $\le 0.25\,\mathrm{px}$、欠損 $\le 3\%$）を適用。
- **空域非重複 HEALPix 分割**：学習 **243,195**・検証 **29,076**（1,305 空域ブロック）・事前登録済み一回限り凍結テスト **929** 銀河（597 未知空域ブロック、ID・空域重複ゼロ）。
- **物理量・形態・外部ベンチマーク**：DESI DR1 BGS 群カタログ恒星質量（`group_logmstar`：学習 48,282 / 検証 5,716 / テスト 172）、FastSpecFit v4.0 物理量（$N=29,076$）、DR9 $r$-band FITS からの CAS / Gini / $M_{20}$ 非パラメトリック形態（$N=3,000$）、および完全分離した外部 **MaNGA DR17 IFU** 標本（**149** 銀河・57 空域/群ブロック、MaNGA Visual Morphology 照合）。

## 手法

- **物理情報付き共有–固有分解モデル（`SharedPrivateNetV2`）**：4 段残差 CNN（$6\times 32\times 32$ マスク付き画像）＋測光 MLP と 3 層分光 MLP の 2 分岐エンコーダにより、各銀河を無制約の連続座標へ分解：
  - **共有座標（`c`, 4 次元）**：画像と分光に共通して現れる物理状態。
  - **画像固有座標（`u_img`, 4 次元）**：分光と直交する純粋な 2 次元形態構造。
  - **分光固有座標（`u_spec`, 4 次元）**：見た目と直交する分光固有の変動。
- **スケール保存型アライメント**：対照学習（InfoNCE）を独立射影ヘッド後にのみ適用し、共有座標自体は直接 MSE 整列 $\|c_{\mathrm{img}}-c_{\mathrm{spec}}\|_2^2$・自己/クロスモーダル再構成・スケール不変直交ペナルティ・VICReg 分散下限で学習（超球面正規化による光度スケール消失を回避）。
- **公平評価と方位角アブレーション**：全手法を同一の学習済み Ridge 回帰（$\alpha=10$）と 2,000 回 HEALPix ブロックブートストラップで評価。さらに $64\times 64$ 残差 CNN 上で楕円リング位相スクランブリング試験を実施。

## 主な成果

![SharedPrivateNetV2 の多様体構造・物理と形態の分離・画像単独転移の検証](paper/figures/fig2_disentanglement_morphology.png)

- **マルチモーダル統合の優位と大規模データでの線形 CCA 利得の消失**：`group_logmstar` では画像＋分光統合（`D_concat`: 検証 0.1049 / テスト 0.0997 dex）が画像単独（0.1256 / 0.1207）および分光単独（0.1268 / 0.1294）を一貫して上回る一方、線形 CCA＋残差の優位は $N=1,024$ の `+0.0076` dex から $N=243,195$ では `+0.00000` dex へ完全消失。
- **12 次元非線形分解が 44 次元単純連結を 4 物理量で有意に上回る**：検証 29,076 銀河において、12 次元 `V2_joint` が恒星年齢（**+0.058 Gyr**）・sSFR（**+0.017 dex**）・ダスト減光（**+0.003**）・$D_{\mathrm{n}}4000$（**+0.0037**）を有意に改善。凍結テスト（$N=921$ クエリ、偶然率 9.0%）の双方向 Recall@10 は **47.2% / 47.0%**（CCA の 26.6% / 26.7% の約 1.8 倍）。
- **高精度な画像単独転移**：推論時に分光なしで `c_img` から分光共有座標 `c_spec` を **$R^2 = 0.933$**（統合 `c` に対し **$R^2 = 0.983$**）で予測し、10 成分 GMM 一致率は **68.1%**（信頼度 $\ge 0.85$ で **93.4%**）に到達。
- **連続多様体と物理・形態の明瞭な分離**：2NN 固有次元は **8.22**（ペア）/ **3.98**（共有）で離散クラスタ最適数（$k=1\text{--}10$）は存在せず、連続多様体であることを確認。`u_img` は CAS 非対称度（$R^2=0.532$）・塊状度（$0.391$）・Gini（$0.352$）を分離し、`c` は速度分散（$0.601$）・静穏度（$0.652$）・MaNGA T-Type（$0.536$）・Sérsic $n$（$0.615$）を捉える。
- **DR9 地上シーイング下では動径プロファイルが支配的**：$64\times 64$ 残差 CNN で渦状腕・棒構造の方位角位相を破壊しても $M_\star$・sSFR・$D_{\mathrm{n}}4000$ の有意な劣化は見られず、動径方向の色・表面輝度プロファイルが主因であることを実証。

## リポジトリ構成と再現手順

| パス | 内容 |
| --- | --- |
| [`paper/`](paper/) | 論文 PDF（`manuscript.pdf`）、LaTeX 原稿（`manuscript.tex`）、図表・集計表 |
| [`scripts/`](scripts/) | 再現パイプライン一式（`01_manifest.py`〜`25_plot_paper_figures.py`） |
| [`configs/`](configs/)・[`tests/`](tests/) | YAML 設定（`pilot.yaml`, `scale.yaml`）および単体テスト（`pytest` 14 件通過） |

詳細な再現手順は [`REPRODUCING.md`](REPRODUCING.md)、図表一覧は [`paper/README.md`](paper/README.md) を参照してください。
