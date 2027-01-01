# MaNGA銀河の半径別星形成履歴

[English](README.md) · 日本語 · [結果と限界](../../runs/scale-v1/sfh_controls/REPORT.md) · [PDF](manuscript.pdf) · [LaTeX](manuscript.tex) · [Environment](../../REPRODUCING.md)

![Recovery of simulated radial contrasts](figures/controls.png)

## 主な成果

全6条件で外側の中間年齢星の質量割合が高い銀河は1,066/1,930件（55.2%、95%区間52.9〜57.4%）。模擬実験で真の差があり両モデルが一致した場合も正答は1,079/1,789組（60.3%、57.7〜62.9%）でした。個々の形成方向の確定は保留しました。

## 再現手順

環境構築後、リポジトリ直下で実行します。公開した回収結果から集計、作図、表の照合、PDF生成を行います。

```sh
.venv/bin/python scripts/68_sfh_scores.py
.venv/bin/python scripts/69_sfh_figures.py
.venv/bin/python scripts/70_sfh_audit.py
.venv/bin/python scripts/71_check_radial_paper.py
(cd paper/radial-histories && tectonic manuscript.tex)
```

模擬分光を再フィットする場合は、別の作業コピーで先に以下を実行します。外部テンプレートをダウンロードし、回収結果を上書きします。

```sh
.venv/bin/python scripts/53_fetch_firefly.py
.venv/bin/python scripts/73_fetch_synthesis.py
.venv/bin/python scripts/67_sfh_controls.py > runs/scale-v1/sfh_controls/run.log
.venv/bin/python scripts/67_sfh_controls.py --verify
```

72は公開用sample.csvの抽出に使用済みです。26〜66の全工程には別途、観測データと関連研究のコードが必要です。
