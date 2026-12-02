# MS_gate_Hirai

MSゲートの解析・シミュレーション用リポジトリです。結果を見るときは、直下の **[Results.ipynb](Results.ipynb)** を開いてください。

## フォルダ構成

| 場所 | 内容 |
| --- | --- |
| `Results.ipynb` | 主要な結果をまとめた入口 |
| [notebooks/](notebooks/) | テーマ別の解析ノートブック |
| [src/](src/) | シミュレーション・解析の共通コード、図の生成スクリプト |
| [tests/](tests/) | Pythonコードの既存テスト |
| [docs/](docs/) | 論文原稿、研究メモ、先行研究比較 |
| [docs/presentations/](docs/presentations/) | 発表スライドと台本 |
| [results/](results/) | 計算結果、キャッシュ、集計データ |
| [figures/](figures/) | 結果の図と図に付随するCSV・TeX |

既存の `output/`、`outputs/`、`out/`、`chi_heatmaps/`、`chi_scalar_summary/`、`depolarizing_comparison/`、`laser_pulse_optimization_outputs/`、`presentation_chi_offdiag_trace_normalized/` は、過去の出力・レポートです。保存済みデータ内のパスや解析の再利用を保つため、今回の整理では場所を維持しています。

## ノートブックの実行

既存の `.venv` のPython環境を選択し、先頭の準備セルから実行してください。準備セルがプロジェクト直下を作業ディレクトリにし、`src/` をモジュール検索パスに追加します。`notebooks/` 内から開いても、データは従来どおり直下の `results/` などから読み込みます。

保存済みのセル出力は残しています。再計算の設定や計算負荷は各ノートブックで確認してください。

## Pythonスクリプト・テスト

プロジェクト直下で実行します。

```sh
.venv/bin/python src/plot_nominal_generator_figure.py
.venv/bin/python -m pytest
```

pytestは別途インストールが必要です。対話的に共通モジュールを利用する場合や過去の出力フォルダ内のスクリプトを実行する場合は、`PYTHONPATH=src` を指定してください。

論文TeXは従来の図パスを維持しています。プロジェクト直下を作業ディレクトリとして、例えば `latexmk -pdf docs/manuscript.tex` のように実行してください。
