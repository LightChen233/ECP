# fit_out — ECP 拟合与作图输出（当前版，2026-03）

这里是 ECP 预测曲线的拟合/汇总与图，不是 API。API 与校准模型在 `../../product/`，早期全局参数版在 `../fit_out_global/`。

## 内容

- 分箱曲线数据：`binned_curve_*.csv`（各模型、`ecp_overall`、`bert_mlp`、`length_mlp`、`random`）
- 图：`all_curve.{png,svg}`、`ecp_curve.{png,svg}`、`overall_curve.{png,svg}`、`ecp_scatter.png`
- 汇总数据：`plot_data_combined.{csv,json}`、`U_model_by_model.csv`、`fit_params_by_model.csv`、`ood_summary.json`
- 脚本：`aggregate_ecp.py`（聚合）、`export_plot_data.py`（导出作图数据）、`gen_baseline_curves.py`（基线曲线）、`plot_all_curve.py`、`plot_ecp_curve.py`、`plot_ecp_scatter.py`、`plot_overall_curve.py`、`api.py`

重新出图：先跑 `aggregate_ecp.py` / `gen_baseline_curves.py` 生成 csv，再跑 `plot_*.py`。
