# ECP (paper)

`ECP` 仓库（远程 `LightChen233/ECP`）的工作区。2026-12-23 已把 2026 年的 ECP 产出做 snapshot 提交（工作区 clean）；大数据仍由 `.gitignore` 排除（见 `../docs/DATA_MANIFEST.tsv`）。

## 入口

- `product/` — ECP 预测 API、校准模型与 `TECHNICAL_REPORT.md`（2026-04）
- `fit_out/` — 当前版拟合结果、分箱曲线与图（2026-03）；`fit_out_global/` 是早期全局参数版
- `train_fit_out/`、`baseline_out/` — 调参与随机基线（2026-01）
- `experiments/diff-pred/`、`experiments/theory_verification/` — 2026 年新实验（下划线版）
- `experiments/{best_practice,internal-explanation,itl-*,itr-*}/` — 2025 ECM 旧实验（tracked；`code/experiments/` 有超集副本）
- `utils/`、`config/`、`request*.py`、`run.py` — 2025 的请求/计算框架

完整盘点、重复项与风险见上级目录 `docs/INVENTORY.md`。
