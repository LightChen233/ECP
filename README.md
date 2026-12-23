# ECP (paper)

`ECP` 仓库（远程 `LightChen233/ECP`）的当前 ECP 工作区。最近一次 snapshot 提交与推送记录见上级 `../docs/INVENTORY.md`。

## 当前 ECP

- `product/` — 预测 API、校准模型与 `TECHNICAL_REPORT.md`（2026-04）。
- `experiments/diff-pred/`、`experiments/theory_verification/` — 2026 年新实验；`theory_verification` 使用下划线，和 2025 旧版的 `theory-verification` 不是一套。
- `results/fit_out/` — 当前拟合参数、分箱曲线、图和导出脚本（2026-03）。
- `results/fit_out_global/`、`results/train_fit_out/`、`results/baseline_out/` — 早期全局拟合、调参和随机基线（2026-01）。

从 `paper/` 根目录运行实验脚本；输出路径默认指向 `results/...`。`results/fit_out/` 里的脚本以自身目录作为输出目录。

## 共享依赖

- `config/`、`utils/`、`data/` — 2026 新版实验仍在使用的配置、工具与数据。

## 归档

- `archive/legacy-ecm-2025/` — 2025 ECM 旧实验和旧顶层脚本的 paper 侧归档副本。canonical、可运行副本在 `../code/ecm_2025/`；这里保留原始 tracked 文件和 `best_practice/` 的额外诊断文件，不再作为当前入口。

大数据由 `.gitignore` 排除，清单见 `../docs/DATA_MANIFEST.tsv`。完整盘点与风险见上级 `docs/INVENTORY.md`。
