# AGENTS.md — EEG 社会反馈分析项目规范

面向在本仓库工作的人类与 AI Agent。开始任何分析前先读本文件与 [`docs/paradigm.md`](docs/paradigm.md)。

## 项目概要

- **目标**：比较抑郁组（MDD）与健康对照（HC）在社会评价预期与真实反馈上的 EEG 差异。
- **数据已预处理并分段**；原始 `.set` 只读，不修改源目录。
- **两套 epoch**（按事件分轨，目录与脚本均按此组织）：
  - `expectation`：看到他人名字后，对他人评价的预期（marker `18` 积极 / `19` 消极）
  - `feedback`：看到真实反馈，与预期组合（`188`/`189`/`198`/`199`）
- 试次流程与 marker 语义见 [`docs/paradigm.md`](docs/paradigm.md)。

## 环境

- 计算：优先 `mne_env`（`conda activate mne_env`）
- 作图：本机用 **conda `base`**（`matplotlib.savefig` / MNE topomap 在 base 正常；`mne_env` 可能崩溃）
- 主语言：**Python**；EEG 分析以 **MNE** 为主
- 从项目根目录运行脚本，或保证 `ROOT`（`config.paths`）可被导入

## 代码原则

- **简洁**：单文件原则不超过 **250 行**；超出则拆到 `utils/` 或拆成同 stage 下多个小脚本
- **计算与绘图分离**：跑结果（读数据、算指标、写 `results/`）与绘图（读已有结果、写 `figures/`）必须分成不同脚本，不要写在同一个文件里。命名建议：`run_*.py` / `compute_*.py` 负责计算；`plot_*.py` 负责作图
- 路径一律从 [`config/paths.py`](config/paths.py) 读取，**禁止**在分析脚本里硬编码 `F:\HLG\...`
- 原始数据只读；输出只写入本仓库的 `results/`、`figures/`、`logs/`
- 不做无关重构；不擅自 `git commit` / `push`（除非用户明确要求）
- 优先复用 `utils/`；新工具保持薄封装、可测

## 目录纪律（强制）

每开启一个**新分析阶段**（如 `erp`、`tf`、`stats`），必须同步创建对应子目录：

| 用途 | 路径 |
|------|------|
| 脚本 | `src/{expectation\|feedback}/{stage}/` |
| 结果 | `results/{expectation\|feedback}/{stage}/` |
| 图 | `figures/{expectation\|feedback}/{stage}/` |
| 日志 | `logs/{expectation\|feedback}/{stage}/` |
| 测试 | `tests/{expectation\|feedback}/test_{stage}_*.py` |

- Stage 名用**小写英文**（`erp`、`tf`、`stats`），勿用中文或空格
- 可用 `config.paths.ensure_stage_dirs(epoch, stage)` 一键创建 `src` / `results` / `figures` / `logs`（及 `tests/{epoch}`）
- **不要**提前批量预建未开始的阶段；等用户说开始某分析再建

当前总框架已有 `expectation` / `feedback` 顶层分轨；具体 stage 子目录按需添加。

## 数据路径（只读）

| Epoch | MDD | HC |
|-------|-----|-----|
| expectation | `F:\HLG\HLG_mdd\EEG_social\6ica_re` | `F:\HLG\HLG_hc\EEG_social\6ica_re` |
| feedback | `F:\HLG\HLG_mdd\EEG_social\5fb_ica_re` | `F:\HLG\HLG_hc\EEG_social\5fb_ica_re` |

常量：`DATA_EXPECTATION`、`DATA_FEEDBACK`；或 `data_dir(epoch, group)`。

## Marker 速查

- Expectation：`18` 积极预期，`19` 消极预期
- Feedback：`188` 一致-积极，`189` 冲突-被否定，`198` 冲突-被肯定，`199` 一致-消极

完整表与别名见 `config.paths` 与 `docs/paradigm.md`。

## 工作流建议

1. 确认 epoch（`expectation` 或 `feedback`）与 stage 名称
2. 调用 `ensure_stage_dirs`（或手动建齐五类目录）
3. 在 `src/{epoch}/{stage}/` 分别写计算脚本与绘图脚本（勿混在同一文件）；共用逻辑放 `utils/`
4. 先跑计算写入 `results/`，再跑绘图写入 `figures/`；日志写入对应 `logs/`
5. 关键测试放在 `tests/{epoch}/`

## 探索性工作

- 临时探索可用 `notebooks/`，正式可复现流程以 `src/` 脚本为准
- 主 agent 需要摸底仓库信息时，可委托只读 subagent：`.cursor/agents/project-explorer.md`（探究后把结论回传主 agent，不写代码）
