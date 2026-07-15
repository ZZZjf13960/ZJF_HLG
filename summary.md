# 项目摘要

比较抑郁组（MDD）与健康对照（HC）在社会评价**预期**与**真实反馈**两阶段的 EEG（及行为）差异。数据已 ICA 预处理并分段；本仓库存代码、结果、图与日志，原始 `.set` 只读。

## 范式

试次：注视点 → 自己作品 → 他人名字（做预期）→ 等待 → 真实反馈。

| Epoch | Marker | 含义 |
|-------|--------|------|
| expectation | 18 / 19 | 积极 / 消极预期 |
| feedback | 188 / 189 / 198 / 199 | 一致-积极 / 冲突-被否定 / 冲突-被肯定 / 一致-消极 |

详见 [`docs/paradigm.md`](docs/paradigm.md)。

## 已完成分析

| 模块 | Stage | 内容 |
|------|-------|------|
| expectation | erp | 时空 cluster（含单尾） |
| | tf | 时频功率 + cluster |
| | mvpa | 积极 vs 消极滑动窗解码 |
| | evidence | 分类器证据值（ev / sep） |
| | traj | 状态空间轨迹（距离 / 速度 / PCA） |
| feedback | erp / tf / mvpa / traj | 四条件或一致 vs 冲突对照，结构同上（无 evidence） |
| behavior | — | RT、不愉快度 ANOVA；积极选择比例 |

计算与绘图分离（`compute_*` / `plot_*`）；共用逻辑在 `utils/`（io、erp、tf、mvpa、traj）。路径与 marker 常量见 [`config/paths.py`](config/paths.py)。

## 工程约定

- 环境：计算用 `mne_env`；作图建议 conda `base`
- 输出只写 `results/`、`figures/`、`logs/`；按 `src/{epoch}/{stage}/` 分轨
- 协作规范：[`AGENTS.md`](AGENTS.md)

## 状态

上述 EEG 与行为分析均已有计算结果与图；各 EEG stage 有 smoke 测试（behavior 暂无）。无独立 `stats` stage——组间统计嵌在各 stage 的 cluster 检验中。
