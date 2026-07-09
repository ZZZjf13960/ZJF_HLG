# EEG 社会反馈分析（ZJF_HLG）

MDD 与 HC 在社会评价**预期**与**真实反馈**阶段的 EEG 分析项目。数据已预处理并分段；本仓库存放代码、结果、图与日志。

## 环境

```bash
conda activate mne_env
```

主语言：Python（MNE）。路径与 marker 常量见 [`config/paths.py`](config/paths.py)。协作规范见 [`AGENTS.md`](AGENTS.md)。

## 数据位置（只读，不在本仓库内）

| Epoch | 说明 | MDD | HC |
|-------|------|-----|-----|
| expectation | 他人名字后的评价预期（18/19） | `F:\HLG\HLG_mdd\EEG_social\6ica_re` | `F:\HLG\HLG_hc\EEG_social\6ica_re` |
| feedback | 真实反馈 × 预期（188/189/198/199） | `F:\HLG\HLG_mdd\EEG_social\5fb_ica_re` | `F:\HLG\HLG_hc\EEG_social\5fb_ica_re` |

范式与 marker 说明：[`docs/paradigm.md`](docs/paradigm.md)。

## 目录结构

```text
config/          # 路径与 marker
src/             # 分析脚本（expectation/ | feedback/，其下按 stage）
utils/           # 可复用工具
tests/           # 测试（按 epoch）
results/         # 数值结果
figures/         # 图
logs/            # 日志
notebooks/       # 探索性 notebook
docs/            # 文档
```

新开分析阶段时，用 `ensure_stage_dirs(epoch, stage)` 同步创建 `src` / `results` / `figures` / `logs` 子目录（详见 AGENTS.md）。

## 快速检查路径

```python
from config.paths import data_dir, DATA_EXPECTATION, DATA_FEEDBACK

print(data_dir("expectation", "MDD"))
print(list(DATA_FEEDBACK["HC"].glob("*.set"))[:3])
```
