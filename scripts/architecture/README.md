# Architecture Guard

Crate 分层 / 依赖方向 / 循环依赖 / 复杂度 Ratchet 的静态检查工具。
零第三方依赖（Python 3.9+），规则思路参考 [anomalyco/opencode-rune](https://github.com/anomalyco/opencode-rune) 的 arch-check。

## 检查什么

| 检查项 | 机制 | 说明 |
|---|---|---|
| 分层声明覆盖 | `[layers]` | 每个 workspace 成员必须在 rules.toml 声明分层，**新 crate 不声明即失败** |
| 依赖方向 | cargo metadata 实时依赖图 | 只能依赖更低层；同层依赖由 `allow_same_layer` 控制 |
| 循环依赖 | 迭代三色 DFS | 报告完整环路径 |
| 文件行数 | Ratchet | 存量文件「只降不升」；新文件受 `max_file_lines` 硬上限 |
| struct 字段数 | Ratchet | 同上，按 `path::StructName` 键控 |

处理 rename 依赖（如 `astra-core = { package = "astra-runtime" }`），一律按真实 package 名归一。

## 当前分层（8 层）

foundation（error/events/local/memory/process）→ domain（model/skill/permission）→
logic（generation/task）→ capability（tools/mcp）→ runtime →
adapters（memory-provider/relay/store-sqlite）→ app（config/workspace）→ bins（agent/cli/daemon）

## 用法

```sh
# 从仓库根执行（workspace/rules/baseline 均有默认值）
python3 scripts/architecture/check.py

# 用当前现状重写基线（人工显式操作；基线只应下降，增长会打警告）
python3 scripts/architecture/check.py --update-baseline
```

CI 在 push(main) / PR 时自动执行（见 `.github/workflows/architecture-check.yml`）。

## 原则

1. 不修改现有业务代码来迎合检查——存量问题进 baseline，新增违规才拦截。
2. 基线只降不升：`--update-baseline` 时如有条目增长会明确警告。
3. 新 crate / 新文件从第一天就受硬约束，不存在缓冲期。
