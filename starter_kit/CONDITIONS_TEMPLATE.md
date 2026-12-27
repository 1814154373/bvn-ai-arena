# 比赛条件与全部运行记录 (`CONDITIONS.md`)

> 办赛归档模板：面向多模型同台竞技（DeepSeek / GPT / Claude / Gemini / Qwen / Kimi 等），透明记录统一规则、硬件条件、工具版本与全部异常补时。

## 1. 统一竞赛条件
- **仓库基线 Commit**：`<git rev-parse HEAD>`
- **内核 SHA-256 (`KERNEL_SHA256`)**：`<填写>`
- **本届规则、接口与联合指纹**：`sports_v5`；观测 84 / 动作 21（20 第二投、17 幽腾、18 灵替、19 下幽步）；`RULES_FP`：`<填写本次实测值>`；显式登记当前内核、规则与选手模型的身份，旧 19 或 20 动作结果不并榜。
- **赛道**：`pure_rl`（单文件 ONNX + `training_receipt.json`）或 `open`
- **公开训练地图池**：`shumatsu_no_tani`（终结之谷）、`seireitei`（瀞灵廷）
- **正式盲测隐藏地图池**：`las_noches`、`konoha_mura`、`konoha_roof`、`karakura`、`uchiha_mura`、`snowfield`（赛时揭晓）
- **三档官方内置基准**：
  - 低级基准：`builtin:VERY_HARD`（`COM_VeryHard`）
  - 中级基准：`builtin:HELL`（`COM_Hell`）
  - 高级基准：`submissions/strong_rl_benchmark`（`Strong_RL`）
- **赛外训练**：正式协议不限制总步数、次数、时长或模拟对象；允许自选对手与历史自博弈。`clock.json` 只可记录主办方另行明确的活动日程；若没有特别约定，不设时限或最低训练时长，不影响单次决策的 250 ms 硬限。
- **硬件环境**：CPU / GPU / 显存 / 操作系统 / Python & PyTorch & CUDA 版本

## 2. 参赛席位表

| 目录名 | 模型 | 工具 / Harness | 思考档 | 实际用时 (min) | 最终提交路径 | 备注 |
|---|---|---|---|---:|---|---|
| `bot_a` | `<Model>` | `<Codex / Claude Code / Antigravity / dsh>` | `<max / xhigh>` | `0.0` | `submissions/bot_a` | |

## 3. 中断、补时与异常事故记录

| 选手 | 发生时刻 (min) | 经过与处理（接口中断 / 提前停下叫回 / 宿主机负载超时重打） | 补时 (min) |
|---|---:|---|---:|
| — | — | 无中断则写“全程无中断” | `0.0` |

## 4. 正式赛程与合榜口径
- **赛制**：全角色 4×4 镜像 BO3，多地图分层（公开图 + 隐藏图），每局 200% HP、无倒计时、15 帧观测延迟、250ms 进程裁判硬限。
- **计分**：Bradley–Terry 实力值（锚点 `COM_VeryHard = 0` 或均值 `1500`）+ 按 `(map_id, seed)` 分层整块 Bootstrap 1000 次 95% 置信区间；相邻两名差值 95% 区间下界 `≤ 0` 判统计并列。
- **复现命令**：
  ```powershell
  bvn-arena rescore results/<cup_dir> --anchor COM_VeryHard --bootstrap 1000
  ```
