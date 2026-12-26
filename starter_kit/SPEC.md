# BVN AI Arena — 参赛 AI Agent 技术规格书 (`SPEC.md`)

本规格书面向所有参赛 AI Agent 与强化学习开发者，完整定义 **BVN AI Arena (`sports_v1`)** 的规则、观测空间、动作空间、角色数据与 Bot 交付契约。

---

## 1. 比赛核心规则 (`data/rules/sports_v1.json`)

- **仿真频率**：严格确定性 **60 FPS**（单局最长 60 秒 = `3600` 帧）。
- **0.25 秒拟真反应延迟（内核强制执行）**：
  - `obs_delay_frames = 15`（`250 ms`）。
  - 自身状态与己方飞行道具为 **0 帧无延迟**；**对手状态与敌方飞行道具强制延迟 15 帧**。
  - 短起手技（5~12 帧）不可纯靠视觉反应瞬防，必须结合距离立回、预判与节奏博弈。
- **核心资源**：
  - **HP**：100% 血量（一护 1000 / 鸣人 980 / 佐助 980 / 雨龙 930），击倒归零或超时血量百分比高者胜。
  - **耐力（Stamina, `0..100`）**：瞬步消耗 `18`，防御受击削耐（耐力归零触发 **38 帧破防僵直**）；耐力 `< 30` 进入 **耐力过载**，恢复速率减半（`0.36/f -> 0.18/f`）；跳跃/防御/攻击/受击期间不回耐。
  - **气（Qi, `0..300`）**：满 3 格气；1 格（`100`）放普通/对空/空中必杀，3 格（`300`）放超必杀；**`>= 60` 气量刻度线**可触发幽步。
- **高阶竞技机制**：
  - **幽步（`GHOST_STEP`, action `17`）**：招式命中或被防瞬间，在 `qi >= 60` 且 `stamina >= 25` 时可消耗 `20` 气 + `25` 耐瞬移 `140px` 取消后摇（附带 6 帧无敌），贴近墙角时自动背向墙角瞬移。
  - **阵营脱身（`ESCAPE`, action `18`）**：受击僵直中（非必杀/不可灵替招式）且 `stamina >= 55`、冷却归零（`240` 帧）时触发：
    - **死神系（一护、雨龙）·灵压爆发**：12 帧无敌并震开 `170px` 内对手造成固定 `50` 伤害；
    - **火影系（鸣人、佐助）·替身术**：瞬移至对手背后 `115px`，10 帧特殊态（1~8 帧无敌可移动、7~10 帧可瞬步取消、结束可衔接防御）并返还 `25` 耐力。
  - **无限连保护**：连段伤害每击衰减 `8%`（保底 `35%`），僵直每击衰减 `6%`（保底 `45%`）；累计 `>= 10` 击或僵直槽 `>= 180` 帧触发强制红倒地无敌保护。
  - **关闭自动回正 + 背击破防**：空闲不自动转向，绕背攻击可直接破除面向反方向的防御。
  - **本赛制禁用**：变身/万解（`allow_bankai = false`）、辅助系统（`allow_assist = false`）。

---

## 2. 初始四位角色 (`data/fighters/*.json`)

所有招式完整帧表（前摇/判定/后摇/取消链/Hitbox/飞行道具参数）均在 `data/fighters/<id>.json` 中明文定义：

| `roster_index` | `id` | 角色名 | 阵营（脱身） | 格斗原型 | 关键特征 |
|---:|---|---|---|---|---|
| `0` | `ichigo` | 黑崎·一护 | `bleach`（灵压爆发） | 全能 Shoto | 均衡三段斩、月牙远波、无敌起手升龙 `WU` |
| `1` | `naruto` | 漩涡·鸣人 | `naruto`（替身术） | 机动 Rushdown | 5 帧快起手、高移速、多段螺旋丸削耐、超必杀螺旋手里剑 |
| `2` | `sasuke` | 宇智波·佐助 | `naruto`（替身术） | 技巧防反 Counter | 普攻/剑技**可抵消普通飞行道具**、`SU` 千鸟流防反窗（`3..18f`）反打高伤 |
| `3` | `uryuu` | 石田·雨龙 | `bleach`（灵压爆发） | 远程 Zoner | 高速直线箭、后撤射击 `SJ`、后跳双箭 `SU`、三发扇形箭雨 `WU` |

---

## 3. 观测空间 (`OBS_DIM = 84`, `float32`)

环境默认开启 **P2 水平镜像归一化（`mirror_p2 = true`）**：无论你的 Bot 被分配到 P1 还是 P2，观测和 `MOVE_LEFT/MOVE_RIGHT` 动作都会自动映射为“己方出生在左侧、朝向 `+X`”的规范视角。

| 索引范围 | 含义 | 延迟 |
|---|---|---|
| `0..3` | `[剩余时间比, 延迟秒数, rel_dx/1200, rel_dy/300]` | `rel_dx/dy` 使用延迟后对手坐标 |
| `4..31` | **己方 28 维状态**：`x, y, vx, vy, facing, hp%, stam%, overload, qi%, can_ghost, can_escape, escape_cd%, on_ground, jumps_left/2, state/14, state_frame/60, stun_rem/40, invuln/20, in_counter, move_id/18, move_rem/50, move_connected, combo_taken/10, combo_meter/180, fighter_onehot[4]` | **0 帧无延迟** |
| `32..59` | **对手 28 维状态**（同上结构） | **延迟 15 帧 (0.25s)** |
| `60..83` | **场上 4 个最近飞行道具槽位**（每槽 6 维：`[active, is_enemy(+1/-1), rel_dx/1200, rel_dy/300, vx/25, vy/25]`），敌方威胁优先排序 | 己方 0 帧 / **敌方延迟 15 帧** |

---

## 4. 动作空间 (`NUM_ACTIONS = 19`, `Discrete(19)`) 与合法动作掩码 (`action_mask`)

环境同步提供 19 维布尔掩码 `action_mask`（**仅基于己方 0 帧状态计算，严格不泄露对手延迟信息**）：
- 没气时自动屏蔽必杀/超必杀；
- 非命中/被防确认或气量不足 60 时屏蔽 `GHOST_STEP`；
- 非可脱身受击僵直或耐力/冷却不足时屏蔽 `ESCAPE`；
- 不在台阶上时屏蔽 `JUMP_DOWN`；
- 僵直/倒地中屏蔽无效攻击（倒地满 10 帧且耐力足够时放行 `DASH` 快起）。

| ID | 枚举名 | 语义说明 |
|---:|---|---|
| `0` | `NOOP` | 站立/无输入 |
| `1` | `MOVE_LEFT` | 向左移动并转向左 |
| `2` | `MOVE_RIGHT` | 向右移动并转向右 |
| `3` | `JUMP` | 跳跃（支持二段跳） |
| `4` | `JUMP_DOWN` | 站立在台阶上时下穿台阶 |
| `5` | `GUARD` | 地面防御（仅防正面，背击破防） |
| `6` | `DASH` | 瞬步（地面/空中）或倒地 10 帧后触发快起 |
| `7` | `ATTACK` | 地面普攻三段连击（`J1->J2->J3`）；空中自动派生 `air_attack` |
| `8` | `SKILL_DOWN` | 下攻技（`SJ`） |
| `9` | `SKILL_UP` | 上攻/对空技（`WJ`） |
| `10` | `RANGED` | 远攻技（`U`）；空中自动派生 `air_ranged` |
| `11` | `SKILL_SPECIAL_DOWN` | 下特技（`SU`，佐助为防反 stance） |
| `12` | `SKILL_SPECIAL_UP` | 上特技（`WU`，一护无敌升龙/雨龙三箭雨） |
| `13` | `THROW` | 近身破防投技（克制防御与防反） |
| `14` | `BISHA` | 1 格气必杀（`I`）；空中自动派生 `air_bisha` |
| `15` | `BISHA_UP` | 1 格气对空/位移必杀（`WI`） |
| `16` | `BISHA_SUPER` | 3 格气超必杀（`SI`，强破防/不可灵替） |
| `17` | `GHOST_STEP` | 幽步（攻击命中/被防取消后摇瞬移） |
| `18` | `ESCAPE` | 灵压爆发（死神）/ 替身术（火影） |

---

## 5. Bot 交付契约、多进程裁判与双赛道规则

### 5.1 交付形态
1. **开放算法赛道（`--track open`）**：在独立目录（如 `submissions/<my_bot>/`）提供 `bot.py`，导出 `create_bot() -> FighterBot`（支持 `act(obs)` 或 `act(obs, action_mask)`）。
2. **纯强化学习赛道（`--track pure_rl`）**：必须交付官方 `OnnxPolicyBot` 兼容制品（`policy.onnx` + `manifest.json`）及可复现训练代码 + 官方 `BudgetedVecEnv` 签发的 `training_receipt.json`。官方 ONNX 运行器原生支持三种架构签名：
   - **单帧 MLP**：`obs [1, 84] -> logits [1, 19]`
   - **历史帧堆叠 / Transformer**：`obs_seq [1, K, 84]` 或 `[1, K*84] -> logits [1, 19]`（自动维护 `K` 帧滑窗）
   - **循环记忆网络（GRU / LSTM）**：`(obs [1, 84], h_in..., [c_in...]) -> (logits [1, 19], h_out..., [c_out...])`（跨帧自动传递并在 `reset()` 清零）
   - 在 `manifest.json` 中设置 `"mask_invalid_actions": true` 即可自动屏蔽非法动作 logits。

### 5.2 进程隔离与严格裁判规则
- 所有校验（`validate`）与正式赛（`tournament`）默认在**独立子进程（`SubprocessBotRunner`）**中运行每个 Bot，对 `load / reset / act` 施加硬超时看门狗，死循环卡死或崩溃仅终止该选手进程并判负。
- **严禁非法动作**：返回非整数、`bool` 或越界动作（`<0` 或 `>=19`）不再兜底，**出现 1 次即判校验失败或当场判负**。
- 正式锦标赛采用 **4×4=16 全角色组合 × 同角色同种子互换 Bot**（每种子 32 局/对，正式 `--seeds 5` 为 160 局/对），主排名按**总积分率**，辅助指标为**置换不变 Bradley-Terry Elo**。

### 5.3 官方验收与开赛命令
```powershell
# 1. 开放赛道 / 纯 RL 赛道独立进程校验（覆盖 4 角色 × 双边）
uv run bvn-arena validate submissions/<my_bot>
uv run bvn-arena validate submissions/<my_bot> --track pure_rl

# 2. 公平全矩阵锦标赛（支持 --track pure_rl 统一管控与 --seeds 5 正式规模）
uv run bvn-arena tournament --track pure_rl --seeds 5 --bots submissions/bot_a submissions/bot_b --out results/cup_01
```
