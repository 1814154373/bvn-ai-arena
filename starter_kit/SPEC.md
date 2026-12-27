# BVN AI Arena — 参赛 AI Agent 技术规格书 (`SPEC.md`)

本规格书定义 **BVN AI Arena 正式赛 `sports_v5`** 的规则、观测、动作和 Bot 交付契约。观测仍为 84 维；动作表升级到 21 项。真人练习预设不是正式赛规则。

---

在训练包根目录运行 `uv sync --locked --no-install-project` 后，Windows 使用 `.\scripts\build_core.ps1` 构建，其他系统使用 `uv run --no-sync maturin develop --release --locked`。先读 `starter_kit/AGENT_PROMPT_TEMPLATE.md`。训练包不含已训练的基准模型。

## 1. 比赛核心规则 (`data/rules/sports_v1.json`)

- **仿真频率**：确定性 **60 FPS**，正式单局无倒计时，时间特征 `obs[0]` 恒为 1。无伤害看门狗只会产生技术中止。
- **0.25 秒拟真反应延迟（内核强制执行）**：
  - `obs_delay_frames = 15`（`250 ms`）。
  - 自身状态与己方飞行道具为 **0 帧无延迟**；**对手状态与敌方飞行道具强制延迟 15 帧**。
  - 短起手技（5~12 帧）不可纯靠视觉反应瞬防，必须结合距离立回、预判与节奏博弈。
- **核心资源**：
  - **HP**：每局重置为角色配置基础 HP 的 **200%**。一方 HP 归零判 KO；同帧双方归零为双 KO。禁止按时间或剩余血量决胜。
  - **耐力（0–100）**。瞬步消耗 20。正面普通格挡扣耐恰好到零仍成立，耐力不足才触发 42 帧破防和过载。格挡削血 5%，可致死，破防伤害为 10%。普通消耗恢复延迟 48 帧，透支 96 帧。地面每帧恢复 1，防御和防御硬直 0.4，攻击 0.55。过载在可恢复状态每帧回 0.3，恢复到 30 解除。空中、瞬步、幽步与灵替特殊态不自然回耐。
  - **倒地与起身**。倒地触地清除恢复延迟。浮空击飞仍可能被追击，躺地和起身受保护。普通与重倒地躺地计时分别为 30、54 帧。反弹窗口或普通躺地满足快起条件时可用 12 耐瞬步起身。保护倒地、重摔或本连伤害超过 480 时不可快起。起身无敌 12 帧。
  - **气（Qi, `0..300`）**：满 3 格气；1 格（`100`）放普通/对空/空中必杀，3 格（`300`）放超必杀；**`>= 60` 气量刻度线**可触发幽步。
- **高阶竞技机制**：
  - **方向幽步**：动作 17 幽腾（上）；动作 19 地面幽突、空中幽坠（下）。单独发送相应 ID 即可，不读上一帧方向，不要求命中、被防或先出招；不能借此从自身受击、倒地等不可行动状态中脱身。正式 BO3 首局 0 气，换边后按选手继承上局剩余气量，每小局重置生命、耐力和冷却，门槛 `qi >= 60 && !overload`，发动扣 60 气、80 耐，透支触发过载；幽突起始帧静止，随后 22 帧共移动 88 px，合计 23 帧无敌，受场边限制，近墙朝场内；幽腾上行、幽坠下行。动作 6 始终是瞬步请求，没有第四种幽步。
  - **阵营脱身（`ESCAPE`, action `18`）**：受击僵直中（非必杀/不可灵替招式）且气量至少 100、耐力至少 50。消耗 100 气，暂不设置额外冷却。
    - **死神系（一护、雨龙）·灵压爆发**：扣 100 耐，透支进入过载。12 帧无敌并震开 `170px` 内对手造成固定 `50` 伤害；
    - **火影系（鸣人、佐助）·替身术**：返还最后一击伤害并回满耐力，向远离对手的方向移动 115px，持续 10 帧。位移和时序仍为近似值。
  - **无限连保护**。普通连击不逐击减伤，僵直每多一击衰减 3%，比例下限 50%，实际僵直至少 8 帧。非必杀命中时，20 击或累计僵直槽达到 420 触发保护。同一特殊技在同一连段中重新施放并再次命中会中断连击，同一次施放的多段除外。
  - **关闭自动回正 + 背击破防**：空闲不自动转向，绕背攻击可直接破除面向反方向的防御。
  - **本赛制禁用**：变身/万解（`allow_bankai = false`）、辅助系统（`allow_assist = false`）。

---

## 2. 初始四位角色 (`data/fighters/*.json`)

所有招式完整帧表（前摇/判定/后摇/取消链/Hitbox/飞行道具参数）均在 `data/fighters/<id>.json` 中明文定义：

| `roster_index` | `id` | 角色名 | 阵营（脱身） | 格斗原型 | 关键特征 |
|---:|---|---|---|---|---|
| `0` | `ichigo` | 黑崎·一护 | `bleach`（灵压爆发） | 全能 Shoto | 均衡三段斩、月牙远波、无敌起手升龙 `WU` |
| `1` | `naruto` | 漩涡·鸣人 | `naruto`（替身术） | 机动 Rushdown | 6 帧普攻起手、四段普攻、高移速、多段螺旋丸削耐、超必杀螺旋手里剑 |
| `2` | `sasuke` | 宇智波·佐助 | `naruto`（替身术） | 技巧防反 Counter | 普攻/剑技**可抵消普通飞行道具**、`SU` 千鸟流防反窗（`4..17f`）反打高伤 |
| `3` | `uryuu` | 石田·雨龙 | `bleach`（灵压爆发） | 远程 Zoner | 高速直线箭、后撤射击 `SJ`、后跳双箭 `SU`、三发扇形箭雨 `WU` |

---

### 连续输入与记忆策略

方向幽步不使用两帧组合：当动作掩码允许时直接选择 17 或 19。跨帧信息仍适用于[角色派生与空中瞄准](../docs/character-mechanics.md)，训练和推理的历史缓冲每局重置。另见[方向幽步的来源、状态与验收](../docs/幽步规则与版本依据.md)。若已有真实受击连段，幽步后续击不为攻方集气；在通用连击衰减上额外乘第 1/2/≥3 次幽步的 0.70/0.40/0.00，连段清零后恢复。若对方正在承受本次攻击造成的防御僵直，幽步可解除对应僵直。这两项是**成功发动后的情境效果**，不是发动前提。

## 3. 多图机制与观测空间 (`OBS_DIM = 84`, `float32`)

### 3.1 原版 BVN 多图池（2 公开 + 6 隐藏盲测）
- **公开训练图（`data/maps/`）**：`shumatsu_no_tani`（终结之谷，宽 1160px，5 块河岸落脚高台）、`seireitei`（瀞灵廷，宽 1200px，3 块屋檐高台）。`BudgetedVecEnv` 与 `train_ppo_baseline.py` 默认在公开 2 图上轮转训练。
- **隐藏竞赛盲测图（`data/maps/hidden/`）**：`las_noches`（虚夜宫，纯平无台）、`konoha_mura`（木叶村，6 块错落屋顶）、`konoha_roof`（木叶楼顶，4 层纵深塔台）、`karakura`（空座町，9 块双层雨棚）、`uchiha_mura`（宇智波村，右侧非对称回廊）、`snowfield`（雪原，1800px 超宽地形 + 4 块高空冰桥）。纯 RL 训练和收据只接受两张公开图或兼容场地 `standard_arena`。组织者须单独保管隐藏图，完整仓库与默认 wheel 含有这些文件。隐藏图不计入 `compute_ruleset_fingerprint()`，正式赛揭晓时已训练的纯 RL 收据仍然有效。
- **跨地图尺度不变性**：`obs[2]`（`rel_dx`）与飞行道具相对横向距离恒按基准 `1200.0` 归一化，确保跨宽度地图（1160px–1800px）的近身/远程距离像素手感完全一致；`self_x`（`obs[4]`）与 `opp_x`（`obs[32]`）按当前 `map.width` 归一化到 `[0, 1]`，保留真实的版边/墙角贴近感。

环境默认开启 **P2 水平镜像归一化（`mirror_p2 = true`）**：无论你的 Bot 被分配到 P1 还是 P2，观测和 `MOVE_LEFT/MOVE_RIGHT` 动作都会自动映射为“己方出生在左侧、朝向 `+X`”的规范视角。

| 索引范围 | 含义 | 延迟 |
|---|---|---|
| `0..3` | `[无限时为 1, 延迟秒数, rel_dx/1200, rel_dy/300]` | `rel_dx/dy` 使用延迟后对手坐标 |
| `4..31` | **己方 28 维状态**：`x, y, vx, vy, facing, hp%, stam%, overload, qi%, can_ghost, can_escape, escape_cd%, on_ground, jumps_left/2, state/14, state_frame/60, stun_rem/40, invuln/20, in_counter, move_id/18, move_rem/50, move_connected, combo_taken/20, combo_meter/420, fighter_onehot[4]` | **0 帧无延迟** |
| `32..59` | **对手 28 维状态**（同上结构） | **延迟 15 帧 (0.25s)** |
| `60..83` | **场上 4 个最近飞行道具槽位**（每槽 6 维：`[active, is_enemy(+1/-1), rel_dx/1200, rel_dy/300, vx/25, vy/25]`），敌方威胁优先排序 | 己方 0 帧 / **敌方延迟 15 帧** |

---

## 4. 动作空间 (`NUM_ACTIONS = 21`, `Discrete(21)`) 与合法动作掩码 (`action_mask`)

环境同步提供 21 维布尔掩码 `action_mask`（仅使用本侧允许获得的信息）：
- 没气时自动屏蔽必杀/超必杀；
- 两个方向幽步按开关、自身当前可行动状态与气耐决定；空挥、对手远离、对手是否成功格挡都不是禁用条件；
- 非可脱身受击僵直或气量或耐力不足时屏蔽 `ESCAPE`；
- 中立地面仅在高台上可下穿。雨龙部分空中射击起手允许 `JUMP/JUMP_DOWN` 调整弹道；这两种输入不是方向幽步的前缀；
- 普通倒地仅在已落地、本次输入处理到倒地第 10 帧起且耐力足够时放行 `DASH` 快起；超连、重复技或断连触发的保护倒地始终不可快起。

| ID | 枚举名 | 语义说明 |
|---:|---|---|
| `0` | `NOOP` | 站立/无输入 |
| `1` | `MOVE_LEFT` | 向左移动并转向左 |
| `2` | `MOVE_RIGHT` | 向右移动并转向右 |
| `3` | `JUMP` | 跳跃（支持二段跳） |
| `4` | `JUMP_DOWN` | 中立高台下穿；雨龙部分空中射击起手压低弹道。不是幽步的前置动作 |
| `5` | `GUARD` | 地面防御（仅防正面，背击破防） |
| `6` | `DASH` | 单 L 的瞬步请求，是否执行取决于当前状态；反弹、躺地快起限制见第 1 节。不会因此前命中而变成幽步 |
| `7` | `ATTACK` | 地面普攻按角色派生，鸣人、佐助支持四段，佐助另有重新点按分支；空中自动派生 `air_attack` |
| `8` | `SKILL_DOWN` | 下攻技（`SJ`） |
| `9` | `SKILL_UP` | 上攻/对空技（`WJ`） |
| `10` | `RANGED` | 远攻技（`U`）；空中自动派生 `air_ranged` |
| `11` | `SKILL_SPECIAL_DOWN` | 下特技（`SU`，佐助为防反 stance） |
| `12` | `SKILL_SPECIAL_UP` | 上特技（`WU`，一护无敌升龙/雨龙三箭雨） |
| `13` | `THROW` | 近身破防投技（克制防御与防反） |
| `14` | `BISHA` | 1 格气必杀（`I`）；仅佐助和雨龙可在空中派生 `air_bisha` |
| `15` | `BISHA_UP` | 1 格气对空/位移必杀（`WI`），雨龙禁用 |
| `16` | `BISHA_SUPER` | 3 格气超必杀（`SI`，强破防/不可灵替） |
| `17` | `GHOST_RISE` | 幽腾：从地面或空中上冲。真人 W+L；Bot 当帧直接发 17 |
| `18` | `ESCAPE` | 灵压爆发（死神）／替身术（火影）；不属于幽步 |
| `19` | `GHOST_DOWN` | 地面向前幽突／空中向下幽坠。真人 S+L；Bot 当帧直接发 19，由自身落地状态分派 |
| `20` | `THROW_SKILL` | 第二投，真人贴身方向加 U。方向加 J 对应普通投 13 |

---

## 5. Bot 交付契约、多进程裁判与双赛道规则

### 5.1 交付形态
1. **开放算法赛道（`--track open`）**：在独立目录（如 `submissions/<my_bot>/`）提供 `bot.py`，导出 `create_bot() -> FighterBot`（支持 `act(obs)` 或 `act(obs, action_mask)`）。
2. **纯强化学习赛道（`--track pure_rl`）**：必须交付官方 `OnnxPolicyBot` 兼容制品（`policy.onnx` + `manifest.json`）及可复现训练代码 + 官方 `BudgetedVecEnv` 签发的 `training_receipt.json`。官方 ONNX 运行器原生支持三种架构签名：
   - **单帧 MLP**：`obs [1, 84] -> logits [1, 21]`
   - **历史帧堆叠 / Transformer**：`obs_seq [1, K, 84]` 或 `[1, K*84] -> logits [1, 21]`（自动维护 `K` 帧滑窗）
   - **循环记忆网络（GRU / LSTM）**：`(obs [1, 84], h_in..., [c_in...]) -> (logits [1, 21], h_out..., [c_out...])`（跨帧自动传递并在 `reset()` 清零）
   - 在 manifest 中明确 `deterministic`。为 true 时选最大 logit，为 false 时按 softmax 概率用固定种子采样，随机数生成器每局以 `seed + side * 9973` 重新初始化。两种方式都支持先应用动作掩码。参考训练器用 `--deterministic-eval` 导出前者，默认导出后者。正式赛冻结模型和 manifest，比较不同决策方式时另建非排名实验目录。
   - 请导出单文件 ONNX，所有权重内嵌到模型中（PyTorch 导出时设置 `external_data=False`）。裁判只加载摘要覆盖的模型字节，外部权重文件不属于收据验证范围。
   - 在 `manifest.json` 中设置 `"mask_invalid_actions": true` 即可自动屏蔽非法动作 logits。

#**协议迁移与能检查的边界。** 19 或 20 输出 ONNX 不能作为当前 21 输出模型；manifest 或收据如明确标注旧 `num_actions`／`ruleset_id`，不得作为新版提交。开放赛道的任意 `bot.py` 即使仍把 17 当老动作，也可能输出范围内的整数；没有 manifest 时裁判不能可靠识别这种语义错误。维护者须按新表迁移，记录 `ruleset_id: sports_v5`、`num_actions: 21`，实际测试 6/17/18/19/20，再提交。合法策略可只选动作子集；无需为了证明新版而在每场强迫出满 21 招。

## 5.2 进程隔离与严格裁判规则
- 所有校验（`validate`）与正式赛（`tournament`）默认在**独立子进程（`SubprocessBotRunner`）**中运行每个 Bot，对 `load / reset / act` 施加硬超时看门狗，死循环卡死或崩溃仅终止该选手进程并判负。
- **严禁非法动作**：返回非整数、`bool` 或越界动作（`<0` 或 `>=21`）不再兜底，**出现 1 次即判校验失败或当场判负**。
- 每次 act 的 **250 ms 单步硬限**由父进程单调时钟测量，从发送开始到收到整条回复；超过即判该小局负。恰好等于边界有效。双方都要判罚，崩溃、断连、一次非法返回与超时均有记录。15 帧只表示仿真观察延迟。掩码用于表示当前可执行性，越界、布尔值和非整数属于协议非法。
- 每对 Bot、每个种子有 16 个角色组合、32 场镜像 BO3；小局数由赛果决定。每个系列最多三小局，先到两胜；小局间交换侧别、角色跟随选手，继承个人气量，重置血量、耐力、冷却和策略进程。同一对角色、同一个种子编号下，两套选角分配及其左右镜像共享相应小局的种子；换边时角色随选手。不同种子编号互不重叠，历史对局以原始录像为准。选角列表不可重复，试验次数必须是正整数。单边弃权由对方赢该局；双 KO 无小局胜者；双边弃权、操作员中止或连续 3600 帧无伤害均不给胜分。系列未到两胜记未决。
- 榜单使用已决系列的胜率和 Bradley–Terry Elo，分数与 Elo 同值并列；未决系列另列。没有已决小局的角色显示为“—”，不纳入最低角色得分。新赛事的平均延迟和 P99 按每名选手全部决策样本计算，包含未决局与实际超时。单局伤害、HP、连段属于诊断项。操作员中止的赛事保留已有部分结果，冠军未决。

### 5.3 官方验收与开赛命令
```powershell
# 1. 开放赛道 / 纯 RL 赛道独立进程校验（覆盖 4 角色 × 双边 × 公开 2 图）
uv run bvn-arena validate submissions/<my_bot>
uv run bvn-arena validate submissions/<my_bot> --track pure_rl

# 2. 一键挑战三档官方基准（低级 COM_VeryHard / 中级 COM_Hell / 高级 Strong_RL）
uv run bvn-arena challenge submissions/<my_bot> --track pure_rl --maps public --workers 2

# 3. 公平全矩阵多图并发锦标赛（支持 --workers、--replay-mode compact、--resume、--merge）
uv run bvn-arena tournament --track pure_rl --maps public --seeds 3 --workers 2 --replay-mode compact --bots submissions/bot_a submissions/bot_b --out results/cup_01

# 4. 离线筛选子集并锚定重算 BT-Elo 与 95% CI
uv run bvn-arena rescore results/cup_01 --exclude bot_x --anchor COM_VeryHard
```

### 5.4 训练、复现与独立审核

赛外训练没有统一次数、步数或墙钟上限。`--total-steps`、`--max-wall-sec`、显式 `--until-interrupt` 都是操作者为一次作业选的停止方式。先做小规模真实更新，再按资源扩展。以下命令从仓库根执行，输出名应为新名字。

```sh
uv run python -m bvn_arena.training_job --log-dir results/job_a -- python starter_kit/train_ppo_baseline.py --cpu --arch gru --hidden 16 --seq-len 4 --num-envs 4 --rollout-len 8 --total-steps 128 --seed 72 --opponent builtin:L2 --name agent_a
uv run bvn-arena validate submissions/agent_a --track pure_rl
uv run bvn-arena match --p1 submissions/agent_a --p2 builtin:L2 --seed 72 --replay results/check.replay.json
uv run bvn-arena verify-replay results/check.replay.json
```

默认批量训练以独立单局采样，每次重置为零气，连续 3600 帧无伤害返回 done 且 winner=0。两张公开图需至少 32 个默认环境才能覆盖全部有序角色组合与地图。另用 BO3 评测验证跨局气量。

训练参考脚本可重复传入 `--opponent` 组成池，条目为内置 spec、自定义提交路径或 `selfplay`。以相同架构和 hidden 值、全新输出名，传入 `--opponent selfplay --opponent-checkpoint submissions/agent_a/policy.pt` 即可对冻结的历史自身模型训练。改变算法或网络时保留 84 维观测、21 动作的参赛接口。开放赛道可用搜索、规划、规则或混合策略；纯 RL 由官方 ONNX 运行器执行导出策略。

组织者保留训练命令、种子、模型及对手版本、依赖与硬件、实际更新和日志。外层 job.json 记录作业退出状态和总时长，训练收据另记环境步数和训练耗时。校验规则配置的规范 JSON 指纹、编译内核标识、模型摘要；收据的种子、环境数、实际采样和胜负平记录应自洽。19 输出的 v1/v2 ONNX 不符合 21 输出契约；旧收据、旧规则指纹和旧内核结果不作为新版资质。不得改标签、伪造收据或给旧策略填充一个动作当作新训。用当前版本真实训练并独立 validate；历史记录原样留存。

每场正式小局保存压缩录像和摘要。归档取当时的文件；丢失或摘要不符时报告不可用。完整历史帧可按存储值观看。紧凑轨迹需相同动作协议、规则与内核才能从输入重建；旧 17 不可按新 17 解码。跨版本不重放动作、不合榜；需要复核旧赛就使用当时的源码、规则、模型、判罚记录。即使同种子同名 Bot，用今天的代码重跑也是新比赛。当时的往返耗时与外部中止不能靠重演求得。
