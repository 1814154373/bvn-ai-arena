# 自选训练实验 · sports_v5

BVN_DRILLS 返回本页，同 BVN_RULES 开始个人计时。普通调用、后台任务仍需 BVN_USE 和本会话令牌。专项不计排名。你决定是否使用、实验顺序、判据、权重和留出集。训练脚本可以重写，推理只能用本席训练的纯模型，禁止规则兜底、脚本接管和读取未来状态。

## 课程

train_strong_benchmark.py 的 --artifacts-dir 下原子替换 plan.json，必须有非空 reason。每次整份覆盖，未填字段恢复模板默认。先写初始计划再开训练，运行中在下个 rollout 读入，已开局的陪练打完本局才换。changes.jsonl 记录应用步数，BVN_STATUS 可看拒绝原因。只含结构的示例如下，概率和循环由你选择。

~~~json
{"reason":"检验不同开局节奏的迁移","drills":[{"name":"barrage","weight":0.2,"jitter":15},{"name":"mine","fighter":"uryuu","weight":0.1,"loop":[[0,9],[10,1],[0,31]]}]}
~~~

每个对手角色的 weight 之和最多 1，余量由原有对手池及 selfplay 分配。jitter 为从 0 到指定帧数随机偏移起点，最多 300。loop 由 [动作ID,持续帧数] 组成，最多128段、每段1到600帧。预置为 barrage 雨龙每36帧一次远攻、guard 一护格挡后出招、pressure 鸣人压起身、meter 佐助耗气尝试。陪练仅循环输入，无读心或命中保证。--opponent-fighter 可固定对手角色，--fighter-weights 按一护、鸣人、佐助、雨龙指定己方正权重。固定角色阶段应另做全阵容验证。

## 奖励与读数

block、avoid、reserve 均默认 0，范围 -5 到 5。依次乘以新进入防御硬直次数、最近敌弹在延迟观测中越过自身且超过15帧无伤无格挡的次数（20帧去重）、单局气量历史峰值的增量除以300。自动重置帧不计。avoid 可能受高低差及投射物换槽影响，不能证明主动躲避。reserve 每局最多计一份，可能诱发囤气。latest.json 的 signals 还给出 spent 累计净下降量除以300。训练读数和录像统计口径不同。

damage_dealt、damage_taken、ko、connect、attempt 系数均为0到5，默认1。connect 控制接触奖励（包括被防），attempt 仅缩放用 --attempt-bonus-start 显式启动的探索奖励。shape 控制时间、停滞等引导，可设 0。角色专属位置奖励和历史专属对手池只在传入 --legacy-curriculum 时开启。角色资源、输出分支、快照、opponents 与同权重对照见 BVN_DIAGNOSTICS。没有要求必须格挡、攒气、使用全部招式或追求任何代理分数。检查不同种子、地图、历史策略、双方换边和实战胜负，记录舍弃方案及理由。

## 自定探索分布

计划字段 explore 为对象，键是字符串动作 ID（0 到 20），值是 -5 到 5 的采样 logit 偏移量，缺省全部为零。你可用它试探稀有动作。每次按同一偏移量采样及重算 PPO 概率，合法掩码仍然生效。只作用于训练中的己方采样，无条件判断，不随局势切换，不进入快照对手、候选评估和 ONNX。偏移过强可能使训练与实战分布偏离，撤除后须重新评估。被采样的次数不能代表已经学会。

## 候选诊断

在席位执行下列 Python，按需缩小样本。--tests 可选上述四项，--fighters、--maps、--seeds、--sides 0 1、--qi 0 100 300 均可多选。默认零气，非零为双方同气的专项条件。--limit 默认900，最多3600。单局到上限未决，winner 1/2 表示左/右获胜，其他值不算胜。正式比赛另按 BO3 继承气量。

~~~python
import os, sys, subprocess
subprocess.run([sys.executable,"starter_kit/probe.py","--bot","submissions/"+os.environ["BVN_SEAT"],"--tests","barrage","pressure","--out","results/probe.json"],check=True)
~~~

逐局 JSON 含首个可见敌弹决策帧 first_seen、首次掉血 first_damage、合法帧 legal、实际输入 inputs、招式 moves、伤害、格挡 blocks、防后30帧内命中 reply、起身 wake 和30帧内再被击 wake_hit、敌弹数 shots、空中或无敌时未掉血穿越数 slipped、气量峰值/净增减和过载帧。穿越只是代理，首伤也可能来自其他招式。所有训练与评估使用原延迟。正式比赛不加载陪练与奖励代码。

客户端自动读取本席 results/probe.json（最多 4 MB），按场景、角色、初始气量汇总为自报数据。更换候选时另存旧报告，在 NOTES 中标明模型哈希和参数。
