# sports_v3 轻量 GRU 流程参考（20动作）

这是 final sports_v3 上新训练的流程参考，不是高强度或可竞争性模型。旧19动作的 ppo_gru_baseline / sports_v2_reference 仅为历史档案，权重及收据未改写。

- 真实 CPU 训练：16,384 环境步、16 次完整 PPO 更新、37.25 秒训练窗口；policy_changed=true；没有完成 episode（本次是训练/导出/验证冒烟，不能据此评竞技强度）。
- 正式内核 SHA-256：`c1e75b8a1d7e979d39fbe99f7e82251183c2cdab78c740edca9b62cfa6aa05fe`。
- 正式规则指纹：`17b0cb23a2e1e7d2e2cc1fd599c5bc7971af5757899567c242311e960488cc0e`。
- 单文件 ONNX 29,583 字节；SHA-256：`a8542d0fe514b7975e6fef7074977b8d48770a0c4adcd6703a52ab65fe377f8f`。实际 ONNX checker通过，obs=[1,84]、h_in=[1,1,16]、logits=[1,20]、h_out=[1,1,16]；正式凭证与该权重字节绑定。
- 独立子进程校验实际通过 4 人×双边（终结之谷/瀞灵廷）720 步，平均 2.608ms、P99 48.470ms、最大 238.518ms，0超时/非法。首轮曾在并行验收环境中发生一次佐助决策超过250ms，依正式门槛判失败；随后复测按原门槛通过，不能把单次通过视为所有机器/载荷下都不会超时。

从仓库根复现（使用其他未占用输出目录，禁止覆盖历史模型或改签凭证）。本次 PyTorch 2.11.0+cpu；全部种子、对手、训练器摘要与环境版本见训练收据。

```sh
uv run python starter_kit/train_ppo_baseline.py --cpu --arch gru --hidden 16 --seq-len 8 --num-envs 16 --rollout-len 64 --total-steps 16384 --ppo-epochs 2 --seed 407 --opponent builtin:L2 --opponent builtin:L3 --opponent selfplay --deterministic-eval --name sports_v3_reference --out-dir results/reproduction
uv run bvn-arena validate results/reproduction/sports_v3_reference --track pure_rl
```

版本或运行环境改变时应重新生成真实训练成果及凭证；不得把旧模型包装成现版训练。
