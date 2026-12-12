# ResNet18_50pct 阶段结果

## 本阶段

状态：completed。只执行本模型的请求种子；后续模型没有启动。

## 真实验证结果（病灶级）

| seed | epochs | best_epoch | macro_f1 | accuracy | balanced_accuracy | macro_ovr_auc |
|---|---|---|---|---|---|---|
| 0 | 11 | 6 | 0.63007 | 0.82075 | 0.71379 | 0.96849 |

## 实际成本

| seed | device_name | training_wall_s | load_pretrained_s | final_restore_validation_s | microbatch | gradient_accumulation | peak_sampled_rss_bytes | peak_sampled_swap_used_bytes | cuda_peak_allocated_bytes | cuda_peak_reserved_bytes |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | NVIDIA GeForce RTX 4060 Laptop GPU | 222.67141 | 0.67823 | 1.51841 | 16 | 2 | 2536247296 | 0 | 639666688 | 769654784 |

秒与字节为原始单位。累计训练墙钟不含中断等待和下载；验证和 checkpoint 写入包含在训练墙钟内，最终重载复核单列。内存为采样或 CUDA allocator 峰值，非整卡硬件峰值。
每个 seed 的概率、逐类指标、混淆矩阵与结果哈希位于对应 outputs/*/runs/ResNet18/seed*/。

## 下一阶段及预计耗时

```json
{
  "next_stage": "DeiT-Tiny_50pct",
  "available": true,
  "source": "outputs/main/runs/DeiT-Tiny/seed0/training_history.csv",
  "single_seed_max_epoch_s": 607.7583868905876,
  "stage_max_epoch_s": 607.7583868905876,
  "planning_reserve_30_to_60pct_s": [
    790.085902957764,
    972.4134190249403
  ],
  "scope": "Measured train/validation/checkpoint epochs, scaled by training images; excludes load/download/preflight; early stopping and thermals uncertain."
}
```

如果下一模型尚无 CUDA epoch 实测，时间记为 unavailable。早停可能缩短，持续散热和其他负载可能延长。没有将 Mac 时间按未经验证的倍数换算。

## 当前状态

本阶段计算已结束。运行脚本记录进程退出后，可手动启动下一阶段：DeiT-Tiny_50pct。
