# DeiT-Tiny_50pct 阶段结果

## 本阶段

状态：completed。只执行本模型的请求种子；后续模型没有启动。

## 真实验证结果（病灶级）

| seed | epochs | best_epoch | macro_f1 | accuracy | balanced_accuracy | macro_ovr_auc |
|---|---|---|---|---|---|---|
| 0 | 22 | 18 | 0.72034 | 0.88050 | 0.73233 | 0.96838 |

## 实际成本

| seed | device_name | training_wall_s | load_pretrained_s | final_restore_validation_s | microbatch | gradient_accumulation | peak_sampled_rss_bytes | peak_sampled_swap_used_bytes | cuda_peak_allocated_bytes | cuda_peak_reserved_bytes |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | NVIDIA GeForce RTX 4060 Laptop GPU | 576.75838 | 0.59849 | 2.07250 | 8 | 4 | 2400747520 | 0 | 408339456 | 476053504 |

秒与字节为原始单位。累计训练墙钟不含中断等待和下载；验证和 checkpoint 写入包含在训练墙钟内，最终重载复核单列。内存为采样或 CUDA allocator 峰值，非整卡硬件峰值。
每个 seed 的概率、逐类指标、混淆矩阵与结果哈希位于对应 outputs/*/runs/DeiT-Tiny/seed*/。

## 下一阶段及预计耗时

```json
{
  "next_stage": "test_statistics",
  "available": false,
  "reason": "Final inference/statistics not timed on the destination yet."
}
```

如果下一模型尚无 CUDA epoch 实测，时间记为 unavailable。早停可能缩短，持续散热和其他负载可能延长。没有将 Mac 时间按未经验证的倍数换算。

## 当前状态

本阶段计算已结束。运行脚本记录进程退出后，可手动启动下一阶段：test_statistics。
