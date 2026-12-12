# Swin-T 阶段结果

## 本阶段

状态：completed。只执行本模型的请求种子；后续模型没有启动。

## 真实验证结果（病灶级）

| seed | epochs | best_epoch | macro_f1 | accuracy | balanced_accuracy | macro_ovr_auc |
|---|---|---|---|---|---|---|
| 0 | 14 | 9 | 0.76772 | 0.89623 | 0.78522 | 0.98762 |
| 1 | 20 | 15 | 0.76555 | 0.89151 | 0.77262 | 0.98668 |
| 2 | 15 | 10 | 0.74347 | 0.88208 | 0.76676 | 0.98504 |
| mean | unavailable | unavailable | 0.75891 | 0.88994 | 0.77487 | 0.98645 |
| SD (ddof=1) | unavailable | unavailable | 0.01342 | 0.00721 | 0.00943 | 0.00131 |

## 实际成本

| seed | device_name | training_wall_s | load_pretrained_s | final_restore_validation_s | microbatch | gradient_accumulation | peak_sampled_rss_bytes | peak_sampled_swap_used_bytes | cuda_peak_allocated_bytes | cuda_peak_reserved_bytes |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | NVIDIA GeForce RTX 4060 Laptop GPU | 1638.28126 | 0.63143 | 3.80190 | 4 | 8 | 3426942976 | 0 | 972065792 | 1035993088 |
| 1 | NVIDIA GeForce RTX 4060 Laptop GPU | 2401.48741 | 0.46352 | 4.05158 | 4 | 8 | 3427663872 | 0 | 972065792 | 1035993088 |
| 2 | NVIDIA GeForce RTX 4060 Laptop GPU | 1763.48670 | 0.71412 | 3.86302 | 4 | 8 | 3427958784 | 0 | 972065792 | 1035993088 |

秒与字节为原始单位。累计训练墙钟不含中断等待和下载；验证和 checkpoint 写入包含在训练墙钟内，最终重载复核单列。内存为采样或 CUDA allocator 峰值，非整卡硬件峰值。
每个 seed 的概率、逐类指标、混淆矩阵与结果哈希位于对应 outputs/*/runs/Swin-T/seed*/。

## 下一阶段及预计耗时

```json
{
  "next_stage": "ResNet18_50pct",
  "available": true,
  "source": "outputs/main/runs/ResNet18/seed0/training_history.csv",
  "single_seed_max_epoch_s": 456.1420292454353,
  "stage_max_epoch_s": 456.1420292454353,
  "planning_reserve_30_to_60pct_s": [
    592.9846380190659,
    729.8272467926965
  ],
  "scope": "Measured train/validation/checkpoint epochs, scaled by training images; excludes load/download/preflight; early stopping and thermals uncertain."
}
```

如果下一模型尚无 CUDA epoch 实测，时间记为 unavailable。早停可能缩短，持续散热和其他负载可能延长。没有将 Mac 时间按未经验证的倍数换算。

## 当前状态

本阶段计算已结束。运行脚本记录进程退出后，可手动启动下一阶段：ResNet18_50pct。
