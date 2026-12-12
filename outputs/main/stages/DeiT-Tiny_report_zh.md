# DeiT-Tiny 阶段结果

## 本阶段

状态：completed。只执行本模型的请求种子；后续模型没有启动。

## 真实验证结果（病灶级）

| seed | epochs | best_epoch | macro_f1 | accuracy | balanced_accuracy | macro_ovr_auc |
|---|---|---|---|---|---|---|
| 0 | 15 | 10 | 0.74341 | 0.87579 | 0.80226 | 0.98037 |
| 1 | 16 | 11 | 0.77020 | 0.90723 | 0.75606 | 0.98098 |
| 2 | 22 | 21 | 0.77561 | 0.89465 | 0.78713 | 0.98148 |
| mean | unavailable | unavailable | 0.76307 | 0.89256 | 0.78182 | 0.98094 |
| SD (ddof=1) | unavailable | unavailable | 0.01724 | 0.01583 | 0.02355 | 0.00055 |

## 实际成本

| seed | device_name | training_wall_s | load_pretrained_s | final_restore_validation_s | microbatch | gradient_accumulation | peak_sampled_rss_bytes | peak_sampled_swap_used_bytes | cuda_peak_allocated_bytes | cuda_peak_reserved_bytes |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | NVIDIA GeForce RTX 4060 Laptop GPU | 793.45169 | 0.12179 | 1.95745 | 8 | 4 | 2956480512 | 0 | 408339456 | 432013312 |
| 1 | NVIDIA GeForce RTX 4060 Laptop GPU | 868.97656 | 0.14989 | 1.69442 | 8 | 4 | 2966921216 | 0 | 408339456 | 432013312 |
| 2 | NVIDIA GeForce RTX 4060 Laptop GPU | 1182.43753 | 0.12405 | 1.90859 | 8 | 4 | 2967535616 | 0 | 408339456 | 432013312 |

秒与字节为原始单位。累计训练墙钟不含中断等待和下载；验证和 checkpoint 写入包含在训练墙钟内，最终重载复核单列。内存为采样或 CUDA allocator 峰值，非整卡硬件峰值。
每个 seed 的概率、逐类指标、混淆矩阵与结果哈希位于对应 outputs/*/runs/DeiT-Tiny/seed*/。

## 下一阶段及预计耗时

```json
{
  "next_stage": "Swin-T",
  "available": false,
  "reason": "No full CUDA epoch measured for the next model. M4 timings are not converted by an assumed GPU multiplier."
}
```

如果下一模型尚无 CUDA epoch 实测，时间记为 unavailable。早停可能缩短，持续散热和其他负载可能延长。没有将 Mac 时间按未经验证的倍数换算。

## 当前状态

本阶段计算已结束。运行脚本记录进程退出后，可手动启动下一阶段：Swin-T。
