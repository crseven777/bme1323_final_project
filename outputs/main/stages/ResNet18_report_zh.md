# ResNet18 阶段结果

## 本阶段

状态：completed。只执行本模型的请求种子；后续模型没有启动。

## 真实验证结果（病灶级）

| seed | epochs | best_epoch | macro_f1 | accuracy | balanced_accuracy | macro_ovr_auc |
|---|---|---|---|---|---|---|
| 0 | 19 | 14 | 0.71637 | 0.85063 | 0.71085 | 0.97952 |
| 1 | 16 | 11 | 0.73128 | 0.87579 | 0.74707 | 0.97838 |
| 2 | 22 | 17 | 0.72317 | 0.86950 | 0.73060 | 0.98120 |
| mean | unavailable | unavailable | 0.72361 | 0.86530 | 0.72951 | 0.97970 |
| SD (ddof=1) | unavailable | unavailable | 0.00746 | 0.01309 | 0.01814 | 0.00142 |

## 实际成本

| seed | device_name | training_wall_s | load_pretrained_s | final_restore_validation_s | microbatch | gradient_accumulation | peak_sampled_rss_bytes | peak_sampled_swap_used_bytes | cuda_peak_allocated_bytes | cuda_peak_reserved_bytes |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | NVIDIA GeForce RTX 4060 Laptop GPU | 761.40250 | 0.23339 | 1.28387 | 16 | 2 | 3110809600 | 0 | 638388736 | 786432000 |
| 1 | NVIDIA GeForce RTX 4060 Laptop GPU | 707.19377 | 0.19575 | 1.50412 | 16 | 2 | 3111944192 | 0 | 638388736 | 786432000 |
| 2 | NVIDIA GeForce RTX 4060 Laptop GPU | 890.77209 | 0.23478 | 1.33407 | 16 | 2 | 3112046592 | 0 | 638388736 | 786432000 |

秒与字节为原始单位。累计训练墙钟不含中断等待和下载；验证和 checkpoint 写入包含在训练墙钟内，最终重载复核单列。内存为采样或 CUDA allocator 峰值，非整卡硬件峰值。
每个 seed 的概率、逐类指标、混淆矩阵与结果哈希位于对应 outputs/*/runs/ResNet18/seed*/。

## 下一阶段及预计耗时

```json
{
  "next_stage": "DeiT-Tiny",
  "available": false,
  "reason": "No full CUDA epoch measured for the next model. M4 timings are not converted by an assumed GPU multiplier."
}
```

如果下一模型尚无 CUDA epoch 实测，时间记为 unavailable。早停可能缩短，持续散热和其他负载可能延长。没有将 Mac 时间按未经验证的倍数换算。

## 当前状态

本阶段计算已结束。运行脚本记录进程退出后，可手动启动下一阶段：DeiT-Tiny。
