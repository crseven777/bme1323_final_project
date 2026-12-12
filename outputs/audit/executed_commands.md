# 实际执行的主要成功命令

以下均从父项目目录执行。需要联网、MPS 或完整系统监控的命令在获准的沙箱外执行；其余审计和结果检查可在受限进程执行。最初失败尝试另见 execution_notes.md 与 failures.jsonl。

```bash
conda create --prefix '/Users/wll/Desktop/school/医学统计/final project/dermamnist_benchmark/.conda' python=3.12 pip -y --no-default-packages
dermamnist_benchmark/.conda/bin/python -m pip install torch==2.9.1 torchvision==0.24.1 timm==1.0.22 medmnist==3.0.2 numpy==2.2.6 scipy==1.15.3 scikit-learn==1.7.2 pandas==2.3.3 matplotlib==3.10.7 pillow==12.0.0 pyyaml==6.0.3 psutil==7.1.3 joblib==1.5.2 pytest==8.4.2
git clone --depth 1 https://github.com/kakumarabhishek/Corrected-Skin-Image-Datasets.git dermamnist_benchmark/data/metadata/Corrected-Skin-Image-Datasets
dermamnist_benchmark/.conda/bin/python -c 'from dermamnist_benchmark.src.environment import diagnose; diagnose("sandbox")'
dermamnist_benchmark/.conda/bin/python -c 'from dermamnist_benchmark.src.environment import diagnose; diagnose("unsandboxed")'
dermamnist_benchmark/.conda/bin/python -c 'import time,json; from pathlib import Path; from medmnist import DermaMNIST; t=time.perf_counter(); DermaMNIST(root="dermamnist_benchmark/data",size=224,split="train",download=True); Path("dermamnist_benchmark/outputs/audit/download_timing.json").write_text(json.dumps({"download_and_initial_load_seconds":time.perf_counter()-t}))'
dermamnist_benchmark/.conda/bin/python dermamnist_benchmark/run_pilot.py prefetch
dermamnist_benchmark/.conda/bin/python dermamnist_benchmark/run_pilot.py audit
dermamnist_benchmark/.conda/bin/python dermamnist_benchmark/run_pilot.py pca
dermamnist_benchmark/.conda/bin/python dermamnist_benchmark/run_pilot.py smoke
dermamnist_benchmark/.conda/bin/python dermamnist_benchmark/run_pilot.py train
dermamnist_benchmark/.conda/bin/python dermamnist_benchmark/run_pilot.py check
dermamnist_benchmark/.conda/bin/python dermamnist_benchmark/run_pilot.py report
git -C dermamnist_benchmark/data/metadata/Corrected-Skin-Image-Datasets sparse-checkout set DermaMNIST/DermaMNIST_Analysis DermaMNIST/HAM10000_DuplicateConfirmation/AnalysesOutputFiles
```

`train` 在同一进程内依次完成 ResNet18、DeiT-Tiny、Swin-T，均为两个头部 epochs 加三个全层微调 epochs。没有同时训练多个模型，也没有 test 评价入口。下载的公开仓库最后缩减为所需 DermaMNIST 审计路径；未使用其余数据集或历史训练结果。
