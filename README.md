# DermaMNIST benchmark: Pilot and staged formal experiment

Benchmarking Transformer-Based Models for Dermatological Disease Classification — BME1323.

Pilot scripts reside in `run_pilot.py`. Full CUDA training and explicitly authorized test evaluation are implemented in `run_main.py`; see [UBUNTU_RUNBOOK_zh.md](UBUNTU_RUNBOOK_zh.md). Completed stages are recorded in `outputs/main/stage_status.json`. Formal PCA has completed on Mac CPU; the CUDA training stages await execution on Ubuntu.

## Mac development environment

An independent native arm64 Conda Python 3.12 environment is installed at `.conda`; system Python is unchanged.

From the **parent project directory**, activate it with:

```bash
conda activate "$PWD/dermamnist_benchmark/.conda"
cd dermamnist_benchmark
python -m pip check
python run_pilot.py environment --tag terminal
```

To recreate from inside `dermamnist_benchmark`:

```bash
conda create --prefix "$PWD/.conda" python=3.12 pip -y
conda activate "$PWD/.conda"
python -m pip install -r requirements-lock.txt
```

`outputs/audit/conda-explicit.txt` locks Conda packages; `requirements-lock.txt` locks the complete pip environment. Use the same arm64 architecture. MPS may be inaccessible inside an application sandbox even when accessible in a normal terminal. Full deep training fails explicitly when MPS is unavailable; `--cpu-smoke` permits only bounded smoke steps.

`configs/pretrained_revisions.json` pins the exact Hugging Face snapshots actually downloaded for this run. Their SHA256 values are recorded in `outputs/audit/pretrained_weights.json`; later reruns do not follow a changing `main` revision.

## Exact run sequence

Run in the activated environment from this directory, one model at a time:

```bash
python -c 'from medmnist import DermaMNIST; DermaMNIST(root="data", size=224, split="train", download=True)'
git clone --filter=blob:none --sparse https://github.com/kakumarabhishek/Corrected-Skin-Image-Datasets.git data/metadata/Corrected-Skin-Image-Datasets
git -C data/metadata/Corrected-Skin-Image-Datasets sparse-checkout set DermaMNIST/DermaMNIST_Analysis DermaMNIST/HAM10000_DuplicateConfirmation/AnalysesOutputFiles
git -C data/metadata/Corrected-Skin-Image-Datasets checkout ac655ac5a5b93264c57d69d6d520778d915bfc89
python run_pilot.py prefetch
python run_pilot.py audit
python run_pilot.py pca
python run_pilot.py smoke
python run_pilot.py train --model ResNet18
python run_pilot.py train --model DeiT-Tiny
python run_pilot.py train --model Swin-T
python run_pilot.py check
python run_pilot.py report
```

Skip clone/download when already present. Audit uses the repository's official-28-MD5 reference only to check the explicit split/index mapping against 224 image content; it never uses upscaled 28 images for training. Test arrays are read only for integrity, content correspondence and grouping; no test model predictions or performance are computed. Group conflicts, if any, are excluded before sampling. The predeclared split priority is train > validation > test.

`audit` refuses to overwrite a different fixed manifest. Model commands verify manifest SHA256. If mapping verification fails conservatively, all methods use the same official image-stratified exploratory manifests and formal independent evaluation remains blocked. Never treat exact-pixel deduplication as resolving lesion leakage.

Training resumes from each `*_last.pt`, retaining optimizer, RNG, loader-generator and selected-best state. It checks configuration and manifest identity. Smoke uses independent model initialization; its updates do not enter the five-epoch result. `*_best.pt` is reloaded for validation predictions. If a real OOM occurs, retain `outputs/audit/failures.jsonl`, reduce microbatch using `--microbatch`, and restart that model from pretrained weights with the old checkpoints moved to a separate failure directory. Do not mix configurations in the result table. Effective batch is preserved by accumulation. No frozen-feature substitute is implemented.

## Outputs

- `outputs/audit/`: environment comparison, source hashes, data counts, content/index verification, group overlaps, split movements, checks and failures.
- `outputs/pilot/`: fixed manifests and their hashes, all PCA candidates, epoch history, runtime/memory samples, image probabilities, grouped probabilities when reliable, metrics, five figures, Chinese report and English Proposal summary.
- `checkpoints/pilot/`: PCA pipeline, smoke checkpoints, best and resumable last deep checkpoints.

Full parameter counts are measured after replacing each head with seven classes. PCA numerical storage counts are not directly comparable to neural trainable-parameter counts. Balanced accuracy equals macro recall. Validation is reused for model/checkpoint selection; these are pilot results, without final-test or confirmatory superiority claims.

## Staged formal experiment

The user requires one model stage per instruction. After a completed stage, return results and the next-model time estimate, exit, and wait for explicit user input. Do not start another model, a background queue, a scheduled job, or test evaluation.

`configs/main.yaml` and `outputs/main/protocol_lock.json` lock the formal protocol, source hashes, pinned weights and full cleaned manifests. The full training set contains 8,055 images / 5,667 corrected lesion groups; it is separate from the 20% Pilot training sample. Validation is unchanged. The locked test manifest is metadata only until the separately authorized final evaluation stage.

Stage 1 is implemented and completed: **PCA + multinomial logistic regression**, seed 0, nine candidates. From the parent project directory, the exact training command was:

```bash
dermamnist_benchmark/.conda/bin/python dermamnist_benchmark/run_main.py --model PCA_LogReg --seed 0 --environment-tag unsandboxed
```

Use a process with access to MPS/system diagnostics for the preflight and complete memory/swap measurements. This PCA model itself uses CPU. `--environment-only --environment-tag sandbox` saves a separate restricted-process comparison. The command has no default model and no all-model mode. All CUDA main, robustness, test, statistics and reporting stages are now implemented; see UBUNTU_RUNBOOK_zh.md. The Pilot five-epoch trainer is not a substitute for the formal protocol.

The formal deep protocol is already fixed: three seeds, two head epochs, up to twenty full-parameter epochs with a per-finetuning-epoch cosine schedule, patience five counted only in finetuning, and checkpoint selection across both stages. No deep formal model has been started at stage 1.

PCA search resumes from validated completed candidates in `checkpoints/main/PCA_LogReg_last.joblib`; an interrupted single LBFGS fit restarts that candidate. The best complete pipeline is `PCA_LogReg_best.joblib`. Identity and source hashes are checked before reuse; completed stages verify their saved artifacts and do not refit. Original Pilot files are retained unchanged.

Read `outputs/main/PCA_LogReg_report_zh.md` for validation results, numerical checks, costs and the next-model estimate. `outputs/main/stage_status.json` records completed/awaiting-user stages; `stage1_checks.json` independently checks the saved probabilities, grid tie-break, manifests, restoration state, unchanged Pilot artifacts and process exit. No test predictions are generated by the stage-1 command.

```bash
dermamnist_benchmark/.conda/bin/python dermamnist_benchmark/verify_main_stage.py
dermamnist_benchmark/.conda/bin/python -c 'from dermamnist_benchmark.src.main_stage_report import report; report()'
```

## Ubuntu RTX 4060 execution

All formal code is implemented on the Mac; actual CUDA validation and training must run on the Ubuntu GPU computer. Start with [UBUNTU_RUNBOOK_zh.md](UBUNTU_RUNBOOK_zh.md). `scripts/run_stage.sh` runs exactly one model stage, checks its child process exit and returns. There is no automatic next-model queue.

Use `transfer.py build --with-data --with-weights` to create a portable bundle without the Mac Conda environment, unrelated repository objects or redundant extracted image caches. The included formal PCA remains the original Mac CPU fit. Ubuntu dependencies and diagnostics are stored separately; the historical protocol, PCA checkpoint and Pilot results are preserved.
