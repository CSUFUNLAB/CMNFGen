# CMNFGen

**Consistent Multimodal Network Fault Data Generation via Dynamic Fault Condition Modeling**

CMNFGen 融合网络性能时序、运行事件文本和告警日志，学习同一故障的动态变化，并据此生成时序、故障描述和告警日志。

以下命令均在仓库根目录下用 Bash 执行。首次使用先完成环境安装和数据准备，再按实验目的选择入口。**从头做两项消融时，无需先运行主实验。**

| 实验目的 | 入口 | 主要结果 |
|---|---|---|
| 评估输入模态部分缺失或完全缺失的影响 | [跨模态掩码消融](#3-跨模态掩码消融) | 不同掩码下的生成误差和四张图 |
| 评估三个模块各自的贡献 | [模块消融](#4-模块消融) | Full 和六个变体的 MSE、MAE |
| 生成三种模态并评估 | [主实验](#5-主实验) | 时序、文本、日志指标及下游诊断 |
| 比较正常配对与打乱配对 | [跨模态一致性](#6-跨模态一致性可选) | 三对模态在五个训练步数下的一致性 |

## 1. 安装环境

正式实验使用 Linux x86_64、Conda 和支持 BF16 的 NVIDIA GPU。先用 `nvidia-smi` 确认驱动可用并兼容 CUDA 12.8。项目的 [Environment.yml](Environment.yml) 已指定 Python 3.12.3、PyTorch 2.8.0+cu128、Transformers 4.46.3、PEFT 0.13.2 及其余依赖，环境名为 `YX`。

```bash
nvidia-smi
conda env create -f Environment.yml
conda activate YX
python -m pip check
python -c "import torch; print('PyTorch', torch.__version__, 'CUDA', torch.version.cuda); assert torch.cuda.is_available(), 'CUDA unavailable'; print(torch.cuda.get_device_name(0), 'BF16', torch.cuda.is_bf16_supported())"
mkdir -p results
set -o pipefail
```

如果已有 `YX`，跳过创建步骤。需要补齐依赖时运行 `conda env update -n YX -f Environment.yml`。重新打开终端后，先执行 `conda activate YX`。

## 2. 准备模型和数据

### Qwen

脚本从本地加载 [Qwen2.5-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct)。已有完整模型目录时可跳过下载。

```bash
hf download Qwen/Qwen2.5-3B-Instruct --local-dir ./Qwen2.5-3B-Instruct
```

### WITNESS

将 WITNESS 的原始场景数据放在 `dataset/data/`，保留场景、节点和文件名的层级，以及同目录下的告警、运行记录和流量统计。下方仅展示一个节点的部分文件。

```text
.
├── Environment.yml
├── Qwen2.5-3B-Instruct/
│   ├── config.json
│   ├── tokenizer.json
│   ├── model.safetensors.index.json
│   └── model-*.safetensors
├── dataset/data/
│   └── data_fault_AppCrash_node_11_index_0/
│       └── node_11/
│           ├── 3_11_1.json
│           ├── warning.json
│           ├── node_info.json
│           └── node_11.pcap_Flow.csv
└── configs/witness_cohort.json
```

**数据版本需匹配。** [WITNESS 官方仓库](https://github.com/CSUFUNLAB/WITNESS)列出的 `dataset/h2h/` 下的预处理 PKL、NPY 文件无法直接替代这里的原始场景文件。复现固定划分需要取得与 [数据清单](configs/witness_cohort.json) 一致的原始数据。Git 仓库不包含数据、Qwen 权重或 `OUTPUT/` 中的本地实验文件。

```bash
# 只校验原始文件，不写入缓存
python scripts/prepare_witness.py --check

# 首次运行时生成固定划分、词表和预处理缓存
python scripts/prepare_witness.py
```

校验通过后应显示 1,000 个源文件，训练、验证、测试分别为 71、23、24 个场景。窗口长度为 8。第二条命令在 `OUTPUT/Experimental results/scene_event_repair/` 下生成 `resume_lock_profile.json` 和 `samples/preprocess_cache/`。消融脚本直接读取这两项。若校验失败，请先核对原始文件版本和目录层级。

## 3. 跨模态掩码消融

### 从头训练 Full 并评估四个训练阶段

```bash
python -u scripts/run_shared_full_masking.py \
  --output "OUTPUT/Experimental results/paper_experiments/shared_full_masking" \
  2>&1 | tee results/masking.txt
```

脚本在 GPU 上先训练 5,000 步，再训练 100 步，在第 1,250、2,500、3,750、5,100 步分别评估全部 1,564 个测试窗口。每个检查点使用同一组 16 种输入条件，每种重复采样 3 次。

| 输入条件 | 掩码比例 | 条件数 |
|---|---|---:|
| 三种模态均保留，共用基线 | 0% | 1 |
| 分别掩码时序、文本或日志 | 5%、10%、15%、20% | 12 |
| 分别完全移除时序、文本或日志 | 100% | 3 |

前三张图分别展示单一模态的部分掩码。第四张图比较每次完全移除一种模态后的结果，其余两种模态保留。

结果在 `OUTPUT/Experimental results/paper_experiments/shared_full_masking/`。查看 `metrics.csv` 获取各点的 MSE、MAE 和采样标准差，查看 `figures/` 获取四张 PNG。该脚本在内存中保留训练快照。只有最终无掩码 MSE 及其标准差与固定 Full 参考值通过校验，才会覆盖 `OUTPUT/Experimental results/masking/` 中的图。若 `publication_status.json` 显示 `baseline_mismatch`，本次实测结果仍保存在指定输出目录。

### 仅评估已有权重

已有匹配当前数据划分的 v5 联合模型时，可跳过训练。以下示例只评估主模型第 20,500 步的权重，使用 429 个不重叠测试窗口。

```bash
python -u scripts/run_modality_masking.py \
  --checkpoint "OUTPUT/Experimental results/scene_event_repair/checkpoints/unified_model_0020500.pt" \
  --split test --eval-samples 429 --repeats 3 --device cuda \
  --output-dir "OUTPUT/Experimental results/paper_experiments/modality_masking" \
  2>&1 | tee results/masking_checkpoint.txt
```

结果见指定目录下的 `results.csv` 和 `results.json`。命令末尾在 `2>&1` 前加上 `--dry-run` 可只检查路径和实验配置。两个掩码入口的训练步数和测试窗口范围不同，报告时应分别注明。

## 4. 模块消融

以下命令依次训练 Full、三个移除单模块的变体和三个移除双模块的变体。每组使用相同的训练预算、数据划分和随机种子。

```bash
python -u scripts/run_experiments.py ablation \
  --device cuda --seeds 123 --steps 5000 \
  --batch-size 8 --microbatch 8 --eval-batch-size 8 \
  --eval-partition test --eval-samples 0 --repeats 3 \
  --repair --numeric-scale-weight 3 --reconstruction-weight 0.1 \
  --output-dir "OUTPUT/Experimental results/paper_experiments/modules_5000" \
  2>&1 | tee results/module_ablation.txt
```

| 论文模块 | 脚本中的名称 | 单模块消融参数 |
|---|---|---|
| FFMC，多模态故障表征 | FFMF | `wo_ffmf` |
| DPMR，动态故障传播建模 | RFSM | `wo_rfsm` |
| FCMG，故障条件驱动的一致性生成 | FCMG | `wo_fcmg` |

省略 `--variants` 时运行全部七组。只比较 Full 和移除 DPMR 的模型时，在上述命令中加入 `--variants full wo_rfsm`，并换用新的输出目录。`--eval-samples 0` 表示评估全部测试窗口。MSE 和 MAE 使用训练集统计量做 z-score 标准化，均为越低越好。标准差来自三次生成采样。

查看 `OUTPUT/Experimental results/paper_experiments/modules_5000/ablation/` 下的文件。

| 文件 | 内容 |
|---|---|
| `table3_results.txt`、`results.csv` | 各组 MSE 和 MAE 汇总 |
| `status.json` | 当前变体和完成进度 |
| `seed_123/<variant>/training.txt` | 单组训练日志 |
| `seed_123/<variant>/checkpoints/` | 单组检查点 |

这里的七组均训练 5,000 步。第 3 节的 Full 额外训练了 100 步，两者的末步结果不能直接视为同一基线。

## 5. 主实验

[主配置](configs/network_prefusion_config.py) 默认从 `Training_args.fact_readout_path` 和 `Training_args.trend_adapter_path` 加载与主模型匹配的两个校准权重。使用已有实验目录时保留这两个文件。若从新克隆的仓库开始训练且没有这些权重，先将这两个配置项设为 `None`，此时运行的是未加载这两项校准的模型。第 3 节从头训练和第 4 节的脚本会自动禁用这两项。

```bash
python -u run.py -d network_prefusion 2>&1 | tee ./results/1.txt
```

默认训练目标为 20,500 步。存在兼容检查点时自动续训，达到目标步数后进入生成和评估。结果汇总在 `results/1.txt` 和 `OUTPUT/Experimental results/scene_event_repair/evaluation_summary.txt`。

| 生成任务 | 指标 |
|---|---|
| 时序 | VDS、FDDS、DS、PS |
| 文本 | FA、CFA、NA |
| 告警日志 | BLEU-4、ROUGE-L、Event F1、TP/FP/FN |

主命令也执行跨模态一致性和场景级下游诊断。额外的 Context-FID 依赖与本仓库同级的 `Diffusion-TS-main/Models/ts2vec/`，上述生成指标和两项消融无需该目录。

## 6. 跨模态一致性（可选）

若要比较正常配对与打乱配对，使用下面的独立入口。它要求已有固定的源编码器权重 `OUTPUT/Experimental results/cross_modal_consistency/joint_training_20261113/checkpoints/unified_model_0021500.pt`。主实验的 20,500 步检查点不能直接替代该文件。

```bash
python -u scripts/train_cross_modal_joint.py \
  --out "OUTPUT/Experimental results/paper_experiments/cross_modal_joint" \
  2>&1 | tee results/cross_modal_joint.txt
```

脚本冻结源编码器和 Qwen，联合训练新的扩散解码器和预测头，在第 5,000、10,000、15,000、18,000、21,500 步评估时序–文本、时序–日志、文本–日志的一致性。验证集与测试集结果分别记录在输出目录的 `metrics.json` 中。
