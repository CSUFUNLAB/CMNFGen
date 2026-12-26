## 1. Environment Setup

nvidia-smi

conda env create -f Environment.yml

conda activate $name$

## 2. Preparing Models and Data
The script loads [Qwen2.5-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct) from a local directory. If you already have the complete model directory, you can skip the download step.
```bash
hf download Qwen/Qwen2.5-3B-Instruct --local-dir ./Qwen2.5-3B-Instruct
```

### Dataset
Data is sourced from https://github.com/CSUFUNLAB/WITNESS. Place the data in `dataset/data/`, maintaining the original hierarchy of scenarios, nodes, and filenames, along with the associated alerts, execution logs, and traffic statistics found in the same directories. A partial list of files for a single node is shown below:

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

## 5. Main Experiment
```bash
python -u run.py -d network_prefusion 2>&1 | tee ./results/1.txt
```
The default training target is 20,500 steps. If a compatible checkpoint exists, training will automatically resume; once the target step count is reached, the process proceeds to generation and evaluation. Results are summarized in `results/1.txt` and `OUTPUT/Experimental results/scene_event_repair/evaluation_summary.txt`. | Generation Task | Metrics |
|---|---|
| Time Series | VDS, FDDS, DS, PS |
| Text | FA, CFA, NA |
| Alert Logs | BLEU-4, ROUGE-L, Event F1, TP/FP/FN |
