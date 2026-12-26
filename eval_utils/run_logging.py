"""Keep a compact console while retaining full runtime diagnostics per run."""
import atexit
from datetime import datetime
import os
from pathlib import Path
import sys
import threading


_STAGES = {
    "======Load Data======": "加载数据",
    "======Training (Unified Qwen)======": "训练 / 加载检查点",
    "======Build Learned Fault Condition Bank z From Real Fused States x======": "构建故障条件",
    "======Build Qwen Decision Bank From Fused States x======": "生成文本和日志条件",
    "======Generate Time-Series Samples======": "生成时序样本",
    "======Text Generation Eval======": "评估文本",
    "======Diff Eval======": "评估时序与分布",
    "======Matched Time-Series Length Eval======": "同步统一长度实验的 VDS、FDDS、DS 和 PS",
    "======Binary Downstream Diagnosis======": "评估下游二分类",
    "======Downstream Forecast======": "评估吞吐量预测与生成数据增强效果",
    "======Downstream Scene Diagnosis======": "评估场景级故障识别与生成数据增强效果",
    "======统一场景级多模态诊断验证======": "评估下游诊断（多种子对照）",
    "======Finished======": "运行完成",
}


def compact_runtime_line(line):
    stripped = line.strip()
    if stripped in _STAGES:
        return "[运行] " + _STAGES[stripped]
    if stripped.startswith("[DATA QUALITY]"):
        return None
    if stripped.startswith(("[Training]", "[TRAIN]", "[RESULTS]", "[VALIDATION]", "[VALIDATION-DIAGNOSIS]", "[FACT-CALIBRATION]", "[DIAGNOSIS] completed", "[QWEN-UNIFIED] load only:", "[QWEN-UNIFIED] resumed", "[QWEN-UNIFIED] warm start:",
                            "[QWEN-UNIFIED] checkpoint step=", "[QWEN-UNIFIED] step=",
                            "[QWEN-UNIFIED] checkpoint saved", "[QWEN-UNIFIED] final checkpoint")):
        return stripped
    if stripped.startswith("[") and any(word in stripped.lower() for word in (
        "warn", "error", "failed", "skipped", "unavailable", "pending", "mismatch",
    )):
        return stripped
    return None


class _RuntimeStream:
    def __init__(self, owner, original, stderr=False):
        self.owner, self.original, self.stderr = owner, original, stderr
        self.pending = ""

    @property
    def encoding(self):
        return getattr(self.original, "encoding", "utf-8")

    def isatty(self):
        return False

    def fileno(self):
        return self.original.fileno()

    def write(self, value):
        with self.owner.lock:
            if self.owner.closed:
                return self.original.write(value)
            self.owner.handle.write(value)
            # Preserve stderr verbatim: warnings and fatal tracebacks must not
            # disappear just because normal progress output is compact.
            if self.stderr or self.owner.verbose:
                self.original.write(value)
            else:
                self.pending += value
                while "\n" in self.pending:
                    line, self.pending = self.pending.split("\n", 1)
                    compact = compact_runtime_line(line)
                    if compact is not None:
                        self.original.write(compact + "\n")
            return len(value)

    def flush(self):
        with self.owner.lock:
            if not self.owner.closed:
                self.owner.handle.flush()
            self.original.flush()


class RuntimeLog:
    def __init__(self, output_dir, verbose=False):
        self.verbose = verbose
        directory = Path(output_dir) / "logs"
        directory.mkdir(parents=True, exist_ok=True)
        self.path = directory / f"runtime_{datetime.now():%Y%m%d_%H%M%S}_{os.getpid()}.log"
        self.handle = self.path.open("w", encoding="utf-8", buffering=1)
        self.lock = threading.RLock()
        self.closed = False
        self.original_stdout, self.original_stderr = sys.stdout, sys.stderr
        self.stdout = _RuntimeStream(self, sys.stdout)
        self.stderr = _RuntimeStream(self, sys.stderr, stderr=True)
        sys.stdout, sys.stderr = self.stdout, self.stderr
        self.original_stdout.write(f"======系统运行日志======\n[日志] 完整运行信息: {self.path}\n")
        self.original_stdout.flush()
        atexit.register(self.close)

    def close(self):
        with self.lock:
            if self.closed:
                return
            if self.stdout.pending:
                compact = compact_runtime_line(self.stdout.pending)
                if compact is not None:
                    self.original_stdout.write(compact + "\n")
                self.stdout.pending = ""
            if sys.stdout is self.stdout:
                sys.stdout = self.original_stdout
            if sys.stderr is self.stderr:
                sys.stderr = self.original_stderr
            self.handle.flush()
            self.handle.close()
            self.closed = True
            self.original_stdout.flush()
            self.original_stderr.flush()
            atexit.unregister(self.close)
