"""Fixed-schema agreement of generated throughput observations, not fault causes."""

import argparse
from collections import Counter
import json
import os
import re

import numpy as np
from data_preprocessing.text_facts import FACT_FIELDS, structured_facts
from eval_utils.record_io import iter_json_records
from eval_utils.text_generation_eval import extract_claims


_NUMBER = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
_COMMON_FIELDS = FACT_FIELDS
# These are explicitly required in both outputs by LANGUAGE_PROMPT. Numeric
# statistics, fault names and intervals are not required in the log schema.
_REQUIRED_SHARED_FIELDS = ("trend", "burst", "interruption")
_PAIR_FIELDS = {
    "ts_text": _COMMON_FIELDS,
    "ts_log": _COMMON_FIELDS,
    "text_log": ("fault_type",) + _COMMON_FIELDS + ("interval",),
}
# Fixed by the existing output schemas, never by which claims a model emits.
_REQUIRED_FIELDS = {"ts_text": _COMMON_FIELDS, "ts_log": _REQUIRED_SHARED_FIELDS,
                    "text_log": _REQUIRED_SHARED_FIELDS}
_FAULT_NAMES = (
    "AppCrash", "AppSlowdown", "BeaconLoss", "BufferBloat", "HiddenNode",
    "NodeCrash", "PoorLinkQuality", "ProbeFailure", "QueueOverflow",
    "RateAdaptation", "TrafficOverload",
)
_FAULT_ALIASES = {
    "AppCrash": ("application crash", "app crash"),
    "AppSlowdown": ("application slowdown", "app slowdown"),
    "BeaconLoss": ("beacon loss",),
    "BufferBloat": ("buffer bloat",),
    "HiddenNode": ("hidden node",),
    "NodeCrash": ("node crash",),
    "PoorLinkQuality": ("poor link quality",),
    "ProbeFailure": ("probe failure",),
    "QueueOverflow": ("queue overflow",),
    "RateAdaptation": ("rate adaptation",),
    "TrafficOverload": ("traffic overload",),
}


def _number_field(value, names):
    for name in names:
        match = re.search(rf"\b{re.escape(name)}(?:\s*(?:=|:|is)\s*|\s+)({_NUMBER})\b", value, re.I)
        if match:
            return float(match.group(1))
    return None


def _fault_type(value):
    explicit = re.search(r"\b(?:fault_type|fault\s+type|type)\s*[=:]\s*([A-Za-z_]+)", value, re.I)
    if explicit:
        token = re.sub(r"[^a-z]", "", explicit.group(1).lower())
        for name in _FAULT_NAMES:
            if token == name.lower():
                return name
    words = re.sub(r"[^a-z0-9]+", " ", re.sub(r"(?<=[a-z])(?=[A-Z])", " ", value).lower())
    found = []
    for name in _FAULT_NAMES:
        canonical = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", name).lower()
        if any(re.search(rf"\b{re.escape(alias)}\b", words)
               for alias in (canonical,) + _FAULT_ALIASES[name]):
            found.append(name)
    return found[0] if len(found) == 1 else None


def _interval(value):
    match = re.search(r"\btime_window\s*[=:]\s*\[\s*(\d+)\s*,\s*(\d+)\s*[)\]]", value, re.I)
    if match:
        start, end = (int(v) for v in match.groups())
        return (start, end) if end > start else None
    start = _number_field(value, ("start_step",))
    end = _number_field(value, ("end_step",))
    if start is not None and end is not None and end > start:
        return (int(start), int(end))
    return None


def _claims(value):
    """Use the same unit-aware prose parser for every pair; reject contradictions."""
    value = str(value or "")
    result = {"fault_type": _fault_type(value), "interval": _interval(value)}
    claims, _ = extract_claims(value)
    explicit = set()
    for field in _COMMON_FIELDS:
        found = [c for c in claims if c['field'] == field]
        result[field] = None
        if found:
            explicit.add(field)
            values = {c['value'] for c in found}
            if len(values) == 1 and all(not c['uncertain'] and c['value'] is not None for c in found):
                result[field] = found[0]['value']
    for flag, numeric, threshold in (('burst', 'burst_count', 0), ('interruption', 'zero_ratio', .05)):
        if result[numeric] is not None:
            derived = result[numeric] > threshold
            if flag not in explicit:
                result[flag] = derived
            elif result[flag] != derived:
                result[flag] = None
    return result


def _ts_observations(window):
    arr = np.asarray(window, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 2 or arr.shape[1] < 1:
        raise ValueError("Each generated time series must have shape [time, channels] with time >= 2")
    if not np.isfinite(arr[:, 0]).all() or np.any(arr[:, 0] < 0):
        return {field: None for field in _COMMON_FIELDS}
    return structured_facts(arr)


def _agreement(field, left, right):
    if field == "interval":
        overlap = max(0, min(left[1], right[1]) - max(left[0], right[0]))
        union = max(left[1], right[1]) - min(left[0], right[0])
        return float(overlap / union) if union > 0 else 0.0
    if field.endswith('_bps'):
        # Symmetric pair comparison, with the existing text evaluator's 5%/1 bps
        # precision policy. This is stricter than the old 20% criterion.
        return float(abs(left - right) <= max(1.0, 0.05 * max(abs(left), abs(right))))
    if field == "zero_ratio":
        return float(abs(left - right) <= 0.05)
    return float(left == right)


def _compare(left, right, fields):
    compared = {}
    for field in fields:
        a, b = left.get(field), right.get(field)
        if a is not None and b is not None:
            compared[field] = _agreement(field, a, b)
    return compared


def _categorical_audit(references, predictions):
    """Expose majority-class agreement; missing predictions count as errors."""
    result = {}
    for field in _REQUIRED_SHARED_FIELDS:
        pairs = [(a[field], b.get(field)) for a, b in zip(references, predictions) if a.get(field) is not None]
        counts = Counter(a for a, _ in pairs)
        labels = set(counts) | {b for _, b in pairs if b is not None}
        recalls, f1s = [], []
        for label in labels:
            tp = sum(a == label and b == label for a, b in pairs)
            fp = sum(a != label and b == label for a, b in pairs)
            fn = sum(a == label and b != label for a, b in pairs)
            f1s.append(2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.)
            if counts[label]:
                recalls.append(tp / counts[label])
        row = dict(balanced_accuracy=float(np.mean(recalls)) if recalls else None,
                   macro_f1=float(np.mean(f1s)) if f1s else None,
                   reference_counts={str(k).lower(): v for k, v in counts.items()})
        if field != 'trend':
            tp = sum(a is True and b is True for a, b in pairs)
            predicted = sum(b is True for _, b in pairs)
            row.update(positive_support=counts[True], positive_predictions=predicted,
                       positive_recall=tp / counts[True] if counts[True] else None,
                       positive_precision=tp / predicted if predicted else None)
        result[field] = row
    return result


def text_log_lexical_overlap(text, log):
    """Symmetric word-multiset F1, not a factuality or semantic-quality score.

    Ignore case, punctuation and numbers so numeric correctness remains the
    job of the factual metric. Format/vocabulary differences can lower this
    auxiliary score even when all expressed facts are correct.
    """
    left = Counter(re.findall(r'[a-z]+', re.sub(_NUMBER, ' ', str(text or '').casefold())))
    right = Counter(re.findall(r'[a-z]+', re.sub(_NUMBER, ' ', str(log or '').casefold())))
    denominator = sum(left.values()) + sum(right.values())
    return 2. * sum((left & right).values()) / denominator if denominator and left and right else 0.


def evaluate_fault_consistency(windows, text_records, log_records, source_windows=None, *, text_log_numeric=False):
    """Fixed required fields; missing, ambiguous and fallback claims earn zero.

    Scores compare generated observations. The separately reported
    source_supported_agreement also checks both outputs against measured source TS.
    Plans, conditions, source prose and fault labels never serve as predictions.
    """
    if np.ndim(windows) != 3 or np.shape(windows)[1] < 2 or np.shape(windows)[2] < 1:
        raise ValueError("windows must have shape [samples, time >= 2, channels]")
    n = len(windows)
    required_fields = dict(_REQUIRED_FIELDS)
    if text_log_numeric:
        required_fields.update(ts_log=_COMMON_FIELDS, text_log=_COMMON_FIELDS)
    if len(text_records) != n or len(log_records) != n:
        raise ValueError("Generated TS, text and log counts differ")
    if source_windows is not None and np.shape(source_windows) != np.shape(windows):
        raise ValueError("Original source windows must align with generated windows")
    observations = {"ts": [], "text": [], "log": []}
    available = {"ts": [], "text": [], "log": []}
    cache = {}
    for i, (window, text, log) in enumerate(zip(windows, text_records, log_records)):
        if int(text.get("sample_id", -1)) != i or int(log.get("sample_id", -1)) != i:
            raise ValueError(f"TS/text/log sample_id mismatch at index {i}")
        for key in ('window_id', 'source_file'):
            if key in text and key in log and text[key] != log[key]:
                raise ValueError(f"TS/text/log {key} mismatch at index {i}")
        ts = _ts_observations(window)
        observations["ts"].append(ts)
        available["ts"].append(all(ts[f] is not None for f in _COMMON_FIELDS))
        for name, record in (("text", text), ("log", log)):
            value = str(record.get(name, "") or "").strip()
            valid = bool(value) and not str(record.get(name + "_source", "")).startswith("fallback")
            if valid and value not in cache:
                cache[value] = _claims(value)
            observations[name].append(cache[value] if valid else {})
            available[name].append(valid)
    source = [_ts_observations(w) for w in source_windows] if source_windows is not None else None
    totals = {name: {"scores": [], "grounded": [], "available": 0, "present": 0,
                     "per_field": {f: [] for f in fields}}
              for name, fields in _PAIR_FIELDS.items()}
    shared_scores, source_predictions = [], []
    source_fields = {f: [] for f in required_fields['text_log']}
    details = []
    for i in range(n):
        row = {"sample_id": i, "pairs": {}}
        for name, fields in _PAIR_FIELDS.items():
            a, b = name.split("_")
            left, right = observations[a][i], observations[b][i]
            scores = _compare(left, right, fields)
            required = required_fields[name]
            valid = available[a][i] and available[b][i]
            conflict = name == "text_log" and scores.get("fault_type") == 0.
            fixed = {f: scores.get(f, 0.) if valid and not conflict else 0. for f in required}
            score = float(np.mean(list(fixed.values())))
            bucket = totals[name]
            bucket["scores"].append(score)
            bucket["available"] += int(valid)
            bucket["present"] += sum(f in scores for f in required)
            for field, value in scores.items():
                bucket["per_field"][field].append(value)
            pair = {"agreement": score, "fields": scores, "required_field_scores": fixed}
            if source is not None:
                truth = source[i]
                grounded = {f: fixed[f] * (
                    _agreement(f, left[f], truth[f]) * _agreement(f, right[f], truth[f])
                    if left.get(f) is not None and right.get(f) is not None and truth[f] is not None else 0.)
                    for f in required}
                pair["source_supported_agreement"] = float(np.mean(list(grounded.values())))
                bucket["grounded"].append(pair["source_supported_agreement"])
            if name == "text_log":
                shared = [scores[f] for f in required if f in scores]
                if shared:
                    shared_scores.append(0. if conflict else float(np.mean(shared)))
                if source is not None:
                    for f, value in grounded.items():
                        source_fields[f].append(value)
                    source_predictions.append({f: left.get(f) if valid and not conflict
                                               and left.get(f) == right.get(f) else None for f in required})
            row["pairs"][name] = pair
        details.append(row)
    pairs = {}
    for name, bucket in totals.items():
        a, b = name.split("_")
        required = required_fields[name]
        coverage = bucket["present"] / (n * len(required)) if n else 0.
        pairs[name] = {
            "agreement": float(np.mean(bucket["scores"])) if n else None,
            "source_supported_agreement": float(np.mean(bucket["grounded"])) if bucket["grounded"] else None,
            "evaluated_samples": bucket["available"],
            "sample_coverage": bucket["available"] / n if n else 0.,
            "field_coverage": coverage,
            "required_field_coverage": coverage,
            "required_fields": list(required),
            "field_agreement": {
                f: {"agreement": sum(values) / n if n and (values or f in required) else None, "count": len(values),
                    "conditional_agreement": float(np.mean(values)) if values else None}
                for f, values in bucket["per_field"].items()
            },
            "categorical_audit": _categorical_audit(observations[a], observations[b]),
        }
    pairs["text_log"].update({
        "shared_claim_agreement": float(np.mean(shared_scores)) if shared_scores else None,
        "source_evaluated_samples": sum(all(s[f] is not None for f in required_fields['text_log'])
                                        for s in source) if source is not None else 0,
        "source_field_agreement": {f: {"agreement": float(np.mean(v)) if v else None, "count": len(v)}
                                   for f, v in source_fields.items()},
        "source_categorical_audit": _categorical_audit(source, source_predictions) if source is not None else {},
    })
    return {
        "method": ("fixed_schema_observable_consistency_v5_all_pairs_numeric"
                   if text_log_numeric else "fixed_schema_observable_consistency_v3"),
        "num_samples": n,
        "invalid_ts_samples": n - sum(available["ts"]),
        "invalid_source_samples": sum(any(s[f] is None for f in _REQUIRED_SHARED_FIELDS)
                                      for s in source) if source is not None else None,
        "pairs": pairs,
        "protocol": {
            "scope": "observable throughput attributes; not fault causes or warning-event correctness",
            "required_fields": {k: list(v) for k, v in required_fields.items()},
            "bps_relative_tolerance": .05, "bps_absolute_tolerance": 1.,
            "zero_ratio_absolute_tolerance": .05, "burst_count_tolerance": 0,
            "missing_policy": "Missing, ambiguous, invalid or fallback required claims score zero; denominator includes every sample.",
            "main_scores": {"ts_text": "agreement", "ts_log": "agreement",
                            "text_log": "agreement" if text_log_numeric else "source_supported_agreement"},
            "categorical_audit": "Balanced accuracy averages recalls over observed reference classes; Macro-F1 includes predicted classes. Missing predictions are errors.",
        },
        "limitations": [
            "These scores assess observable throughput attributes, not eleven-way fault diagnosis.",
            "Warning codes, levels, scope, node identity and fault onset are outside this metric.",
            "Text/log can share a predicted plan; their agreement alone does not establish correctness.",
            "Source-supported agreement measures conditional source fidelity as well as output agreement.",
            "Rare-event support and balanced categorical results must accompany the overall agreement.",
            "Repeated views of one source are not independent scenes; training-conditioned scores are not held-out generalization.",
        ],
    }, details


def evaluate_consistency_controls(windows, texts, logs, source_windows=None, seeds=(123, 321, 987, 2026, 2027), *, text_log_numeric=False):
    """Deterministic negative controls; never tune or correct model outputs."""
    groups = {}
    for i, record in enumerate(texts):
        key = (record.get('source_file', ''), record.get('window_id', i))
        groups.setdefault(key, []).append(i)
    result = dict(seeds=list(seeds), num_source_windows=len(groups),
                  grouping='source_file + window_id; sample_id if provenance unavailable',
                  uses_source_answers_for_generation=False)
    if len(groups) < 2 or max(map(len, groups.values()), default=0) * 2 > len(texts):
        result['shuffle_status'] = 'unavailable: cannot derange all source groups'
        return result
    scores = {'log_only_shuffled': [], 'language_pair_shuffled': []}
    for seed in seeds:
        rng = np.random.default_rng(seed)
        blocks = list(groups.values())
        order = np.concatenate([rng.permutation(blocks[j]) for j in rng.permutation(len(blocks))])
        shift = int(rng.integers(max(map(len, blocks)), len(order) - max(map(len, blocks)) + 1))
        permutation = dict(zip(order.tolist(), np.roll(order, shift).tolist()))
        for mode in scores:
            # Provenance follows its original slot here only to exercise an
            # intentionally wrong pairing; raw generated strings are shuffled.
            altered_logs = [dict(v, log=logs[permutation[i]].get('log', ''),
                                 log_source=logs[permutation[i]].get('log_source', '')) for i, v in enumerate(logs)]
            altered_texts = ([dict(v, text=texts[permutation[i]].get('text', ''),
                                  text_source=texts[permutation[i]].get('text_source', '')) for i, v in enumerate(texts)]
                             if mode == 'language_pair_shuffled' else texts)
            summary, _ = evaluate_fault_consistency(windows, altered_texts, altered_logs, source_windows,
                                                    text_log_numeric=text_log_numeric)
            scores[mode].append({k: (v['agreement'] if text_log_numeric or k != 'text_log'
                                     else v['source_supported_agreement'])
                                for k, v in summary['pairs'].items()})
    result['shuffle_status'] = 'complete; every shuffled record comes from a different source window'
    for mode, runs in scores.items():
        result[mode] = {'runs': runs, 'mean': {k: float(np.mean([v[k] for v in runs]))
                                             if runs[0][k] is not None else None for k in runs[0]}}
    return result


def evaluate_files(ts_path, text_path, log_path, output_path=None, source_ts_path=None, *, text_log_numeric=False):
    if source_ts_path is not None and os.path.samefile(ts_path, source_ts_path):
        raise ValueError('Original source windows cannot be the generated TS file')
    texts = list(iter_json_records(text_path))
    logs = list(iter_json_records(log_path))
    windows = np.load(ts_path, mmap_mode="r", allow_pickle=False)
    source = np.load(source_ts_path, mmap_mode="r", allow_pickle=False) if source_ts_path else None
    summary, details = evaluate_fault_consistency(windows, texts, logs, source_windows=source,
                                                 text_log_numeric=text_log_numeric)
    summary['evaluation_split'] = 'train_conditions' if 'generated_train_conditions' in str(text_path) else 'unspecified'
    summary['negative_controls'] = evaluate_consistency_controls(windows, texts, logs, source,
                                                                 text_log_numeric=text_log_numeric)
    if output_path:
        with open(output_path, "w", encoding="utf-8") as handle:
            json.dump({"summary": summary, "samples": details}, handle, ensure_ascii=False, indent=2)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ts", required=True)
    parser.add_argument("--text", required=True)
    parser.add_argument("--log", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--source-ts", help="Aligned original windows, never generated TS or predicted facts")
    args = parser.parse_args()
    result = evaluate_files(args.ts, args.text, args.log, args.out, args.source_ts)
    print(json.dumps(result, ensure_ascii=False, indent=2))
