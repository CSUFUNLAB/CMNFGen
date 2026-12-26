"""CPU-only, versioned observation schema; measured attributes, not fault causes."""
import json
import re
import numpy as np
from data_preprocessing.network_io import NetworkInputReader

FACT_SCHEMA = "throughput_facts_v1"
SCENE_FACT_SCHEMA = "throughput_and_scene_events_v2"
NUMERIC_FIELDS = ("mean_bps", "std_bps", "min_bps", "max_bps", "zero_ratio", "burst_count")
FACT_FIELDS = ("trend", "burst", "interruption") + NUMERIC_FIELDS
RUNTIME_FIELDS = ('failure_ratio', 'lost_percent', 'jitter_ms', 'retransmits')
SCENE_ERRORS = ('unable to connect', 'connection refused', 'timed out', 'connection reset',
                'server terminated', 'client terminated', 'broken pipe', 'network is unreachable', 'no route to host')


def scene_event_facts(values, schema):
    """Positive observed events only; absent events do not inflate scores."""
    return {'scene:' + field[6:]: True for field, value in zip(schema['fields'], values)
            if field.startswith(('tfidf:code_level:', 'tfidf:error_rate:')) and value is not None and value > 0}


def scene_event_references(dataset):
    return {i: scene_event_facts(values, dataset.diagnostic_schema)
            for i, values in enumerate(dataset.all_diagnostic_raw)}


def extract_scene_event_claims(text):
    """Recognize explicitly scoped event clauses; retain unknown prose for scoring."""
    claims = []
    pattern = r'(Scene warnings|Scene measurement errors)\s*\(scope=scene_record\):\s*([^\.\n]*)(?:\.|$)'
    def parse(match):
        body = match[2].strip()
        if body.lower() == 'none observed':
            return ''
        found = []
        for part in body.split(';'):
            part = part.strip()
            if match[1].lower() == 'scene warnings':
                warning = re.fullmatch(r'code=([^\s;]+)\s+level=([^\s;]+)', part)
                if not warning:
                    return match[0]
                found.append('scene:code_level:' + warning[1] + ':' + warning[2])
            elif part.lower() in SCENE_ERRORS:
                found.append('scene:error_rate:' + part.lower())
            else:
                return match[0]
        claims.extend(dict(field=field, value=True, numeric=False, uncertain=False) for field in found)
        return ''
    remainder = re.sub(pattern, parse, str(text), flags=re.I)
    return claims, remainder


def diagnostic_line(values, offset=0):
    return 'DIAGNOSTIC scope=scene_record ' + ' '.join(
        f'd{i + offset}={float(v):.6g}' if v is not None and np.isfinite(v) else f'd{i + offset}=unknown'
        for i, v in enumerate(values))


def diagnostic_event_groups(schema):
    """TRAIN-fitted TF-IDF marginal identities, in one shared CPU/Torch layout."""
    fields = {name: i for i, name in enumerate(schema['fields'])}
    idf = dict(zip(schema.get('event_vocabulary', ()), schema.get('idf', ())))
    groups = []
    for key in idf:
        if not key.startswith('code:') or 'tfidf:' + key not in fields:
            continue
        levels = [name for name in idf if name.startswith('code_level:' + key.split(':', 1)[1] + ':')]
        if levels and all('tfidf:' + name in fields for name in levels):
            groups.append((fields['tfidf:' + key], [fields['tfidf:' + name] for name in levels],
                           [idf[key] / idf[name] for name in levels]))
    return groups


def constrain_diagnostic_profile(values, fields, known=None, event_schema=None):
    """Apply feature definitions only: bounds, quantile order and unit TF-IDF norm."""
    original = np.asarray(values)
    result = np.atleast_2d(original).astype(float, copy=True)
    for i, field in enumerate(fields):
        lower = upper = None
        if field.startswith('tfidf:') or field.endswith(':coverage'):
            lower, upper = 0., 1.
        elif ':log_' in field or field.startswith('log_flow:') or field.startswith('load_1m:'):
            lower = 0.
        elif field.startswith(('memory_used_ratio:', 'swap_used_ratio:')):
            lower, upper = 0., 1.
        elif field.startswith('cpu_busy_percent:'):
            lower, upper = 0., 100.
        elif field.startswith(('signal_dbm:', 'noise_dbm:')):
            lower, upper = -200., 0.
        elif field.startswith('snr_db:'):
            lower, upper = -200., 200.
        if lower is not None or upper is not None:
            result[:, i] = np.clip(result[:, i], lower, upper)
    lookup = {field: i for i, field in enumerate(fields)}
    if event_schema is not None:
        for target, sources, factors in diagnostic_event_groups(event_schema):
            result[:, target] = result[:, sources] @ np.asarray(factors)
    ordered = []
    for field in fields:
        if field.endswith(':log_min'):
            ordered.append([field.rsplit(':', 1)[0] + ':' + stat
                            for stat in ('log_min', 'log_p10', 'log_median', 'log_p90', 'log_max')])
        elif field.endswith(':min'):
            ordered.append([field.rsplit(':', 1)[0] + ':' + stat for stat in ('min', 'median', 'max')])
    # After ordering across-node min/median/max, order each statistic across
    # node quantiles too. Sorting columns preserves the already ordered rows.
    ordered += [[field.replace(':node_p10:', f':node_p{q}:') for q in (10, 50, 90)]
                for field in fields if ':node_p10:' in field]
    for names in ordered:
        if not all(name in lookup for name in names):
            continue
        ids = [lookup[name] for name in names]
        complete = np.ones(len(result), dtype=bool) if known is None else np.atleast_2d(known)[:, ids].all(1)
        result[np.ix_(complete, ids)] = np.sort(result[complete][:, ids], axis=1)
    ids = [i for i, field in enumerate(fields) if field.startswith('tfidf:')]
    if ids:
        complete = np.ones(len(result), dtype=bool) if known is None else np.atleast_2d(known)[:, ids].all(1)
        selected = result[complete][:, ids]
        selected /= np.maximum(np.linalg.norm(selected, axis=1, keepdims=True), 1e-12)
        result[np.ix_(complete, ids)] = selected
    return result[0] if original.ndim == 1 else result


def parse_diagnostic_line(text, dimensions):
    lines = [line for line in str(text).splitlines() if line.startswith('DIAGNOSTIC scope=scene_record ')]
    if not lines:
        return [None] * dimensions
    result, seen = [None] * dimensions, set()
    for key, token in re.findall(r'(?<!\w)d(\d+)=([^\s]+)', '\n'.join(lines)):
        i = int(key)
        if i >= dimensions or key != str(i):
            continue
        if i in seen:
            result[i] = None
            continue
        seen.add(i)
        try:
            value = float(token)
        except ValueError:
            value = float('nan')
        result[i] = value if np.isfinite(value) else None
    return result


def source_runtime_facts(payload):
    """Retrospective source-record context, never evidence of window fault onset."""
    if not any(k in payload for k in ('_source_outcomes', 'end', 'error')):
        return {}
    outcomes = payload.get('_source_outcomes', [payload])
    if not outcomes:
        return {}
    facts = {'failure_ratio': sum(bool(o.get('error')) for o in outcomes) / len(outcomes)}
    for field in RUNTIME_FIELDS[1:]:
        values = []
        for outcome in outcomes:
            end = outcome.get('end') or {}
            value = NetworkInputReader.end_measurement(end, field)
            if value is not None:
                values.append(value)
        facts[field] = float(np.mean(values)) if values else None
    return facts


def runtime_context_line(facts):
    if not facts:
        return ''
    return 'runtime_context scope=source_record ' + ' '.join(
        f'{k}={float(facts[k]):.6g}' if facts.get(k) is not None else f'{k}=unknown' for k in RUNTIME_FIELDS)


def parse_runtime_context(text):
    lines = [line for line in str(text).splitlines()
             if line.startswith('runtime_context scope=source_record ')]
    if not lines:
        return {}
    result = {}
    for field in RUNTIME_FIELDS:
        claims = re.findall(r'\b' + field + r'=([^\s]+)', '\n'.join(lines))
        try:
            value = float(claims[0]) if len(claims) == 1 else float('nan')
        except ValueError:
            value = float('nan')
        bound = 1. if field == 'failure_ratio' else 100. if field == 'lost_percent' else float('inf')
        result[field] = value if np.isfinite(value) and 0 <= value <= bound else None
    return result


def structured_facts(window):
    a = np.asarray(window, dtype=np.float64)
    if a.ndim != 2 or a.shape[0] < 2 or a.shape[1] < 1:
        raise ValueError("Source window must have shape [T >= 2, C >= 1]")
    x = a[:, 0]
    if not np.isfinite(x).all() or np.any(x < 0):
        raise ValueError("Source throughput must be finite and nonnegative, in raw bps")
    mean, std = float(x.mean()), float(x.std())
    t = np.arange(len(x), dtype=float)
    t -= t.mean()
    correlation = float(np.dot(t, x - mean) / (np.linalg.norm(t) * np.linalg.norm(x - mean))) if std > 1e-8 else 0.
    bursts = int(np.sum(x > mean + 2 * std)) if std > 1e-8 else 0
    zero_ratio = float(np.mean(x == 0))
    return {
        "trend": "upward" if correlation >= .45 else "downward" if correlation <= -.45 else "flat",
        "burst": bursts > 0, "interruption": zero_ratio > .05,
        "mean_bps": mean, "std_bps": std, "min_bps": float(x.min()), "max_bps": float(x.max()),
        "zero_ratio": zero_ratio, "burst_count": bursts,
    }


def fact_text_instruction(facts):
    return (
        "The text field describes ONLY the original measured source window below, not a future sample. "
        "Use these structured facts as the sole evidence for text. Do not infer fault names, causes, "
        "packet loss, latency, protocol, or measurements from the fault plan, examples or latent state. "
        "Write one English paragraph (2-4 sentences, at most 130 words), covering all nine facts once. "
        "Use explicit natural-language attribute names: overall trend (upward/downward/flat), "
        "bursts (present/absent), interruption (present/absent), mean throughput, standard deviation, "
        "minimum throughput, maximum throughput (each with bps units), zero-throughput ratio "
        "(a percentage), and burst count (an integer). No other numeric claims. "
        "Flat means no strong whole-window linear trend, not constant traffic; "
        "bursts are samples above mean + 2 population standard deviations; "
        "interruption means more than 5% zero-throughput samples. "
        "Preserve numbers to at least four significant digits. Do not output a fact JSON inside text.\n"
        f"Measured source facts ({FACT_SCHEMA}):\n{json.dumps(facts, allow_nan=False)}\n"
    )


def fallback_fact_text(facts):
    """Operational fallback only; excluded from model text scores."""
    return (
        f"The overall trend is {facts['trend']}; bursts are {'present' if facts['burst'] else 'absent'}; "
        f"interruption is {'present' if facts['interruption'] else 'absent'}. "
        f"Mean throughput is {facts['mean_bps']:.8g} bps, standard deviation is {facts['std_bps']:.8g} bps, "
        f"minimum throughput is {facts['min_bps']:.8g} bps, and maximum throughput is {facts['max_bps']:.8g} bps. "
        f"The zero-throughput ratio is {100 * facts['zero_ratio']:.8g}%; burst count is {facts['burst_count']}."
    )
