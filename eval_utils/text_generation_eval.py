"""Reference-sentence-free text factuality. NumPy + stdlib, no language model.

Scores describe the explicit throughput schema, not unrestricted semantic quality.
The parser reads prose only, never a generator's predicted fact JSON. Unparsed
content is exposed and conservatively penalized, not silently passed.
"""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re

import numpy as np
from data_preprocessing.text_facts import (FACT_SCHEMA, SCENE_FACT_SCHEMA, FACT_FIELDS, NUMERIC_FIELDS,
                                         structured_facts, extract_scene_event_claims)
from eval_utils.record_io import iter_json_records


def evaluate_diagnostic_records(logs, contexts, schema):
    """Score generated scene records against measured facts, never source labels."""
    import numpy as np
    from data_preprocessing.text_facts import parse_diagnostic_line
    if len(logs) != len(contexts):
        raise ValueError('Generated diagnostic records and source contexts must align')
    dimension = len(schema['fields'])
    correct = expected = predicted = unsupported = 0
    for log, context in zip(logs, contexts):
        truth = np.asarray(context['diagnostic_values']) * np.asarray(schema['scale']) + np.asarray(schema['mean'])
        known = np.asarray(context['diagnostic_mask']).astype(bool)
        values = (log['diagnostic_values'] if isinstance(log, dict) and log.get('diagnostic_values') is not None
                  else parse_diagnostic_line(log.get('log', '') if isinstance(log, dict) else log, dimension))
        if len(values) != dimension:
            raise ValueError('Generated scene record does not match the fitted schema')
        for value, target, measured in zip(values, truth, known):
            expected += int(measured)
            predicted += int(value is not None)
            unsupported += int(value is not None and not measured)
            correct += int(measured and value is not None and abs(value - target) <= max(1e-6, .05 * abs(target)))
    return dict(accuracy=correct / expected if expected else None,
                precision=correct / predicted if predicted else None, expected=expected,
                predicted=predicted, correct=correct, unsupported=unsupported,
                scope=schema['scope'], relative_tolerance=.05, absolute_tolerance=1e-6)
NUMBER = r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[eE][-+]?\d+)?"
NUM_RE = re.compile(r"(?<![\w.])" + NUMBER + r"(?![\w.])")
UNIT = r"(?:[kKmMgGtT]?(?:bps|[bB]/s|bits?/s|bytes?/s)|%)"
LINK = r"\s*(?:(?:is|was|of|at|equals|equal to|approximately|about|around)\s+|[=:]\s*|~\s*)*"
LABELS = {
    "mean_bps": r"mean_bps|(?:mean|average)(?:\s+(?:throughput|bitrate|bit rate))?|throughput\s+(?:mean|average)",
    "std_bps": r"std_bps|(?:population\s+)?standard deviation(?:\s+(?:of\s+)?throughput)?|throughput\s+standard deviation|std",
    "min_bps": r"min_bps|(?:minimum|min)(?:\s+(?:throughput|bitrate|bit rate))?|throughput\s+(?:minimum|min)",
    "max_bps": r"max_bps|(?:maximum|max)(?:\s+(?:throughput|bitrate|bit rate))?|throughput\s+(?:maximum|max)",
    "zero_ratio": r"zero_ratio|zero[- ]throughput\s+(?:ratio|fraction|percentage)|(?:ratio|fraction|percentage)\s+of\s+zero[- ]throughput(?:\s+samples)?",
    "burst_count": r"burst_count|burst\s+count|(?:number|count)\s+of\s+bursts",
}
NUM_PATTERNS = [(field, re.compile(r"\b(?P<label>" + label + r")\b" + LINK +
                                  r"(?P<num>" + NUMBER + r")\s*(?P<unit>" + UNIT + r")?(?!\w)", re.I))
                for field, label in LABELS.items()]
TREND_PATTERNS = [
    re.compile(r"\b(?:overall\s+)?trend" + LINK + r"(?P<value>upward|downward|flat|increasing|decreasing|rising|falling|stable)\b", re.I),
    re.compile(r"\b(?:overall\s+)?(?P<value>upward|downward|flat|increasing|decreasing|rising|falling)\s+trend\b", re.I),
]
BOOL_PATTERNS = [(field, re.compile(pattern, re.I)) for field, pattern in (
    ("burst", r"\bbursts?\s*(?:(?:is|are|was|were)\s+|[=:]\s*)?(?P<value>present|absent|true|false)\b"),
    ("interruption", r"\b(?:sustained\s+)?(?:zero[- ]throughput\s+)?interruptions?\s*(?:(?:is|are|was|were)\s+|[=:]\s*)?(?P<value>present|absent|true|false)\b"),
    ("burst", r"\b(?P<value>no|without)\s+(?:throughput\s+)?bursts?\b"),
    ("interruption", r"\b(?P<value>no|without)\s+(?:sustained\s+)?(?:zero[- ]throughput\s+)?interruptions?\b"),
)]
FILLER = re.compile(r"\b(?:the|a|an|and|with|while|whereas|but|of|in|on|for|this|that|window|source|original|"
                    r"throughput|traffic|network|shows?|exhibits?|has|have|observed|measured|recorded|"
                    r"values?|statistics|is|are|was|were|its|it|during|across|over|entire|overall|"
                    r"period|samples?|there|respectively)\b", re.I)
HEDGE = re.compile(r"\b(?:not|never|may|might|could|possibly|perhaps|likely|unlikely|if|unless)\b", re.I)
SCOPED = re.compile(r"\b(?:initially|locally|previous|another|before|after|half|brief|local|"
                    r"instead|between|compared)\b|\b(?:first|last)\s+\d|\b(?:higher|lower)\s+than\b", re.I)


def _numeric_value(field, label, number, unit):
    value = float(number.replace(',', ''))
    if not np.isfinite(value) or value < 0:
        return None
    if field.endswith('_bps'):
        if not unit:
            return value if label.lower().endswith('_bps') else None
        if unit == '%':
            return None
        prefix = unit[0].lower() if unit[0].lower() in 'kmgt' else ''
        scale = {'': 1, 'k': 1e3, 'm': 1e6, 'g': 1e9, 't': 1e12}[prefix]
        tail = unit[1:] if prefix else unit
        if tail.lower().startswith('byte') or tail.startswith('B/'):
            scale *= 8
        return value * scale
    if field == 'zero_ratio':
        ratio = value / 100 if unit == '%' else value if not unit else None
        return ratio if ratio is not None and ratio <= 1 else None
    return value if not unit and value.is_integer() else None


def extract_claims(text):
    scene_claims, text = extract_scene_event_claims(text)
    claims, unparsed = [], []
    # Split prose, not decimal values; unsupported clauses remain visible.
    clauses = re.split(r"\.(?!\d)|[;!?\n]|,(?!\d)", str(text or ''))
    for clause in clauses:
        if not clause.strip():
            continue
        spans, found = [], []
        hedged = bool(HEDGE.search(clause) or SCOPED.search(clause))
        for field, pattern in NUM_PATTERNS:
            for m in pattern.finditer(clause):
                value = _numeric_value(field, m['label'], m['num'], m['unit'])
                found.append({'field': field, 'value': value, 'numeric': True, 'uncertain': hedged})
                spans.append(m.span())
        for pattern in TREND_PATTERNS:
            for m in pattern.finditer(clause):
                if any(m.start() < b and m.end() > a for a, b in spans):
                    continue
                value = {'increasing': 'upward', 'rising': 'upward', 'decreasing': 'downward',
                         'falling': 'downward', 'stable': 'flat'}.get(m['value'].lower(), m['value'].lower())
                found.append({'field': 'trend', 'value': value, 'numeric': False, 'uncertain': hedged})
                spans.append(m.span())
        for field, pattern in BOOL_PATTERNS:
            for m in pattern.finditer(clause):
                if any(m.start() < b and m.end() > a for a, b in spans):
                    continue
                found.append({'field': field, 'value': m['value'].lower() in ('present', 'true'),
                              'numeric': False, 'uncertain': hedged})
                spans.append(m.span())
        chars = list(clause)
        for a, b in spans:
            chars[a:b] = ' ' * (b - a)
        residual = ''.join(chars)
        unknown_numbers = list(NUM_RE.finditer(residual))
        for m in unknown_numbers:
            found.append({'field': '__unparsed_number__', 'value': m.group(), 'numeric': True, 'uncertain': True})
        meaningful = re.sub(r"[^\w\u4e00-\u9fff]", '', FILLER.sub('', residual))
        if meaningful:
            unparsed.append(clause.strip())
            if not unknown_numbers:
                found.append({'field': '__unparsed__', 'value': clause.strip().lower(), 'numeric': False, 'uncertain': True})
        claims.extend(found)
    unique = {}
    for claim in claims + scene_claims:
        key = (claim['field'], claim['value'], claim['uncertain'])
        unique[key] = claim
    return list(unique.values()), list(dict.fromkeys(unparsed))


def score_text(text, facts, relative_tolerance=.05, absolute_bps_tolerance=1.):
    claims, unparsed = extract_claims(text)
    scene = [c for c in claims if c['field'].startswith('scene:')]
    result = _score_claims([c for c in claims if not c['field'].startswith('scene:')], facts,
                         unparsed, relative_tolerance, absolute_bps_tolerance)
    result['scene_event_claims'] = scene
    return result


def score_scene_event_text(text, reference):
    claims, _ = extract_scene_event_claims(text)
    claims = list({c['field']: c for c in claims}.values())
    return _score_claims(claims, reference, [], .05, 1.)


def score_facts(predicted, facts, relative_tolerance=.05, absolute_bps_tolerance=1.):
    """Diagnostic for the predicted plan; never replaces the generated-text score."""
    if set(predicted) != set(FACT_FIELDS):
        raise ValueError('Predicted fact plan must contain the nine schema fields')
    claims = []
    for field, value in predicted.items():
        numeric = field in NUMERIC_FIELDS
        if numeric and (isinstance(value, bool) or not isinstance(value, (int, float))
                        or not np.isfinite(value) or value < 0):
            raise ValueError(f'Invalid predicted numeric fact: {field}')
        claims.append(dict(field=field, value=value, numeric=numeric, uncertain=False))
    return _score_claims(claims, facts, [], relative_tolerance, absolute_bps_tolerance)


def _score_claims(claims, facts, unparsed, relative_tolerance, absolute_bps_tolerance):
    if not np.isfinite([relative_tolerance, absolute_bps_tolerance]).all() or min(relative_tolerance, absolute_bps_tolerance) < 0:
        raise ValueError('Numeric tolerances must be finite and nonnegative')
    supported, covered, wrong = 0, set(), set()
    numeric_total = numeric_correct = 0
    for c in claims:
        field, value = c['field'], c['value']
        ok = False
        if field in facts and value is not None and not c['uncertain']:
            expected = facts[field]
            if c['numeric']:
                absolute = absolute_bps_tolerance if field.endswith('_bps') else 1e-6
                tolerance = 0. if field == 'burst_count' else max(absolute, relative_tolerance * abs(expected))
                ok = bool(abs(value - expected) <= tolerance)
            else:
                ok = value == expected
        c['supported'] = bool(ok)
        supported += int(ok)
        if field in facts:
            (covered if ok else wrong).add(field)
        if c['numeric']:
            numeric_total += 1
            numeric_correct += int(ok)
    # Conflicting statements cannot win recall by listing every possible answer.
    covered -= wrong
    total, target = len(claims), len(facts)
    p = supported / total if total else 0.
    r = len(covered) / target if target else 0.
    return {'fact_precision': p, 'fact_recall': r, 'fact_f1': 2*p*r/(p+r) if p+r else 0.,
            'numeric_accuracy': numeric_correct/numeric_total if numeric_total else None,
            'supported': supported, 'predicted': total, 'covered': len(covered), 'target': target,
            'numeric_correct': numeric_correct, 'numeric_total': numeric_total,
            'claims': claims, 'unparsed_clauses': unparsed, 'covered_fields': sorted(covered)}


def _aggregate_counts(counts):
    n = counts['evaluated']
    p = counts['supported'] / counts['predicted'] if counts['predicted'] else 0.
    r = counts['covered'] / counts['target'] if counts['target'] else 0.
    return dict(fact_precision=p if n else None, fact_recall=r if n else None,
                fact_f1=(2*p*r/(p+r) if p+r else 0.) if n else None,
                numeric_accuracy=counts['numeric_correct']/counts['numeric_total'] if counts['numeric_total'] else None)


def fixed_schema_fact_accuracy(counts):
    """Report accuracies for a verbalizer that emits every field exactly once."""
    windows = counts['evaluated']
    total = windows * len(FACT_FIELDS)
    numeric = windows * len(NUMERIC_FIELDS)
    if (counts['target'] != total or counts['predicted'] != total
            or counts['supported'] != counts['covered'] or counts['numeric_total'] != numeric):
        raise ValueError('Fixed-schema accuracy requires one claim per reference field in every window')
    supported = counts['supported']
    numeric_correct = counts['numeric_correct']
    return dict(fact_accuracy=supported / total if total else None,
                categorical_accuracy=(supported - numeric_correct) / (total - numeric) if total else None,
                numeric_accuracy=numeric_correct / numeric if numeric else None)


def evaluate_runtime_context(predictions, sources):
    """Score generated retrospective context separately from window facts/warnings."""
    from data_preprocessing.text_facts import RUNTIME_FIELDS, parse_runtime_context
    if len(predictions) != len(sources):
        raise ValueError('Runtime context predictions and sources must align')
    counts = {field: dict(correct=0, expected=0, predicted=0, unsupported=0) for field in RUNTIME_FIELDS}
    for prediction, source in zip(predictions, sources):
        claims, truth = parse_runtime_context(prediction), parse_runtime_context(source)
        for field in RUNTIME_FIELDS:
            expected, value = truth.get(field), claims.get(field)
            row = counts[field]
            row['expected'] += expected is not None
            row['predicted'] += value is not None
            row['unsupported'] += value is not None and expected is None
            if expected is not None and value is not None:
                # 5% relative, with unit-specific floors fixed before validation.
                floor = .005 if field == 'failure_ratio' else .1
                row['correct'] += abs(value - expected) <= max(floor, .05 * abs(expected))
    correct, expected, predicted = (sum(c[k] for c in counts.values()) for k in ('correct', 'expected', 'predicted'))
    return dict(accuracy=correct / expected if expected else None,
                precision=correct / predicted if predicted else None,
                expected_fields=expected, predicted_fields=predicted, fields=counts,
                scope='retrospective source_record; not window fault diagnosis')


def evaluate_warning_logs(predictions, sources, fields=('scope', 'code', 'level')):
    """First aligned warning reconstruction; missing events count as missed fields."""
    if len(predictions) != len(sources):
        raise ValueError('Warning predictions and sources must align')
    tp = predicted = expected = correct = total = in_window = prior_context = 0
    for text, source in zip(predictions, sources):
        present, target = 'warning_event ' in text, 'warning_event ' in source
        predicted += present
        expected += target
        tp += present and target
        if target:
            first = next(line for line in source.splitlines() if 'warning_event ' in line)
            in_window += 'scope=in_window' in first
            prior_context += 'scope=prior_context' in first
            for field in fields:
                truth = re.search(r'\b' + field + r'=([^\s]+)', first)
                claims = re.findall(r'\b' + field + r'=([^\s,;]+)', text)
                if truth and truth.group(1) != 'unknown':
                    total += 1
                    correct += present and claims == [truth.group(1)]
    return dict(num_samples=len(sources), source_warning_windows=expected,
                source_in_window_warnings=in_window, source_prior_warning_context=prior_context,
                generated_warning_windows=predicted,
                precision=tp / predicted if predicted else None,
                recall=tp / expected if expected else None,
                field_accuracy=correct / total if total else None,
                scored_fields=list(fields),
                limitation='Presence and first-warning predicted attributes; node identities, fault causes and timestamps are outside this task')


def _warning_template_lines(log):
    # Time and node identity are alignment metadata outside the generated schema.
    ignored = {'t_rel', 'node_index', 'node_ip'}
    lines = (line.strip().split() for line in log.splitlines())
    return [tuple(token for token in tokens if token.partition('=')[0] not in ignored)
            for tokens in lines if tokens and tokens[0] == 'warning_event']


def _warning_identity(tokens):
    fields = ('scope', 'code', 'level')
    values = {field: [] for field in fields}
    for token in tokens[1:]:
        field, separator, value = token.partition('=')
        if separator and field in values:
            values[field].append(value)
    if any(len(items) != 1 or items[0].casefold() in ('', 'unknown', 'none', 'null')
           for items in values.values()):
        return None
    return tuple(values[field][0] for field in fields)


def fit_context_warning_readouts(train_dataset, validation_dataset):
    """Train lightweight alert predictors and evaluate their plans on validation only."""
    from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
    from sklearn.feature_extraction import DictVectorizer
    from data_preprocessing.network_io import NetworkInputReader
    from eval_utils.probe_warning_timeline import fit_probe_warning_timeline

    train = NetworkInputReader.window_warning_evidence(train_dataset, range(train_dataset.sample_num))
    validation = NetworkInputReader.window_warning_evidence(validation_dataset, range(validation_dataset.sample_num))
    labels = [' '.join(next(iter(_warning_template_lines(log)), ())) for log in train_dataset.sample_logs]

    def columns(rows, groups, physical_only):
        return [{key: value for group in groups for key, value in row[group].items()
                 if not physical_only or any(f':{field}:' in key for field in ('rtt_ms', 'jitter_ms', 'lost_percent'))}
                for row in rows]

    def predictor(vectorizer, tree, groups, physical_only):
        def predict(dataset, indices):
            evidence = NetworkInputReader.window_warning_evidence(dataset, indices)
            return tree.predict(vectorizer.transform(columns(evidence, groups, physical_only))).tolist()
        return predict

    def trees():
        return ExtraTreesClassifier(n_estimators=120, min_samples_leaf=5, n_jobs=4, random_state=123)

    def boosting(steps=110):
        return HistGradientBoostingClassifier(
            max_iter=steps, max_leaf_nodes=15, l2_regularization=.5, random_state=123)

    configurations = {
        'probe_telemetry': ((0,), trees()),
        'probe_telemetry_history': ((0, 1), trees()),
        'packet_tree': ((0, 1, 2), trees()),
        'packet_boosting': ((0, 1, 2), boosting()),
        'outcome_boosting': ((3,), boosting()),
        'outcome_runtime': ((3, 4), boosting()),
        'outcome_physical': ((3,), boosting(160)),
    }
    models, scores = {}, {}
    for name, (groups, tree) in configurations.items():
        physical_only = name == 'outcome_physical'
        vectorizer = DictVectorizer(sparse=False)
        x = vectorizer.fit_transform(columns(train, groups, physical_only))
        tree.fit(x, labels)
        models[name] = predictor(vectorizer, tree, groups, physical_only)
        x_val = vectorizer.transform(columns(validation, groups, physical_only))
        scores[name] = tree.predict(x_val).tolist()
        if physical_only:
            window_model, window_vectorizer = tree, vectorizer
            window_val = [dict(zip(tree.classes_, p)) for p in tree.predict_proba(x_val)]

    def combine(window, temporal, weight):
        labels = sorted(set(window) | set(temporal))
        return max(labels, key=lambda label: (1. - weight) * window.get(label, 0.)
                   + weight * temporal.get(label, 0.))

    def blended_timeline(timeline, weight):
        def predict(dataset, indices):
            indices = list(indices)
            timings = timeline(dataset, indices)
            if weight == 1.:
                return [combine({}, row, weight) for row in timings]
            evidence = NetworkInputReader.window_warning_evidence(dataset, indices)
            features = window_vectorizer.transform(columns(evidence, (3,), True))
            forecasts = window_model.predict_proba(features)
            return [combine(dict(zip(window_model.classes_, prob)), row, weight)
                    for prob, row in zip(forecasts, timings, strict=True)]
        return predict

    for suffix, phase in (('', False), ('_phase', True)):
        timeline = fit_probe_warning_timeline(train_dataset, calibrate_phase=phase)
        time_val = timeline(validation_dataset, range(validation_dataset.sample_num))
        for label, weight in (('timeline_blend_50', .5), ('timeline_blend_75', .75), ('timeline', 1.)):
            name = label + suffix
            models[name] = blended_timeline(timeline, weight)
            scores[name] = [combine(a, b, weight) for a, b in zip(window_val, time_val, strict=True)]
    return models, scores


def _rouge_l_f1(hypothesis, reference):
    row = [0] * (len(reference) + 1)
    for token in hypothesis:
        diagonal = 0
        for i, target in enumerate(reference, start=1):
            previous = row[i]
            row[i] = diagonal + 1 if token == target else max(row[i], row[i-1])
            diagonal = previous
    return 2 * row[-1] / (len(hypothesis) + len(reference))


def evaluate_log_generation(predictions, sources):
    """Score the first aligned warning template and exact event reconstruction.

    BLEU-4 is corpus BLEU without smoothing. ROUGE-L is mean per-window F1.
    Lexical scores use reference-positive windows, including missed warnings.
    """
    if len(predictions) != len(sources):
        raise ValueError('Generated and source warning logs must align by window')
    tp = fp = fn = unknown_references = lexical_windows = 0
    reference_length = hypothesis_length = 0
    matches, totals = [0] * 4, [0] * 4
    rouge = 0.
    for prediction, source in zip(predictions, sources):
        observed = _warning_template_lines(source)
        generated = _warning_template_lines(prediction)
        if not observed:
            fp += len(generated)
            continue
        reference = observed[0]
        target = _warning_identity(reference)
        if target is None:
            unknown_references += 1
            continue
        hypothesis = generated[0] if generated else ()
        hit = _warning_identity(hypothesis) == target
        tp += int(hit)
        fp += len(generated) - int(hit)
        fn += int(not hit)

        lexical_windows += 1
        reference_length += len(reference)
        hypothesis_length += len(hypothesis)
        rouge += _rouge_l_f1(hypothesis, reference)
        for i in range(4):
            n = i + 1
            predicted_grams = Counter(hypothesis[j:j+n] for j in range(len(hypothesis)-i))
            reference_grams = Counter(reference[j:j+n] for j in range(len(reference)-i))
            matches[i] += sum((predicted_grams & reference_grams).values())
            totals[i] += sum(predicted_grams.values())

    bleu = None
    if lexical_windows:
        bleu = 0.
        if all(matches):
            brevity = math.exp(min(0., 1. - reference_length / hypothesis_length))
            bleu = brevity * math.exp(sum(math.log(m/t) for m, t in zip(matches, totals)) / 4)
    denominator = 2 * tp + fp + fn
    return dict(bleu4=bleu, rouge_l=rouge / lexical_windows if lexical_windows else None,
                event_f1=2 * tp / denominator if denominator else None,
                num_windows=len(sources), lexical_windows=lexical_windows,
                unknown_references=unknown_references, tp=tp, fp=fp, fn=fn)


def evaluate_structured_facts(text_json_path, ts_npy_path, output_path=None,
                              relative_tolerance=.05, absolute_bps_tolerance=1.,
                              source_basis='provided_raw_windows', scene_event_references=None):
    """All rows, strict sample-id pairing; declared fallbacks excluded.

    Source windows must align by sample_id. Never relabel generated windows as
    original observations. No subsampling or hand-written reference sentences.
    """
    windows = np.load(ts_npy_path, mmap_mode='r', allow_pickle=False)
    if windows.ndim != 3:
        raise ValueError('Expected source windows [N,T,C]')
    sources, counts, seen, memo = Counter(), Counter(), set(), {}
    plan_counts, realization_counts, plan_memo = Counter(), Counter(), {}
    event_counts = Counter()
    digest = hashlib.sha256()
    details = []
    for row in iter_json_records(text_json_path):
        i = int(row['sample_id'])
        if i in seen or i < 0 or i >= len(windows):
            raise ValueError(f'Duplicate or out-of-range sample_id: {i}')
        seen.add(i)
        source = str(row.get('text_source', 'unknown'))
        sources[source] += 1
        raw = np.ascontiguousarray(windows[i], dtype='<f8')
        content = str(row.get('text') or '')
        digest.update(str(i).encode()); digest.update(raw.tobytes()); digest.update(content.encode())
        if 'fallback' in source.lower():
            counts['excluded_fallback'] += 1
            continue
        key = (raw.tobytes(), content)
        if key not in memo:
            try:
                facts = structured_facts(raw)
            except ValueError as ex:
                counts['invalid_source'] += 1
                details.append({'sample_id': i, 'error': str(ex)})
                continue
            memo[key] = (facts, score_text(content, facts, relative_tolerance, absolute_bps_tolerance))
        facts, result = memo[key]
        if row.get('text_fact_schema') == SCENE_FACT_SCHEMA or result['scene_event_claims']:
            if scene_event_references is None or int(row['window_id']) not in scene_event_references:
                raise ValueError('Scene-event prose requires original structured scene references; none may be silently ignored')
            event_score = score_scene_event_text(content, scene_event_references[int(row['window_id'])])
            for name in ('supported', 'predicted', 'covered', 'target'):
                event_counts[name] += event_score[name]
            event_counts['evaluated'] += 1
        for name in ('supported', 'predicted', 'covered', 'target', 'numeric_correct', 'numeric_total'):
            counts[name] += result[name]
        counts['evaluated'] += 1
        counts['unparsed_samples'] += bool(result['unparsed_clauses'])
        counts['empty_samples'] += not content.strip()
        counts['samples_with_numeric_claims'] += result['numeric_total'] > 0
        counts['unparsed_claims'] += sum(c['field'].startswith('__') for c in result['claims'])
        plan = row.get('predicted_facts')
        stages = {}
        if plan:
            plan_json = json.dumps(plan, sort_keys=True, allow_nan=False)
            digest.update(plan_json.encode())
            plan_key = (key, plan_json)
            if plan_key not in plan_memo:
                plan_memo[plan_key] = (
                    score_facts(plan, facts, relative_tolerance, absolute_bps_tolerance),
                    score_text(content, plan, relative_tolerance, absolute_bps_tolerance))
            plan_score, realization_score = plan_memo[plan_key]
            for bucket, stage in ((plan_counts, plan_score), (realization_counts, realization_score)):
                for name in ('supported', 'predicted', 'covered', 'target', 'numeric_correct', 'numeric_total'):
                    bucket[name] += stage[name]
                bucket['evaluated'] += 1
            stages = {'predicted_facts': plan,
                      'fact_plan_eval': {k: plan_score[k] for k in ('fact_f1', 'numeric_accuracy')},
                      'realization_eval': {k: realization_score[k] for k in ('fact_f1', 'numeric_accuracy')}}
        # One audit per unique source/text pair bounds reports for repeated conditions.
        if not result.get('_recorded'):
            details.append({'sample_id': i, 'facts': facts, **{k: v for k, v in result.items() if not k.startswith('_')}, **stages})
            result['_recorded'] = True
    if len(seen) != len(windows):
        raise ValueError('Text and source window counts do not match')
    n = counts['evaluated']
    result = {
        'method': FACT_SCHEMA, 'source_basis': source_basis, 'aggregation': 'micro_over_sample_claims',
        **_aggregate_counts(counts),
        'num_selected': len(seen), 'num_evaluated': n, 'unique_evaluated_pairs': len(memo),
        'generation_source_counts': dict(sources), 'counts': dict(counts),
        'relative_tolerance': relative_tolerance, 'absolute_bps_tolerance': absolute_bps_tolerance,
        'target_fields': list(FACT_FIELDS), 'fingerprint': digest.hexdigest(),
        'source_path': str(Path(ts_npy_path).resolve()), 'text_path': str(Path(text_json_path).resolve()),
        'limitation': 'Deterministic English throughput-schema parser; unparsed clauses penalized and reported. '
                      'Measures source content fidelity, not fluency, fault causality or held-out generalization.',
    }
    if plan_counts['evaluated']:
        result['fact_plan_eval'] = {**_aggregate_counts(plan_counts),
                                   'num_evaluated': plan_counts['evaluated'], 'reference': 'original_source_window'}
        result['realization_eval'] = {**_aggregate_counts(realization_counts),
                                     'num_evaluated': realization_counts['evaluated'], 'reference': 'predicted_facts_not_source_truth'}
    if event_counts['evaluated']:
        result['scene_event_eval'] = dict(_aggregate_counts(event_counts), counts=dict(event_counts),
            target='positive code/level and measurement-error events from original scene records; no generated references',
            scope='scene_record', numeric_accuracy=None)
    if output_path:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({**result, 'unique_sample_audits': details}, ensure_ascii=False, indent=2, allow_nan=False))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--text-json', required=True)
    parser.add_argument('--source-ts-npy', required=True, help='Raw original windows aligned by sample_id')
    parser.add_argument('--output')
    parser.add_argument('--relative-tolerance', type=float, default=.05)
    parser.add_argument('--absolute-bps-tolerance', type=float, default=1.)
    args = parser.parse_args()
    print(json.dumps(evaluate_structured_facts(args.text_json, args.source_ts_npy, args.output,
          args.relative_tolerance, args.absolute_bps_tolerance), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
