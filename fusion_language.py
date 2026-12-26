"""Shared differentiable language prefix; no second Qwen or reference-text scorer."""
import json
import math
import re
import copy

import torch
from torch import nn
from torch.nn import functional as F

from data_preprocessing.text_facts import (structured_facts, fallback_fact_text,
                                         parse_runtime_context, runtime_context_line, diagnostic_line,
                                         constrain_diagnostic_profile, diagnostic_event_groups)


def warning_fused_features(log_states, log_ids, valid, field_ids):
    """Read positional features from interacted log tokens, independent of padding."""
    log_ids = log_ids.to(log_states.device)
    positions = torch.arange(log_ids.shape[1], device=log_ids.device)
    offsets = torch.arange(2, device=log_ids.device)
    width = log_ids.shape[1]
    batch = torch.arange(len(log_ids), device=log_ids.device)[:, None]

    def read(selected, shift):
        starts = torch.where(selected, positions, width).amin(dim=1)
        indices = starts[:, None] + offsets + shift
        clipped = indices.clamp_max(width - 1)
        observed = (indices < width) & valid[batch, clipped]
        return (log_states[batch, clipped].float() * observed[..., None]).flatten(1)

    return torch.cat([read(valid, 0)] + [read(valid & log_ids.eq(key), 1) for key in field_ids], dim=1)


def fit_window_warning_readout(features, logs, field_ids):
    """Train slot classifiers on frozen, interacted log-token representations."""
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from eval_utils.text_generation_eval import _warning_identity, _warning_template_lines

    if features.ndim != 2 or features.shape[1] % 4 or len(features) != len(logs):
        raise ValueError('Warning training needs aligned, four-group fused features')
    identities = []
    for log in logs:
        lines = _warning_template_lines(log)
        identities.append(_warning_identity(lines[0]) if lines else ('', '', ''))
    known = np.asarray([identity is not None for identity in identities], dtype=bool)
    if not known.any():
        raise ValueError('No complete TRAIN warning labels')
    features = features[known]
    scope, code, level = np.asarray([identity for identity in identities if identity is not None]).T
    active = scope != ''
    width = features.shape[1] // 4
    readout = {'window_features': {'width': width, 'field_ids': list(field_ids)}}
    for name, inputs, labels in (
        ('presence', features[:, :width], active.astype(int).astype(str)),
        ('scope', features[active, width:2*width], scope[active]),
        ('code_level', features[active, 2*width:], np.char.add(np.char.add(code[active], '|'), level[active])),
    ):
        classes = np.unique(labels)
        if not len(classes):
            raise ValueError('Window warning readout requires observed TRAIN alerts')
        if len(classes) == 1:
            readout[name] = dict(classes=classes.tolist(), weight=[], bias=[])
            continue
        scaler = StandardScaler().fit(inputs)
        classifier = LogisticRegression(C=.1, max_iter=400, tol=1e-4).fit(scaler.transform(inputs), labels)
        weight = classifier.coef_ / scaler.scale_[None]
        readout[name] = dict(classes=classifier.classes_.tolist(), weight=weight.tolist(),
                             bias=(classifier.intercept_ - weight @ scaler.mean_).tolist())
    return readout


def fit_warning_readout(fused, logs, *, joint=False):
    """Fit small event classifiers on training fused states and observed labels."""
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    x = np.asarray(fused, dtype=np.float64)
    x = x[:, 0] if x.ndim == 3 else x
    events = [next((line for line in str(log).splitlines() if 'warning_event ' in line), '') for log in logs]
    present = np.array([bool(event) for event in events])
    if not present.any():
        return None
    def fit(rows, labels):
        labels = np.asarray(labels, dtype=str)
        classes = np.unique(labels)
        if len(classes) == 1:
            return dict(classes=classes.tolist(), weight=[], bias=[])
        scaler = StandardScaler().fit(rows)
        model = LogisticRegression(C=.1, class_weight='balanced', max_iter=1000).fit(scaler.transform(rows), labels)
        weight = model.coef_ / scaler.scale_
        bias = model.intercept_ - weight @ scaler.mean_
        return dict(classes=model.classes_.tolist(), weight=weight.tolist(), bias=bias.tolist())
    values = {field: [re.search(r'\b' + field + r'=([^\s]+)', event) for event in events if event]
              for field in ('code', 'level', 'scope')}
    labels = {field: [m.group(1) if m else 'unknown' for m in rows] for field, rows in values.items()}
    if joint:
        events = iter('|'.join(fields) for fields in zip(labels['scope'], labels['code'], labels['level']))
        return {'joint_event': fit(x, [next(events) if p else '' for p in present])}
    result = {'presence': fit(x, present.astype(int))}
    result['scope'] = fit(x[present], labels['scope'])
    result['code_level'] = fit(x[present], ['|'.join(pair) for pair in zip(labels['code'], labels['level'])])
    return result


LANGUAGE_PROMPT = (
    "Describe this source window using only the feature tokens: global and ordered local "
    "fused time-series, runtime events and warnings, their shared fault condition, "
    "and the predicted facts printed below. Copy these predicted facts faithfully; "
    "do not estimate different numbers from the feature tokens.\n<FUSED_WINDOW>\n"
    'Return ONLY JSON {"text": "...", "log": "..."}. '
    "Text: a short English paragraph giving overall trend (upward/downward/flat), "
    "bursts and interruption (present/absent), mean throughput, standard deviation, "
    "minimum and maximum throughput (bps), zero-throughput ratio (%) and burst count. "
    "Trend uses time-throughput correlation +/-0.45; bursts exceed mean + 2 population "
    "standard deviations; interruption means over 5% zero samples. "
    "Log: an observation line with trend=, burst=, interruption=, then the first aligned "
    "warning event, or explicitly state that no aligned warning event is available. "
    "Preserve numbers and event fields. Do not invent timestamps, codes or fault causes. "
    "Preserve warning scope=in_window or scope=prior_context; prior context does not establish an active fault. "
    "Missing warnings do not mean normal traffic. Escape newlines; no markdown."
)

RUNTIME_PROMPT = (
    " Also generate a runtime_context scope=source_record line with failure_ratio, "
    "lost_percent, jitter_ms and retransmits from the fused evidence. "
    "If a predicted runtime_context is supplied, copy it faithfully. "
    "Keep the OBSERVED trend/burst/interruption line and the warning line before it. "
    "scope=source_record summarizes the complete observed source file, not this window. "
    "failure_ratio is the fraction of recorded runs reporting errors; lost_percent, jitter_ms "
    "and retransmits are means over runs with those measurements. It is retrospective "
    "context, not a fault-onset claim. Preserve unknown for missing fields."
)


def language_target(context):
    """Weak training labels from the training window, never decoder prompt evidence."""
    facts = structured_facts(context["raw_window"])
    log = str(context["bundle"].log).strip()
    # Bounded event reconstruction, not a synthetic warning or a fault-cause label.
    observed = next((line.strip() for line in log.splitlines() if 'warning_event ' in line), '')
    fields = dict(re.findall(r'\b(scope|code|level)=([^\s]+)', observed))
    # This decoder predicts these event attributes, not node identities/times.
    event = ('warning_event ' + ' '.join(f'{key}={fields[key]}' for key in ('scope', 'code', 'level') if key in fields)
             if fields else 'no aligned real warning event')
    event = event or "no aligned real warning event"
    runtime = runtime_context_line(parse_runtime_context(getattr(context['bundle'], 'text', '')))
    if runtime:
        event += '\n' + runtime
    return {
        **({key: context[key] for key in ('diagnostic_values', 'diagnostic_mask', 'diagnostic_label')}
           if 'diagnostic_values' in context else {}),
        **({'diagnostic_zero': context['diagnostic_zero']} if 'diagnostic_zero' in context else {}),
        "text": fallback_fact_text(facts),
        "facts": facts,
        "window_size": len(context["raw_window"]),
        # Training labels only; inference receives predictions from fused features.
        "numeric_values": [math.log1p(facts[key]) for key in
                           ("mean_bps", "std_bps", "min_bps", "max_bps")]
                          + [facts["zero_ratio"], facts["burst_count"] / len(context["raw_window"])],
        "log": (
            f"OBSERVED trend={facts['trend']} "
            f"burst={'present' if facts['burst'] else 'absent'} "
            f"interruption={'present' if facts['interruption'] else 'absent'}\n{event}"
        ),
    }


class FusedEvidenceReader(nn.Module):
    """Four learned reads of the complete fused sequence; no source facts.

    Ordered temporal anchors preserve the TS decoder's local-slot interface;
    every query can also retrieve fused text/log evidence. No raw answers enter.
    """
    def __init__(self, hidden_size, bottleneck):
        super().__init__()
        self.keys = nn.Sequential(nn.LayerNorm(hidden_size), nn.Linear(hidden_size, bottleneck))
        self.queries = nn.Parameter(torch.randn(4, bottleneck) * .02)

    def forward(self, states, valid_mask, ts_start):
        with torch.autocast(device_type=states.device.type, enabled=False):
            keys = self.keys(states.float())
            scores = torch.einsum('qd,bld->bql', self.queries, keys) / math.sqrt(keys.shape[-1])
            positions = (torch.arange(states.shape[1] - ts_start, device=states.device) + .5) / max(1, states.shape[1] - ts_start)
            anchors = (torch.arange(4, device=states.device) + .5) / 4
            scores[:, :, ts_start:] -= 4 * (anchors[:, None] - positions[None, :]).square()
            allowed = valid_mask.bool()[:, None, :].expand(-1, 4, -1).clone()
            no_evidence = ~allowed.any(-1)
            allowed[:, :, 0] |= no_evidence
            weights = scores.masked_fill(~allowed, -torch.inf).softmax(-1)
            result = weights @ states.float()
            return result.masked_fill(no_evidence[..., None], 0.)


def diagnostic_evidence_mask(observed, fields, dropout=.15, group_dropout=0.):
    """Hide measured conditions, never targets, with the same train/draw policy."""
    keep = torch.rand_like(observed) >= dropout
    if group_dropout > 0:
        groups = torch.tensor([0 if f.startswith('tfidf:') else 1 if f.startswith('log_flow:')
            else 2 if ':node_p' in f else 3 for f in fields], device=observed.device)
        chosen = torch.randint(4, (len(observed), 1), device=observed.device)
        hide = torch.rand(len(observed), 1, device=observed.device) < group_dropout
        keep &= ~(hide & (groups[None] == chosen))
    return keep & observed.bool()


def constrain_diagnostic_tensors(values, fields, known, event_schema=None):
    """Differentiable counterpart of the exported field-definition projection."""
    columns = []
    for i, field in enumerate(fields):
        value = values[:, i]
        if field.startswith('tfidf:') or field.endswith(':coverage') or field.startswith(('memory_used_ratio:', 'swap_used_ratio:')):
            value = value.clamp(0., 1.)
        elif ':log_' in field or field.startswith(('log_flow:', 'load_1m:')):
            value = value.clamp_min(0.)
        elif field.startswith('cpu_busy_percent:'):
            value = value.clamp(0., 100.)
        elif field.startswith(('signal_dbm:', 'noise_dbm:')):
            value = value.clamp(-200., 0.)
        elif field.startswith('snr_db:'):
            value = value.clamp(-200., 200.)
        columns.append(value)
    result = torch.stack(columns, 1)
    if event_schema is not None:
        # Code totals are derived from joint code/level atoms, never predicted
        # independently. Dividing by TRAIN IDF recovers a common count scale.
        for target, sources, factors in diagnostic_event_groups(event_schema):
            total = (result[:, sources] * result.new_tensor(factors)).sum(1, keepdim=True)
            result = result.index_copy(1, result.new_tensor([target], dtype=torch.long), total)
    lookup, groups = {f: i for i, f in enumerate(fields)}, []
    for f in fields:
        if f.endswith(':log_min'):
            groups.append([f.rsplit(':', 1)[0] + ':' + s for s in ('log_min', 'log_p10', 'log_median', 'log_p90', 'log_max')])
        elif f.endswith(':min'):
            groups.append([f.rsplit(':', 1)[0] + ':' + s for s in ('min', 'median', 'max')])
    groups += [[f.replace(':node_p10:', f':node_p{q}:') for q in (10, 50, 90)] for f in fields if ':node_p10:' in f]
    for names in groups:
        if all(f in lookup for f in names):
            ids = torch.tensor([lookup[f] for f in names], device=result.device)
            selected = result[:, ids]
            ordered = torch.where(known[:, ids].all(1, keepdim=True), selected.sort(1).values, selected)
            result = result.index_copy(1, ids, ordered)
    ids = torch.tensor([i for i, f in enumerate(fields) if f.startswith('tfidf:')], device=result.device, dtype=torch.long)
    if ids.numel():
        selected = result[:, ids]
        normalized = selected / selected.norm(dim=1, keepdim=True).clamp_min(1e-12)
        result = result.index_copy(1, ids, torch.where(known[:, ids].all(1, keepdim=True), normalized, selected))
    return result


class FrozenMomentReadout(nn.Module):
    """TRAIN-fitted numerical readout of fused features, with tensor-only state.

    Exports scalar histogram regressors without a sklearn dependency at inference.
    Two outputs predict log mean/std. Four outputs additionally provide a raw-unit
    expert, blended using TRAIN-derived bounds on the predicted log mean.
    """

    tensor_names = ('feature', 'threshold', 'left', 'right', 'leaf', 'missing_left',
                    'value', 'base', 'feature_count', 'depth', 'gate', 'raw_scale',
                    'linear_weight', 'linear_bias', 'blend', 'residual_center',
                    'residual_scale', 'residual_in_weight', 'residual_in_bias',
                    'residual_out_weight', 'residual_out_bias', 'residual_bound')
    optional_tensor_names = tensor_names[12:]

    def __init__(self, tensors):
        super().__init__()
        tensors = dict(tensors)
        width = int(torch.as_tensor(tensors['feature_count']))
        tensors.setdefault('linear_weight', torch.zeros(2, width))
        tensors.setdefault('linear_bias', torch.zeros(2))
        tensors.setdefault('blend', torch.tensor(1.))
        defaults = dict(residual_center=torch.zeros(width), residual_scale=torch.ones(width),
            residual_in_weight=torch.empty(0, width), residual_in_bias=torch.empty(0),
            residual_out_weight=torch.empty(2, 0), residual_out_bias=torch.zeros(2),
            residual_bound=torch.tensor(math.log(2.)))
        for name, value in defaults.items():
            tensors.setdefault(name, value)
        for name in self.tensor_names:
            self.register_buffer(name, torch.as_tensor(tensors[name]).detach().clone())
        shape = self.feature.shape
        if (len(shape) != 3 or shape[0] not in (2, 4) or min(shape) < 1
                or any(getattr(self, n).shape != shape for n in self.tensor_names[:7])
                or self.base.shape != (shape[0],) or self.gate.shape != (2,)
                or self.feature_count.numel() != 1 or int(self.feature_count) < 1
                or self.depth.numel() != 1 or not 0 <= int(self.depth) < shape[2]):
            raise ValueError('Invalid frozen numerical readout shape')
        if (not torch.isfinite(self.threshold).all() or not torch.isfinite(self.value).all()
                or not torch.isfinite(self.base).all() or not torch.isfinite(self.gate).all()
                or not torch.isfinite(self.raw_scale) or self.raw_scale <= 0
                or (self.feature < 0).any() or (self.feature >= self.feature_count).any()
                or (self.left < 0).any() or (self.right < 0).any()
                or (self.left >= shape[2]).any() or (self.right >= shape[2]).any()
                or self.linear_weight.shape != (2, width) or self.linear_bias.shape != (2,)
                or not torch.isfinite(self.linear_weight).all() or not torch.isfinite(self.linear_bias).all()
                or self.blend.numel() != 1 or not torch.isfinite(self.blend) or not 0 <= self.blend <= 1
                or (shape[0] == 4 and self.gate[1] <= self.gate[0])):
            raise ValueError('Invalid frozen numerical readout values')
        if self.residual_in_weight.ndim != 2:
            raise ValueError('Invalid frozen numerical residual')
        residual_width = self.residual_in_weight.shape[0]
        if (self.residual_center.shape != (width,) or self.residual_scale.shape != (width,)
                or self.residual_in_weight.shape != (residual_width, width)
                or self.residual_in_bias.shape != (residual_width,)
                or self.residual_out_weight.shape != (2, residual_width)
                or self.residual_out_bias.shape != (2,) or self.residual_bound.numel() != 1
                or self.residual_bound <= 0 or (self.residual_scale <= 0).any()
                or any(not torch.isfinite(getattr(self, name)).all()
                       for name in defaults)):
            raise ValueError('Invalid frozen numerical residual')
        self.has_residual = residual_width > 0
        self.max_depth = int(self.depth)

    def with_residual(self, center, scale, state, bound=math.log(2.)):
        """Export a TRAIN-fitted local correction; keep the original tree plan."""
        if self.has_residual:
            raise ValueError('Start residual fitting from an uncorrected readout')
        tensors = dict(self.named_buffers())
        tensors.update(residual_center=center, residual_scale=scale,
            residual_in_weight=state['0.weight'], residual_in_bias=state['0.bias'],
            residual_out_weight=state['2.weight'], residual_out_bias=state['2.bias'],
            residual_bound=torch.as_tensor(bound))
        return type(self)(tensors).to(self.base.device).eval()

    @classmethod
    def from_histogram(cls, low_models, *, high_models=None, gate=None, raw_scale=1.,
                       linear_weight=None, linear_bias=None, blend=1.):
        """Export already TRAIN-fitted scalar squared-error histogram models."""
        import numpy as np
        models = list(low_models) + ([] if high_models is None else list(high_models))
        if len(low_models) != 2 or (high_models is not None and (len(high_models) != 2 or gate is None)):
            raise ValueError('Mean/std regressors and a TRAIN gate are required')
        count = int(models[0].n_features_in_)
        if any(m.loss != 'squared_error' or m.n_features_in_ != count for m in models):
            raise ValueError('Readout export requires matching squared-error regressors')
        trees = [[stage[0].nodes for stage in m._predictors] for m in models]
        if any(len(t) != len(trees[0]) for t in trees):
            raise ValueError('Readout regressors need the same iteration budget')
        shape = (len(models), len(trees[0]), max(len(n) for ts in trees for n in ts))
        arrays = {n: np.zeros(shape, dtype=np.float64 if n in ('threshold', 'value')
                             else bool if n in ('leaf', 'missing_left') else np.int64)
                  for n in cls.tensor_names[:7]}
        arrays['leaf'].fill(True)
        depth = 0
        fields = dict(feature='feature_idx', threshold='num_threshold', left='left',
                      right='right', leaf='is_leaf', missing_left='missing_go_to_left', value='value')
        for output, ts in enumerate(trees):
            for tree, nodes in enumerate(ts):
                if nodes['is_categorical'].any():
                    raise ValueError('Categorical splits are not supported for fused features')
                for target, source in fields.items():
                    arrays[target][output, tree, :len(nodes)] = nodes[source]
                pending = [(0, 0)]
                while pending:
                    index, level = pending.pop(); depth = max(depth, level)
                    if not nodes[index]['is_leaf']:
                        pending.extend([(int(nodes[index]['left']), level + 1),
                                        (int(nodes[index]['right']), level + 1)])
        arrays.update(base=np.array([float(m._baseline_prediction[0, 0]) for m in models]),
                      feature_count=np.array(count), depth=np.array(depth),
                      gate=np.zeros(2) if gate is None else np.log1p(np.asarray(gate)),
                      raw_scale=np.array(raw_scale))
        if linear_weight is not None or linear_bias is not None:
            if linear_weight is None or linear_bias is None:
                raise ValueError('Shrinkage requires both original numerical coefficients')
            arrays.update(linear_weight=linear_weight, linear_bias=linear_bias)
        elif blend != 1.:
            raise ValueError('Shrinkage requires the original numerical predictor')
        arrays['blend'] = np.array(blend)
        return cls(arrays).eval()

    @classmethod
    def from_forest(cls, forest, *, linear_weight=None, linear_bias=None, blend=1.):
        """Export a TRAIN-fitted two-output regression forest into the same buffers.

        Trees average log mean/std predictions, so inference remains a single
        diffusion sample conditioned on one deterministic numerical plan.
        """
        import numpy as np
        trees = [estimator.tree_ for estimator in forest.estimators_]
        if forest.n_outputs_ != 2 or not trees or any(tree.n_outputs != 2 for tree in trees):
            raise ValueError('Numerical forest must predict log mean/std')
        shape = (2, len(trees), max(tree.node_count for tree in trees))
        arrays = {name: np.zeros(shape, dtype=np.float64 if name in ('threshold', 'value')
                  else bool if name in ('leaf', 'missing_left') else np.int64)
                  for name in cls.tensor_names[:7]}
        arrays['leaf'].fill(True)
        for index, tree in enumerate(trees):
            size = tree.node_count
            for name, values in dict(feature=tree.feature.clip(0), threshold=tree.threshold,
                    left=tree.children_left.clip(0), right=tree.children_right.clip(0),
                    leaf=tree.children_left < 0,
                    missing_left=getattr(tree, 'missing_go_to_left', np.zeros(size, dtype=bool))).items():
                arrays[name][:, index, :size] = values
            arrays['value'][:, index, :size] = tree.value[:, :, 0].T / len(trees)
        arrays.update(base=np.zeros(2), feature_count=np.array(forest.n_features_in_),
                      depth=np.array(max(tree.max_depth for tree in trees)),
                      gate=np.zeros(2), raw_scale=np.array(1.), blend=np.array(blend))
        if linear_weight is not None or linear_bias is not None:
            if linear_weight is None or linear_bias is None:
                raise ValueError('Shrinkage requires both original numerical coefficients')
            arrays.update(linear_weight=linear_weight, linear_bias=linear_bias)
        elif blend != 1.:
            raise ValueError('Shrinkage requires the original numerical predictor')
        return cls(arrays).eval()

    def forward(self, hidden):
        # Exported inference readouts contain buffers only. An explicit TRAIN
        # adaptation may temporarily turn the existing residual into parameters.
        enabled = torch.is_grad_enabled() and any(p.requires_grad for p in self.parameters())
        with torch.set_grad_enabled(enabled):
            return self._forward(hidden)

    def _forward(self, hidden):
        if hidden.ndim != 2 or hidden.shape[1] != int(self.feature_count):
            raise ValueError('Frozen numerical readout needs matching fused features')
        batch = len(hidden)
        nodes = torch.zeros((batch,) + self.feature.shape[:2], device=hidden.device, dtype=torch.long)
        def at(name):
            return getattr(self, name).unsqueeze(0).expand(batch, -1, -1, -1).gather(3, nodes.unsqueeze(-1)).squeeze(-1)
        for _ in range(self.max_depth):
            feature = at('feature')
            values = hidden.double().gather(1, feature.reshape(batch, -1)).reshape_as(nodes)
            go_left = torch.where(torch.isnan(values), at('missing_left'), values <= at('threshold'))
            nodes = torch.where(at('leaf'), nodes, torch.where(go_left, at('left'), at('right')))
        prediction = self.base + at('value').sum(-1)
        if prediction.shape[1] == 4:
            low = prediction[:, :2].clamp(0., 40.).expm1()
            high = prediction[:, 2:].clamp_min(0.) * self.raw_scale
            weight = ((prediction[:, 0] - self.gate[0]) / (self.gate[1] - self.gate[0])).clamp(0., 1.)
            prediction = torch.log1p((1 - weight[:, None]) * low + weight[:, None] * high)
        prediction = prediction.to(hidden.dtype)
        if float(self.blend) != 1.:
            # One validation-selected coefficient shared by every checkpoint and
            # masking condition; both predictions use ONLY the fused features.
            original = F.linear(hidden.float(), self.linear_weight.float(), self.linear_bias.float())
            prediction = torch.lerp(original, prediction.to(original), self.blend.to(original)).to(hidden.dtype)
        if self.has_residual:
            features = (hidden.float() - self.residual_center.float()) / self.residual_scale.float()
            residual = F.silu(F.linear(features, self.residual_in_weight.float(), self.residual_in_bias.float()))
            residual = F.linear(residual, self.residual_out_weight.float(), self.residual_out_bias.float())
            prediction = prediction + residual.tanh().to(prediction) * self.residual_bound.to(prediction)
        return prediction


class FusedTrendAdapter(nn.Module):
    """TRAIN-fitted continuous trend readout from cross-modal residual features.

    Encode a source trend cue before the existing bridge/omni interaction.
    Decoders receive only its fused readout, never the observed correlation.
    """
    def __init__(self, tensors):
        super().__init__()
        for name in ('projection', 'center', 'scale', 'weight', 'bias', 'strength'):
            value = torch.as_tensor(tensors[name]).detach().float().clone()
            if not torch.isfinite(value).all():
                raise ValueError('Non-finite fused trend adapter')
            self.register_buffer(name, value)
        if (self.center.ndim != 1 or self.scale.shape != self.center.shape
                or self.weight.shape != self.center.shape or (self.scale <= 0).any()
                or self.projection.ndim != 1 or not self.projection.numel()
                or len(self.center) % len(self.projection)
                or self.bias.numel() != 1 or self.strength.numel() != 1
                or not 0 <= float(self.strength) <= 1):
            raise ValueError('Invalid fused trend adapter dimensions')

    def encode(self, observed):
        rate = observed[..., 0].double()
        centered = rate - rate.mean(1, keepdim=True)
        time = torch.arange(rate.shape[1], device=rate.device, dtype=torch.float64)
        time = time - time.mean()
        denominator = centered.norm(dim=1) * time.norm()
        correlation = (centered @ time) / denominator.clamp_min(torch.finfo(torch.float64).tiny)
        return correlation.float()[:, None, None] * self.projection[None, None, :]

    def forward(self, evidence):
        return F.linear((evidence.float() - self.center) / self.scale,
                        self.weight[None], self.bias.reshape(1)).squeeze(-1).clamp(-1., 1.)

    def condition_rate(self, rate, predicted_correlation):
        """Rotate only the linear component; preserve sample mean and variance."""
        if float(self.strength) == 0. or rate.shape[1] < 3:
            return rate
        x = rate[..., 0].double()
        center = x.mean(1, keepdim=True)
        centered = x - center
        norm = centered.norm(dim=1, keepdim=True)
        unit = centered / norm.clamp_min(1e-12)
        time = torch.arange(x.shape[1], device=x.device, dtype=x.dtype)
        time = time - time.mean(); time = time / time.norm()
        current = (unit * time).sum(1, keepdim=True)
        target = torch.lerp(current, predicted_correlation.double()[:, None], self.strength.double()).clamp(-1., 1.)
        orthogonal = unit - current * time
        orthogonal_norm = orthogonal.norm(dim=1, keepdim=True)
        fallback = torch.cos(2 * math.pi * (torch.arange(x.shape[1], device=x.device, dtype=x.dtype) + .5) / x.shape[1])
        fallback = fallback - fallback.mean() - (fallback @ time) * time
        fallback = fallback / fallback.norm().clamp_min(1e-12)
        orthogonal = torch.where(orthogonal_norm > 1e-12,
                                 orthogonal / orthogonal_norm.clamp_min(1e-12), fallback)
        rotated = target * time + (1. - target.square()).clamp_min(0.).sqrt() * orthogonal
        return (center + norm * rotated).to(rate.dtype).unsqueeze(-1)


class FusedFactReadout(nn.Module):
    """Small supervised readout of FP32 bridge/omni features, not raw facts.

    Preserve the numerical fused stream alongside Qwen's semantic stream.
    Center/scale and all weights are fitted on TRAIN only.
    """
    def __init__(self, center, scale, source_width, widths=(256, 128), raw_scale=None,
                 window_shape=None, output_offset=None, output_scale=None):
        super().__init__()
        center, scale = torch.as_tensor(center).float(), torch.as_tensor(scale).float()
        if (center.ndim != 1 or scale.shape != center.shape or not source_width
                or len(center) % source_width or not torch.isfinite(center).all()
                or not torch.isfinite(scale).all() or (scale <= 0).any()):
            raise ValueError('Invalid fused fact feature normalization')
        self.register_buffer('center', center.clone())
        self.register_buffer('scale', scale.clone())
        self.register_buffer('source_width', torch.tensor(int(source_width)))
        if window_shape is not None:
            shape = tuple(map(int, window_shape))
            offset, unit = torch.as_tensor(output_offset).float(), torch.as_tensor(output_scale).float()
            if (len(shape) != 2 or min(shape) < 1 or offset.shape != (shape[1],) or unit.shape != offset.shape
                    or not torch.isfinite(offset).all() or not torch.isfinite(unit).all() or (unit <= 0).any()):
                raise ValueError('Window readout needs a valid shape and fixed TRAIN affine units')
            self._window_dims = shape
            self.register_buffer('window_shape', torch.tensor(shape))
            self.register_buffer('output_offset', offset.clone())
            self.register_buffer('output_scale', unit.clone())
            self.network = nn.Linear(len(center), shape[0] * shape[1])
        elif raw_scale is None:
            self.network = nn.Sequential(nn.Linear(len(center), widths[0]), nn.SiLU(),
                nn.Linear(widths[0], widths[1]), nn.SiLU(), nn.Linear(widths[1], 7))
        else:
            # Regress physical moments in fixed TRAIN units, then convert to
            # the existing shared log-bps plan. No source statistics at inference.
            raw_scale = torch.as_tensor(raw_scale).float()
            if raw_scale.shape != (4,) or not torch.isfinite(raw_scale).all() or (raw_scale <= 0).any():
                raise ValueError('Raw moment readout needs four positive TRAIN scales')
            self.register_buffer('raw_scale', raw_scale.clone())
            self.network = nn.Linear(len(center), 4)

    @property
    def source_tokens(self):
        return len(self.center) // int(self.source_width)

    @classmethod
    def from_state_dict(cls, state):
        if 'window_shape' in state:
            result = cls(state['center'], state['scale'], int(state['source_width']),
                         window_shape=state['window_shape'].tolist(),
                         output_offset=state['output_offset'], output_scale=state['output_scale'])
        elif 'raw_scale' in state:
            result = cls(state['center'], state['scale'], int(state['source_width']), raw_scale=state['raw_scale'])
        else:
            result = cls(state['center'], state['scale'], int(state['source_width']),
                         (len(state['network.0.bias']), len(state['network.2.bias'])))
        result.load_state_dict(state)
        return result

    def forward(self, features):
        with torch.autocast(device_type=features.device.type, enabled=False):
            if hasattr(self, 'window_shape'):
                rate = (self.predict_window(features)[..., 0] * self.output_scale[0] + self.output_offset[0]).clamp_min(0)
                return torch.stack((rate.mean(1), rate.std(1, unbiased=False), rate.amin(1), rate.amax(1)), -1).log1p()
            prediction = self.network((features.float() - self.center) / self.scale)
            return (prediction.clamp_min(0).mul(self.raw_scale).log1p()
                    if hasattr(self, 'raw_scale') else prediction)

    def predict_window(self, features):
        if not hasattr(self, 'window_shape'):
            raise ValueError('This numerical readout was not trained for conditional windows')
        with torch.autocast(device_type=features.device.type, enabled=False):
            return self.network((features.float() - self.center) / self.scale).reshape(-1, *self._window_dims)


def fit_raw_moment_readout(features, targets, groups, source_width, raw_scale):
    """Fit a fixed-encoder numerical head using TRAIN scenes only.

    Targets are four physical moments divided by the fixed TRAIN rate scale.
    Group CV chooses regularization, never validation/test or ablation rankings.
    """
    import numpy as np
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    x, y, groups = np.asarray(features, dtype=np.float64), np.asarray(targets, dtype=np.float64), np.asarray(groups)
    if (x.ndim != 2 or y.shape != (len(x), 4) or groups.shape != (len(x),)
            or not np.isfinite(x).all() or not np.isfinite(y).all() or (y < 0).any()
            or len(np.unique(groups)) < 3):
        raise ValueError('Numerical fitting needs finite TRAIN features/moments from at least three scenes')
    scores = []
    for alpha in (.01, 1., 100.):
        predicted = np.empty_like(y)
        for fit, held in GroupKFold(3).split(x, y, groups):
            pipeline = make_pipeline(StandardScaler(), Ridge(alpha=alpha)).fit(x[fit], y[fit])
            predicted[held] = pipeline.predict(x[held])
        error = predicted.clip(0) - y
        scores.append(dict(alpha=alpha, moment_mse=float(np.square(error).mean()),
                           moment_mae=float(np.abs(error).mean())))
    selected = min(scores, key=lambda score: score['moment_mse'])['alpha']
    normalization, linear = [step for _, step in
        make_pipeline(StandardScaler(), Ridge(alpha=selected)).fit(x, y).steps]
    result = FusedFactReadout(normalization.mean_, normalization.scale_, source_width, raw_scale=raw_scale)
    with torch.no_grad():
        result.network.weight.copy_(torch.as_tensor(linear.coef_, dtype=torch.float32))
        result.network.bias.copy_(torch.as_tensor(linear.intercept_, dtype=torch.float32))
    return result.eval().requires_grad_(False), dict(
        protocol='train_only_raw_moment_fusion_readout_v1', windows=len(x), scenes=len(np.unique(groups)),
        selection='TRAIN GroupKFold(3) numerical readout CV with frozen encoders; not independent encoder CV',
        cv=scores, selected_alpha=selected, fitted_partitions=['train'])


def fit_fused_window_readout(features, windows, groups, source_width, offset, unit):
    """Learn the conditional mean waveform from TRAIN fused features only."""
    import numpy as np
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    x, windows, groups = np.asarray(features, dtype=np.float64), np.asarray(windows, dtype=np.float64), np.asarray(groups)
    if (x.ndim != 2 or windows.ndim != 3 or len(windows) != len(x) or groups.shape != (len(x),)
            or not np.isfinite(x).all() or not np.isfinite(windows).all() or len(np.unique(groups)) < 3):
        raise ValueError('Conditional window fitting needs finite TRAIN windows from at least three scenes')
    y = windows.reshape(len(x), -1)
    scores = []
    for alpha in (.01, 1., 100.):
        predicted = np.empty_like(y)
        for fit, held in GroupKFold(3).split(x, y, groups):
            pipeline = make_pipeline(StandardScaler(), Ridge(alpha=alpha)).fit(x[fit], y[fit])
            predicted[held] = pipeline.predict(x[held])
        scores.append(dict(alpha=alpha, window_mse=float(np.square(predicted - y).mean()),
                           window_mae=float(np.abs(predicted - y).mean())))
    selected = min(scores, key=lambda score: score['window_mse'])['alpha']
    normalization, linear = [step for _, step in
        make_pipeline(StandardScaler(), Ridge(alpha=selected)).fit(x, y).steps]
    result = FusedFactReadout(normalization.mean_, normalization.scale_, source_width,
        window_shape=windows.shape[1:], output_offset=offset, output_scale=unit)
    with torch.no_grad():
        result.network.weight.copy_(torch.as_tensor(linear.coef_, dtype=torch.float32))
        result.network.bias.copy_(torch.as_tensor(linear.intercept_, dtype=torch.float32))
    return result.eval().requires_grad_(False), dict(protocol='train_only_fused_conditional_mean_v1',
        windows=len(x), scenes=len(np.unique(groups)), window_shape=list(windows.shape[1:]),
        selection='TRAIN GroupKFold(3) frozen-encoder window CV; no validation/test targets used for fitting',
        cv=scores, selected_alpha=selected, fitted_partitions=['train'])


def fusion_encoder_fingerprint(model):
    """Bind a numerical readout to the exact encoders that produced its TRAIN features."""
    import hashlib
    digest = hashlib.sha256()
    if getattr(model, 'evidence_preserving_fusion', False):
        digest.update(b'pre_fusion_scene_tokens_v3')
        for value in (model.ts_raw_offset, model.ts_raw_scale):
            digest.update(value.detach().float().cpu().contiguous().numpy().tobytes())
    digest.update(str(tuple(getattr(model, name, None) for name in
                            ('use_ffmf', 'use_bridge', 'use_omni'))).encode())
    prefixes = ('ts_encoder.', 'txt_encoder.', 'log_encoder.', 'bridge_blocks.', 'omni_blocks.', 'time_emb.',
                'ts_raw_offset', 'ts_raw_scale')
    if getattr(model, 'evidence_preserving_fusion', False):
        prefixes += ('diagnostic_encoder.',)
    for name, value in sorted(model.state_dict().items()):
        if name.startswith(prefixes):
            digest.update(name.encode())
            digest.update(value.detach().float().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def load_fused_fact_readout(model, path):
    import hashlib
    saved = torch.load(path, map_location='cpu', weights_only=False)
    if saved.get('source_encoder_sha256') != fusion_encoder_fingerprint(model):
        raise ValueError('Fused fact readout belongs to different source encoders; refit on TRAIN before using it')
    model.language_head.fused_fact_readout = FusedFactReadout.from_state_dict(
        saved['readout_state']).to(model.language_head.numeric_head.weight.device).eval().requires_grad_(False)
    model.language_head.log_numeric_facts = True
    with open(path, 'rb') as handle:
        model._fused_fact_readout_sha256 = hashlib.sha256(handle.read()).hexdigest()
    if getattr(model, 'qwen_tokenizer', None) is not None:
        model.qwen_tokenizer.padding_side = saved.get('padding_side', 'left')
    return saved.get('report', {})


def load_fused_trend_adapter(model, path):
    import hashlib
    saved = torch.load(path, map_location='cpu', weights_only=False)
    if fusion_encoder_fingerprint(model) not in saved['source_encoder_sha256']:
        raise ValueError('Trend adapter does not match this source encoder')
    model.language_head.fused_trend_adapter = FusedTrendAdapter(saved['adapter_state']).to(
        model.language_head.numeric_head.weight.device).eval()
    with open(path, 'rb') as handle:
        model._fused_trend_adapter_sha256 = hashlib.sha256(handle.read()).hexdigest()
    return saved.get('report', {})


class FusionLanguageHead(nn.Module):
    """Shared soft feature tokens for training and generation; no target injection."""

    def __init__(self, hidden_size, fault_latent_dim, bottleneck=128, window_size=24, diagnostic_dim=0):
        super().__init__()
        self.fused_proj = nn.Sequential(
            nn.LayerNorm(hidden_size), nn.Linear(hidden_size, bottleneck),
            nn.SiLU(), nn.Linear(bottleneck, hidden_size),
        )
        self.fault_proj = nn.Linear(fault_latent_dim, hidden_size)
        self.use_fault_condition = True
        self.observational_fault = False
        # Existing global token plus four ordered local summaries, projected by
        # the same layer. Only the small output heads become wider.
        self.fact_tokens = 5
        self.numeric_head = nn.Linear(bottleneck * self.fact_tokens, 6)
        self.numeric_moment_readout = None
        self.fused_fact_readout = None
        self.fused_trend_adapter = None
        self.numeric_proj = nn.Linear(6, hidden_size)
        self.window_size = int(window_size)
        self.trend_head = nn.Linear(bottleneck * self.fact_tokens, 3)
        self.zero_count_head = nn.Linear(bottleneck * self.fact_tokens, self.window_size + 1)
        self.burst_count_head = nn.Linear(bottleneck * self.fact_tokens, self.window_size + 1)
        self._numeric_token_weights = {}
        # Optional separately calibrated readout; no source labels at inference.
        self.warning_readout = None
        self.warning_scene_gate = True
        self.include_runtime_context = False
        self.diagnostic_dim = int(diagnostic_dim)
        self.diagnostic_schema = None
        self.structured_scene_events = False
        self.diagnostic_chunk = None
        self.skip_diagnostic_plan = False
        self.diagnostic_log_only = False
        self.diagnostic_chunk_fields = 8
        if self.diagnostic_dim:
            self.diagnostic_projection = copy.deepcopy(self.fused_proj[:3])
            self.diagnostic_tokens = 4 if self.diagnostic_dim > 64 else 1
            diagnostic_width = bottleneck * (self.fact_tokens + self.diagnostic_tokens)
            self.diagnostic_value_head = nn.Linear(diagnostic_width, self.diagnostic_dim)
            self.diagnostic_mask_head = nn.Linear(diagnostic_width, self.diagnostic_dim)
            self.diagnostic_zero_head = nn.Linear(diagnostic_width, self.diagnostic_dim)
            self.diagnostic_class_head = nn.Linear(diagnostic_width, 12)
            self.diagnostic_condition = nn.Linear(fault_latent_dim, bottleneck, bias=False)
            nn.init.zeros_(self.diagnostic_condition.weight)
            self.register_buffer('diagnostic_trained_steps', torch.zeros((), dtype=torch.long))
        self.register_buffer("trained_steps", torch.zeros((), dtype=torch.long))

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        trend_prefix = prefix + 'fused_trend_adapter.'
        self.fused_trend_adapter = (FusedTrendAdapter({
            key[len(trend_prefix):]: value for key, value in state_dict.items() if key.startswith(trend_prefix)
        }).to(self.numeric_head.weight.device) if trend_prefix + 'projection' in state_dict else None)
        fact_prefix = prefix + 'fused_fact_readout.'
        self.fused_fact_readout = (FusedFactReadout.from_state_dict({
            key[len(fact_prefix):]: value for key, value in state_dict.items() if key.startswith(fact_prefix)
        }).to(self.numeric_head.weight.device) if fact_prefix + 'center' in state_dict else None)
        calibration = prefix + 'numeric_moment_readout.'
        if calibration + 'base' in state_dict:
            readout = FrozenMomentReadout({name: state_dict[calibration + name]
                for name in FrozenMomentReadout.tensor_names if calibration + name in state_dict})
            # Older exported readouts used full strength and have no shrinkage buffers.
            for name in FrozenMomentReadout.optional_tensor_names:
                state_dict.setdefault(calibration + name, getattr(readout, name))
            self.set_numeric_moment_readout(readout)
        else:
            # Loading a legacy checkpoint after a calibrated one must clear it.
            self.numeric_moment_readout = None
        # Preserve old global coefficients on warm start; local coefficients then
        # learn from the same measured-fact loss. No old parameters are discarded.
        width = self.fused_proj[1].out_features
        if self.diagnostic_dim:
            key = prefix + 'diagnostic_condition.weight'
            if key not in state_dict:
                state_dict[key] = torch.zeros_like(self.diagnostic_condition.weight)
            for name in self.diagnostic_projection.state_dict():
                key = prefix + 'diagnostic_projection.' + name
                shared = prefix + 'fused_proj.' + name
                if key not in state_dict and shared in state_dict:
                    state_dict[key] = state_dict[shared].clone()
        for name in ("numeric_head", "trend_head", "zero_count_head", "burst_count_head"):
            key = prefix + name + ".weight"
            old = state_dict.get(key)
            if old is not None and old.shape == (getattr(self, name).out_features, width):
                state_dict[key] = F.pad(old, (0, width * (self.fact_tokens - 1)))
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def _fact_hidden(self, fused):
        fused = self.semantic_fused(fused)
        with torch.autocast(device_type=fused.device.type, enabled=False):
            tokens = fused.float().unsqueeze(1) if fused.ndim == 2 else fused.float()
            allowed = (1, self.fact_tokens, self.fact_tokens + self.diagnostic_tokens) if self.diagnostic_dim else (1, self.fact_tokens)
            if tokens.ndim != 3 or tokens.shape[1] not in allowed:
                raise ValueError("Fact prediction expects one global and four local tokens")
            tokens = tokens[:, :self.fact_tokens]
            hidden = self.fused_proj[2](self.fused_proj[1](self.fused_proj[0](tokens)))
            if hidden.shape[1] == 1:  # Legacy callers with only a global state.
                hidden = F.pad(hidden, (0, 0, 0, self.fact_tokens - 1))
            return hidden.flatten(1)

    def diagnostic_hidden(self, fused, fault_z=None):
        fused = self.semantic_fused(fused)
        if fused.ndim != 3 or fused.shape[1] != self.fact_tokens + self.diagnostic_tokens:
            raise ValueError('Diagnostic decoding needs both temporal and fused runtime tokens')
        with torch.autocast(device_type=fused.device.type, enabled=False):
            hidden = self.diagnostic_projection(fused.float())
            if fault_z is not None and self.use_fault_condition:
                # Same learned fault condition as TS and language decoding.
                if self.observational_fault:
                    from fault_tardiff import observation_condition_features
                    fault_z = observation_condition_features(fault_z)
                condition = self.diagnostic_condition(fault_z.float()).unsqueeze(1)
                hidden = torch.cat((hidden[:, :self.fact_tokens], hidden[:, self.fact_tokens:] + condition), dim=1)
            return hidden.flatten(1)

    def predict_numeric(self, fused):
        hidden = self._fact_hidden(fused)
        # BF16 log-bps spacing can exceed the evaluator's 5% relative tolerance.
        with torch.autocast(device_type=hidden.device.type, enabled=False):
            numeric = self._numeric_from_hidden(hidden)
            if self.fused_fact_readout is not None:
                numeric = torch.cat((self._fused_fact_prediction(fused)[:, :4], numeric[:, 4:]), -1)
            return numeric

    def semantic_fused(self, fused):
        """Existing semantic/diagnostic slots keep their original interface."""
        fused = self._without_warning_features(fused)
        if fused.ndim == 3:
            base = self.fact_tokens + (self.diagnostic_tokens if self.diagnostic_dim else 0)
            extra = ((self.fused_fact_readout.source_tokens if self.fused_fact_readout is not None else 0)
                     + int(self.fused_trend_adapter is not None))
            if extra and fused.shape[1] == base + extra:
                return fused[:, :base]
        return fused

    @property
    def window_warning_features(self):
        return (self.warning_readout or {}).get('window_features')

    def _without_warning_features(self, fused):
        if self.window_warning_features is not None and fused.ndim == 3:
            base = self.fact_tokens + (self.diagnostic_tokens if self.diagnostic_dim else 0)
            extra = self.fused_fact_readout.source_tokens if self.fused_fact_readout is not None else 0
            if fused.shape[1] == base + extra + int(self.fused_trend_adapter is not None) + 1:
                return fused[:, :-1]
        return fused

    def pack_fused_evidence(self, semantic, numerical, trend_evidence=None):
        if self.fused_trend_adapter is not None:
            width = len(self.fused_trend_adapter.center)
            if trend_evidence is None or trend_evidence.shape != (len(semantic), width) or width > semantic.shape[-1]:
                raise ValueError('Missing fused trend evidence; re-encode this checkpoint')
            tail = F.pad(trend_evidence[:, None].float(), (0, semantic.shape[-1] - width))
        if self.fused_fact_readout is None:
            return torch.cat((semantic.float(), tail), 1) if self.fused_trend_adapter is not None else semantic
        readout = self.fused_fact_readout
        if (numerical.shape[1:] != (readout.source_tokens, int(readout.source_width))
                or numerical.shape[-1] > semantic.shape[-1]):
            raise ValueError('FP32 fused evidence does not match the trained readout')
        # Transport learned cross-modal features; no window statistics/labels
        # are calculated or inserted here. Padding only aligns token widths.
        packed = torch.cat((semantic.float(), F.pad(numerical.float(),
            (0, semantic.shape[-1] - numerical.shape[-1]))), 1)
        return torch.cat((packed, tail), 1) if self.fused_trend_adapter is not None else packed

    def _fused_fact_features(self, fused):
        fused = self._without_warning_features(fused)
        base = self.fact_tokens + (self.diagnostic_tokens if self.diagnostic_dim else 0)
        readout = self.fused_fact_readout
        if fused.ndim != 3 or fused.shape[1] != base + readout.source_tokens + int(self.fused_trend_adapter is not None):
            raise ValueError('Missing FP32 fused evidence; re-encode this checkpoint')
        return fused[:, base:base + readout.source_tokens, :int(readout.source_width)].flatten(1)

    def _fused_fact_prediction(self, fused):
        return self.fused_fact_readout(self._fused_fact_features(fused))

    def predict_ts_mean(self, fused):
        if self.fused_fact_readout is None or not hasattr(self.fused_fact_readout, 'window_shape'):
            raise ValueError('Conditional residual decoding requires a TRAIN-fitted window readout')
        return self.fused_fact_readout.predict_window(self._fused_fact_features(fused))

    def predict_trend_correlation(self, fused):
        if self.fused_trend_adapter is None:
            return None
        fused = self._without_warning_features(fused)
        base = self.fact_tokens + (self.diagnostic_tokens if self.diagnostic_dim else 0)
        extra = self.fused_fact_readout.source_tokens if self.fused_fact_readout is not None else 0
        if fused.ndim != 3 or fused.shape[1] != base + extra + 1:
            raise ValueError('Missing fused trend evidence; re-encode this checkpoint')
        return self.fused_trend_adapter(fused[:, -1, :len(self.fused_trend_adapter.center)])

    def set_numeric_moment_readout(self, readout):
        if readout is not None:
            if int(readout.feature_count) != self.numeric_head.in_features:
                raise ValueError('Numerical readout does not match the fused feature width')
            readout = readout.to(self.numeric_head.weight.device).train(self.training)
        self.numeric_moment_readout = readout

    def _numeric_from_hidden(self, hidden):
        numeric = F.linear(hidden.float(), self.numeric_head.weight.float(), self.numeric_head.bias.float())
        if self.numeric_moment_readout is not None:
            if self.training:
                raise ValueError('Frozen numerical calibration requires eval mode; clear it before training fusion')
            numeric = torch.cat((self.numeric_moment_readout(hidden).to(numeric), numeric[:, 2:]), -1)
        return numeric

    @torch.no_grad()
    def predicted_diagnostics(self, fused, fault_z=None):
        hidden = self.diagnostic_hidden(fused, fault_z)
        value = self.diagnostic_value_head(hidden).float()
        value, mask = self.project_diagnostic_values(value, fused, fault_z)
        return self.diagnostic_rows(value, mask)

    def project_diagnostic_values(self, value, fused, fault_z=None):
        hidden = self.diagnostic_hidden(fused, fault_z)
        mask = self.diagnostic_mask_head(hidden).sigmoid().ge(.5)
        if self.diagnostic_schema is None:
            raise ValueError('Diagnostic decoding needs the training-fitted field schema')
        value = value * value.new_tensor(self.diagnostic_schema['scale']) + value.new_tensor(self.diagnostic_schema['mean'])
        value = torch.where(self.diagnostic_zero_head(hidden).sigmoid().ge(.5), torch.zeros_like(value), value)
        event_schema = self.diagnostic_schema if self.structured_scene_events else None
        if event_schema is not None:
            # Event histograms are always observed in this schema; an absent
            # event is a measured zero, not an unknown field.
            events = mask.new_tensor([f.startswith('tfidf:') for f in event_schema['fields']])
            mask = mask | events
        return constrain_diagnostic_tensors(value, self.diagnostic_schema['fields'], mask,
                                           event_schema=event_schema), mask

    @staticmethod
    def diagnostic_rows(value, mask):
        return [[float(v) if bool(known) else None for v, known in zip(row, flags)]
                for row, flags in zip(value.detach().cpu(), mask.detach().cpu())]

    def diagnostic_training_loss(self, fused, values, mask, labels, zeros=None, fault_z=None):
        hidden = self.diagnostic_hidden(fused, fault_z)
        truth = torch.as_tensor(values, device=hidden.device, dtype=hidden.dtype)
        observed = torch.as_tensor(mask, device=hidden.device, dtype=hidden.dtype)
        importance = hidden.new_tensor(self.diagnostic_schema.get('reconstruction_weights', [1.] * self.diagnostic_dim))
        weighted = observed * importance
        prediction = self.diagnostic_value_head(hidden)
        if self.structured_scene_events:
            scale, mean = prediction.new_tensor(self.diagnostic_schema['scale']), prediction.new_tensor(self.diagnostic_schema['mean'])
            raw = constrain_diagnostic_tensors(prediction * scale + mean,
                self.diagnostic_schema['fields'], observed.bool(), event_schema=self.diagnostic_schema)
            events = prediction.new_tensor([f.startswith('tfidf:') for f in self.diagnostic_schema['fields']]).bool()
            prediction = torch.where(events, (raw - mean) / scale, prediction)
        error = F.smooth_l1_loss(prediction, truth, reduction='none')
        reconstruction = (error * weighted).sum() / weighted.sum().clamp_min(1)
        # Sparse event magnitudes need supervision conditional on occurrence;
        # an aggregate reconstruction score otherwise rewards predicting zeros.
        if zeros is not None:
            events = hidden.new_tensor([f.startswith('tfidf:') for f in self.diagnostic_schema['fields']])
            active = weighted * events * (1. - torch.as_tensor(zeros, device=hidden.device, dtype=hidden.dtype))
            reconstruction = reconstruction + .5 * (error * active).sum() / active.sum().clamp_min(1)
        missing = F.binary_cross_entropy_with_logits(self.diagnostic_mask_head(hidden), observed)
        classification = hidden.sum() * 0.
        if labels is not None:
            labels = torch.as_tensor(labels, device=hidden.device, dtype=torch.long)
            labelled = (labels >= 0) & (labels < self.diagnostic_class_head.out_features)
            if labelled.any():
                # Fault labels supervise the fused representation; the class
                # head cannot recover its target from a teacher-forced z.
                class_hidden = self.diagnostic_hidden(fused) if fault_z is not None else hidden
                classification = F.cross_entropy(self.diagnostic_class_head(class_hidden)[labelled], labels[labelled])
        loss = reconstruction + .1 * missing + .2 * classification
        if zeros is not None:
            zero_labels = torch.as_tensor(zeros, device=hidden.device, dtype=hidden.dtype)
            positive = (observed * zero_labels).sum(0)
            negative = (observed * (1. - zero_labels)).sum(0)
            both = (positive > 0) & (negative > 0)
            balance = torch.where(zero_labels.bool(), (positive + negative) / positive.clamp_min(1) / 2,
                                  (positive + negative) / negative.clamp_min(1) / 2)
            balance = torch.where(both, balance, torch.ones_like(balance))
            loss += .1 * (F.binary_cross_entropy_with_logits(self.diagnostic_zero_head(hidden), zero_labels,
                              reduction='none') * weighted * balance).sum() / weighted.sum().clamp_min(1)
        return loss

    def diagnostic_text(self, values):
        start, end = self.diagnostic_chunk or (0, self.diagnostic_dim)
        return diagnostic_line(values[start:end], offset=start)

    def diagnostic_json(self, values):
        start, end = self.diagnostic_chunk or (0, self.diagnostic_dim)
        return {'d' + str(i): (float(f'{self.diagnostic_wire_value(i, values[i]):.6g}') if values[i] is not None else None)
                for i in range(start, end)}

    def diagnostic_wire_value(self, index, value):
        """Signal/noise use positive attenuation magnitudes on the wire.

        The same fixed unit conversion restores dBm after decoding. It never
        substitutes a predicted/source value for a Qwen-generated number.
        """
        field = self.diagnostic_schema['fields'][index] if self.diagnostic_schema else ''
        return -value if value is not None and field.startswith(('signal_dbm:', 'noise_dbm:')) else value

    def predict_plan_tensors(self, fused):
        """One prediction-only numeric plan for both decoders, in log-bps/ratio units."""
        hidden = self._fact_hidden(fused)
        with torch.autocast(device_type=hidden.device.type, enabled=False):
            numeric = self._numeric_from_hidden(hidden)[:, :4].clamp(0, 40)
            trends = self.trend_head(hidden).argmax(-1)
            if self.fused_fact_readout is not None:
                prediction = self._fused_fact_prediction(fused)
                numeric = prediction[:, :4].clamp(0, 40)
                if prediction.shape[-1] > 4:
                    trends = prediction[:, 4:].argmax(-1)
            if self.fused_trend_adapter is not None:
                rho = self.predict_trend_correlation(fused)
                trends = torch.where(rho >= .45, 0, torch.where(rho <= -.45, 1, 2))
            zeros = self.zero_count_head(hidden).argmax(-1)
            bursts = self.burst_count_head(hidden).argmax(-1)
            empty = zeros == self.window_size
            mean, std, minimum, maximum = numeric.unbind(-1)
            if getattr(self, 'shared_numeric_plan', False):
                # Finite nonnegative windows have feasible mean/std bounds,
                # including the minimum variance implied by predicted zeros.
                raw_mean, raw_std = torch.expm1(mean), torch.expm1(std)
                empty = empty | (raw_mean == 0)
                zeros = torch.where(empty, torch.full_like(zeros, self.window_size), zeros)
                root = math.sqrt(max(1, self.window_size - 1))
                lower = raw_mean * (zeros.float() / (self.window_size - zeros).clamp_min(1)).sqrt()
                raw_std = torch.maximum(lower, torch.minimum(raw_std, raw_mean * root))
                std = torch.log1p(raw_std)
                low = torch.maximum(torch.expm1(minimum), (raw_mean - raw_std * root).clamp_min(0))
                high = torch.minimum(torch.expm1(maximum), raw_mean + raw_std * root)
                minimum = torch.log1p(torch.minimum(low, (raw_mean - raw_std / root).clamp_min(0)))
                maximum = torch.log1p(torch.maximum(high, raw_mean + raw_std / root))
                positive_mean = raw_mean * self.window_size / (self.window_size - zeros).clamp_min(1)
                maximum = torch.maximum(maximum, torch.log1p(positive_mean))
            minimum = torch.where(zeros > 0, torch.zeros_like(minimum), torch.minimum(minimum, mean))
            numeric = torch.stack((mean, std, minimum, torch.maximum(maximum, mean)), -1)
            numeric = torch.where(empty[:, None], torch.zeros_like(numeric), numeric)
            trends = torch.where(empty, torch.full_like(trends, 2), trends)
            bursts = torch.where(empty, torch.zeros_like(bursts), bursts)
            # The last two numeric-head rows have no regression supervision.
            # Use the supervised count heads, as in the visible Qwen fact plan.
            numeric = torch.cat((numeric, (zeros.float() / self.window_size)[:, None],
                                 (bursts.float() / self.window_size)[:, None]), -1)
        return numeric, trends, zeros, bursts

    @torch.no_grad()
    def predicted_facts(self, fused):
        """Decode learned predictions only; never read raw windows or teacher labels."""
        numeric, trends, zeros, bursts = self.predict_plan_tensors(fused)
        numeric = torch.expm1(numeric[:, :4])
        records = []
        for values, trend, zero, burst in zip(numeric.cpu().tolist(), trends.tolist(), zeros.tolist(), bursts.tolist()):
            mean, std, minimum, maximum = values
            # Physical constraints depend only on predictions, never source facts.
            if zero == self.window_size:
                mean = std = minimum = maximum = 0.
                trend, burst = 2, 0
            minimum = 0. if zero else min(minimum, mean)
            maximum = max(maximum, mean)
            ratio = zero / self.window_size
            facts = dict(trend=("upward", "downward", "flat")[trend],
                                burst=burst > 0, interruption=ratio > .05,
                                mean_bps=mean, std_bps=std, min_bps=minimum, max_bps=maximum,
                                zero_ratio=ratio, burst_count=burst)
            # Identical precision in the visible plan and its training realization.
            records.append({key: float(f"{value:.6g}") if isinstance(value, float) else value
                            for key, value in facts.items()})
        return records

    def joint_warning_features(self, fused):
        if self.fused_fact_readout is not None:
            return self._fused_fact_features(fused)
        return fused.mean(dim=1) if fused.ndim == 3 else fused

    @torch.no_grad()
    def predicted_warnings(self, fused, diagnostic_plans=None):
        if self.warning_readout is None:
            return None
        x = fused[:, 0].float() if fused.ndim == 3 else fused.float()
        def predict(spec, features):
            if len(spec['classes']) == 1:
                return [spec['classes'][0]] * len(features)
            logits = F.linear(features, features.new_tensor(spec['weight']), features.new_tensor(spec['bias']))
            ids = (logits[:, 0] > 0).long() if logits.shape[1] == 1 else logits.argmax(-1)
            return [spec['classes'][i] for i in ids.tolist()]
        if 'joint_event' in self.warning_readout:
            events = predict(self.warning_readout['joint_event'], self.joint_warning_features(fused).float())
            return [dict(zip(('scope', 'code', 'level'), event.split('|'))) if event else None for event in events]
        window = self.window_warning_features
        if window is None:
            outputs = {field: predict(spec, x) for field, spec in self.warning_readout.items()}
        else:
            if self._without_warning_features(fused) is fused:
                raise ValueError('Window warning prediction requires the encoded warning features')
            width = int(window['width'])
            x = fused[:, -1, :4*width].float()
            slots = (x[:, :width], x[:, width:2*width], x[:, 2*width:])
            outputs = {name: predict(self.warning_readout[name], values)
                       for name, values in zip(('presence', 'scope', 'code_level'), slots)}
        if 'code_level' in outputs:
            outputs['code'], outputs['level'] = zip(*(v.split('|', 1) for v in outputs['code_level']))
        warnings = [dict((field, outputs[field][i]) for field in ('scope', 'code', 'level'))
                    if value == '1' else None for i, value in enumerate(outputs['presence'])]
        if window is None and self.warning_scene_gate and self.structured_scene_events and diagnostic_plans is not None:
            lookup = {field: i for i, field in enumerate(self.diagnostic_schema['fields'])}
            for i, warning in enumerate(warnings):
                if warning is not None:
                    field = 'tfidf:code_level:' + warning['code'] + ':' + warning['level']
                    column = lookup.get(field)
                    if column is None or diagnostic_plans[i][column] is None or diagnostic_plans[i][column] <= 0:
                        # A local warning cannot assert an event absent from the
                        # same generated complete-scene plan. Never invent a replacement.
                        warnings[i] = None
        return warnings

    def scene_event_text(self, values):
        """Express predicted event presence, never mistake TF-IDF for counts."""
        warnings, errors = [], []
        for field, value in zip(self.diagnostic_schema['fields'], values):
            if value is None or value <= 0:
                continue
            if field.startswith('tfidf:code_level:'):
                code, level = field.rsplit(':', 2)[1:]
                warnings.append(f'code={code} level={level}')
            elif field.startswith('tfidf:error_rate:'):
                errors.append(field.split('error_rate:', 1)[1])
        return ('Scene warnings (scope=scene_record): ' + ('; '.join(warnings) or 'none observed') + '. '
                'Scene measurement errors (scope=scene_record): ' + ('; '.join(errors) or 'none observed') + '.')

    def prefix(self, qwen, tokenizer, fused_state, fault_z, return_facts=False, diagnostic_plans=None,
               decoding_repair=False, warning_only=False, warning_plans=None):
        embedding = qwen.get_input_embeddings()
        weight = embedding.weight
        fused = torch.as_tensor(fused_state, device=weight.device, dtype=torch.float32)
        z = torch.as_tensor(fault_z, device=weight.device, dtype=torch.float32)
        if fused.ndim not in (2, 3) or fused.shape[-1] != weight.shape[1]:
            raise ValueError("Expected fused states [batch, (tokens), Qwen hidden_size]")
        if z.shape != (len(fused), self.fault_proj.in_features):
            raise ValueError("Shared fault_z must align with every fused state")
        if not torch.isfinite(fused).all() or not torch.isfinite(z).all():
            raise ValueError("Non-finite fused state or shared fault condition")
        instruction = LANGUAGE_PROMPT + (RUNTIME_PROMPT if self.include_runtime_context else '')
        if getattr(self, 'log_numeric_facts', False) and not self.diagnostic_log_only:
            instruction += (
                ' The OBSERVED log line must also contain all six numeric fields: '
                'mean_bps=, std_bps=, min_bps=, max_bps=, zero_ratio=, burst_count=. '
                'Copy their values from the same predicted window facts used in text. '
                'Use bps for the four throughput values, a fraction between 0 and 1 for '
                'zero_ratio, and an integer for burst_count. Include zero values explicitly. '
                'Generate these fields inside log itself, before the warning event; '
                'numbers appearing only in text do not satisfy the log requirement.')
        if self.diagnostic_log_only:
            instruction = ('Read the fused features and the predicted diagnostic JSON supplied below. '
                           '<FUSED_WINDOW> Return ONLY that JSON object faithfully, preserving all field names '
                           'and numbers or null. Do not add wrappers, comments or explanations.')
        elif self.diagnostic_dim and not self.skip_diagnostic_plan:
            instruction += (' Append the supplied predicted DIAGNOSTIC line to log exactly, including unknown values. '
                            'It summarizes a retrospective scene record, not an active fault inside this window.')
        if self.structured_scene_events and not self.diagnostic_log_only:
            instruction += (' Include the supplied scene warnings and measurement errors in text, preserving '
                            'code= and level= pairs and scope=scene_record. They describe complete-scene '
                            'observations, not fault causes or an active fault in this window.')
        if decoding_repair and not self.diagnostic_log_only:
            instruction += (' Write the actual description, never copy these instructions or list unlabeled values. '
                            'State every predicted window fact with its field name and unit. '
                            'Text and the OBSERVED log line must express the same predicted trend, burst and interruption. '
                            'A zero burst count means bursts are absent. Preserve the supplied predictions, even if uncertain; '
                            'do not replace them with estimates or invented values.')
        if getattr(self, 'numeric_log_only', False):
            fields = getattr(self, 'numeric_log_fields', ('mean_bps', 'std_bps', 'min_bps', 'max_bps', 'zero_ratio', 'burst_count'))
            instruction = (
                'Read the fused features and their predicted window facts below.\n<FUSED_WINDOW>\n'
                'Return ONLY one JSON object with exactly these numeric keys: ' + ', '.join(fields) + '. '
                'Copy each number faithfully from the predicted window facts. '
                'Use JSON numbers, not strings or percentages. zero_ratio is a fraction '
                'between 0 and 1; burst_count is an integer. Include zero values. '
                'Do not generate descriptions, warnings, additional keys or explanations.')
        if warning_only:
            instruction = (
                'Use the fused window evidence and its predicted warning shown below.\n<FUSED_WINDOW>\n'
                'Return only one JSON object with the string key "log". If the predicted warning is none, '
                'return an empty log string. Otherwise write exactly one line beginning with warning_event, '
                'and preserve the predicted scope, code and level in that order. Do not add fields.'
            )
        chat = tokenizer.apply_chat_template(
            [{"role": "user", "content": instruction}],
            tokenize=False, add_generation_prompt=True,
        )
        left, right = [
            tokenizer(s, add_special_tokens=False, return_tensors="pt")["input_ids"].to(weight.device)
            for s in chat.split("<FUSED_WINDOW>")
        ]
        with torch.autocast(device_type=fused.device.type, enabled=False):
            projected = self.fused_proj(self.semantic_fused(fused))
            if projected.ndim == 2:
                projected = projected.unsqueeze(1)
            numeric = (self.predict_plan_tensors(fused)[0] if getattr(self, 'shared_numeric_plan', False)
                       else self.predict_numeric(fused))
            # Keep the entire connector FP32; cast only at the frozen Qwen boundary.
            numeric = numeric / numeric.new_tensor([10., 10., 10., 10., 1., 1.])
            condition_z = z
            if self.observational_fault:
                from fault_tardiff import observation_condition_features
                condition_z = observation_condition_features(z)
            fault_token = self.fault_proj(condition_z) if self.use_fault_condition else torch.zeros_like(projected[:, 0])
            features = torch.cat((projected, fault_token.unsqueeze(1),
                                  self.numeric_proj(numeric).unsqueeze(1)), dim=1).to(weight.dtype)
        placeholder = left.new_full((1, features.shape[1]), tokenizer.pad_token_id)
        rows, embed_rows = [], []
        predictions = self.predicted_facts(fused)
        diagnostic_predictions = ((diagnostic_plans if diagnostic_plans is not None else self.predicted_diagnostics(fused, z))
                                  if not warning_only and self.diagnostic_dim
                                  and (not self.skip_diagnostic_plan or self.structured_scene_events) else None)
        warning_predictions = (warning_plans if warning_only and warning_plans is not None
                               else self.predicted_warnings(fused, diagnostic_predictions))
        if warning_predictions is not None and len(warning_predictions) != len(fused):
            raise ValueError('Warning predictions must align with the fused windows')
        for index, facts in enumerate(predictions):
            warning_plan = ''
            if (self.structured_scene_events and diagnostic_predictions is not None
                    and not self.diagnostic_log_only and not getattr(self, 'numeric_log_only', False)):
                warning_plan += '\nPredicted scene events:\n' + self.scene_event_text(diagnostic_predictions[index]) + '\n'
            if (diagnostic_predictions is not None and not self.skip_diagnostic_plan
                    and not getattr(self, 'numeric_log_only', False)):
                warning_plan += '\nPredicted scene diagnostic record:\n' + (
                    json.dumps(self.diagnostic_json(diagnostic_predictions[index]), separators=(',', ':'), allow_nan=False)
                    if self.diagnostic_log_only else self.diagnostic_text(diagnostic_predictions[index])) + '\n'
            if (warning_predictions is not None and not self.diagnostic_log_only
                    and not getattr(self, 'numeric_log_only', False)):
                event = warning_predictions[index]
                warning_plan += ('\nPredicted warning event: ' + ('warning_event ' + ' '.join(
                    f'{key}={value}' for key, value in event.items()) if event else 'none') +
                    '\nExpress this predicted event in log. Do not add node identities or timestamps.\n')
            # Plain fields avoid nested JSON quotes inside Qwen's text string.
            # Values still come only from the trained fused fact predictor.
            fact_line = '; '.join(f'{key}={value}' for key, value in facts.items()
                if not getattr(self, 'numeric_log_only', False) or key in fields)
            fact_ids = tokenizer((warning_plan if self.diagnostic_log_only or warning_only else
                                 "\nPredicted facts (bps; zero_ratio is a fraction): "
                                 + fact_line + "\n" + warning_plan),
                                 add_special_tokens=False, return_tensors="pt")["input_ids"].to(weight.device)
            rows.append(torch.cat((left, placeholder, fact_ids, right), dim=1)[0])
            embed_rows.append(torch.cat((embedding(left), features[index:index + 1],
                                         embedding(fact_ids), embedding(right)), dim=1)[0])
        width = max(len(row) for row in rows)
        # Left padding keeps the final position meaningful for batched causal generation.
        ids = torch.stack([F.pad(row, (width - len(row), 0), value=tokenizer.pad_token_id) for row in rows])
        embeds = torch.stack([F.pad(row, (0, 0, width - len(row), 0)) for row in embed_rows])
        mask = torch.stack([F.pad(torch.ones_like(row), (width - len(row), 0)) for row in rows])
        result = {"input_ids": ids, "inputs_embeds": embeds, "attention_mask": mask}
        return (result, predictions) if return_facts else result

    def loss(self, qwen, tokenizer, fused_state, fault_z, targets, max_tokens=512):
        """One teacher-forced forward, separately normalized text/log CE losses.

        Prefix and padding receive no loss. The teacher targets are never part of
        the multimodal encoding or of an inference prompt.
        """
        prefix, predictions = self.prefix(qwen, tokenizer, fused_state, fault_z, return_facts=True)
        if len(targets) != len(fused_state):
            raise ValueError("Language targets must align with fused states")
        rows, groups, weights = [], [], []
        diagnostic_predictions = self.predicted_diagnostics(fused_state, fault_z) if self.diagnostic_dim else None
        warning_predictions = self.predicted_warnings(fused_state, diagnostic_predictions)
        for index, (target, facts) in enumerate(zip(targets, predictions)):
            if "facts" in target:
                # Train realization to express its predicted plan, not contradict it.
                # Original measured facts supervise the predictor below, not the prompt.
                event = target["log"].partition("\n")[2]
                if warning_predictions is not None:
                    warning = warning_predictions[index]
                    event = ('warning_event ' + ' '.join(f'{key}={value}' for key, value in warning.items())
                             if warning else 'no aligned real warning event')
                target = dict(target, text=fallback_fact_text(facts), log=(
                    f"OBSERVED trend={facts['trend']} "
                    f"burst={'present' if facts['burst'] else 'absent'} "
                    f"interruption={'present' if facts['interruption'] else 'absent'}\n{event}"))
                if self.structured_scene_events and diagnostic_predictions is not None:
                    target['text'] += ' ' + self.scene_event_text(diagnostic_predictions[index])
            if diagnostic_predictions is not None and not self.skip_diagnostic_plan:
                target = dict(target, log=target['log'] + '\n' + self.diagnostic_text(diagnostic_predictions[index]))
            parts = ['{"text": ' + json.dumps(target["text"], ensure_ascii=False) + ', ',
                     '"log": ' + json.dumps(target["log"], ensure_ascii=False) + '}']
            if self.diagnostic_log_only:
                parts = ['', json.dumps(self.diagnostic_json(diagnostic_predictions[index]), separators=(',', ':'), allow_nan=False)]
            ids, group = [], []
            for modality, part in enumerate(parts, 1):
                tokens = tokenizer(part, add_special_tokens=False, return_tensors="pt")["input_ids"][0].tolist()
                ids.extend(tokens)
                group.extend([modality] * len(tokens))
            ids.append(tokenizer.eos_token_id)
            group.append(2)
            if len(ids) > max_tokens:
                raise ValueError(
                    f"Language target has {len(ids)} tokens > {max_tokens}; "
                    "increase unified_qwen_language_max_tokens (targets are never silently truncated)"
                )
            rows.append(ids)
            groups.append(group)
            for token in set(ids):
                if token not in self._numeric_token_weights:
                    piece = (tokenizer.convert_ids_to_tokens(token)
                             if hasattr(tokenizer, "convert_ids_to_tokens")
                             else tokenizer.decode([token]))
                    self._numeric_token_weights[token] = 2.0 if any(c.isdigit() for c in piece) else 1.0
            weights.append([self._numeric_token_weights[token] for token in ids])
        length = max(map(len, rows))
        tokens = prefix["input_ids"].new_full((len(rows), length), tokenizer.pad_token_id)
        token_groups = torch.zeros_like(tokens)
        token_weights = torch.zeros_like(tokens, dtype=torch.float32)
        for i, (row, group) in enumerate(zip(rows, groups)):
            tokens[i, :len(row)] = tokens.new_tensor(row)
            token_groups[i, :len(row)] = tokens.new_tensor(group)
            token_weights[i, :len(row)] = token_weights.new_tensor(weights[i])
        embeds = torch.cat((prefix["inputs_embeds"], qwen.get_input_embeddings()(tokens)), dim=1)
        mask = torch.cat((prefix["attention_mask"], (token_groups > 0).long()), dim=1)
        # Causal shift: the last prefix position predicts the first target token.
        offset = prefix["input_ids"].shape[1] - 1
        positions = (mask.cumsum(-1) - 1).clamp_min(0)
        logits = qwen(inputs_embeds=embeds, attention_mask=mask,
                      position_ids=positions, use_cache=False).logits
        logits = logits[:, offset:offset + length]
        labels = tokens.masked_fill(token_groups == 0, -100)
        ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(),
                             labels.reshape(-1), reduction="none", ignore_index=-100).view_as(tokens)
        losses = {
            name + "_loss": (ce * token_weights * (token_groups == group)).sum()
                           / (token_weights * (token_groups == group)).sum().clamp_min(1)
            for name, group in (("text", 1), ("log", 2))
        }
        # Avoid learning the majority "no warning" response at the expense of
        # observed event reconstruction. Only training labels determine groups.
        has_warning = torch.tensor(['warning_event ' in target['log'] for target in targets],
                                   device=ce.device, dtype=torch.bool)
        if has_warning.any() and (~has_warning).any():
            log_weights = token_weights * (token_groups == 2)
            per_sample = (ce * log_weights).sum(1) / log_weights.sum(1).clamp_min(1)
            losses['log_loss'] = .5 * (per_sample[has_warning].mean() + per_sample[~has_warning].mean())
        if all("numeric_values" in target for target in targets):
            prediction = self.predict_numeric(fused_state).float()
            truth = prediction.new_tensor([target["numeric_values"] for target in targets])
            # Log-bps errors approximate relative errors; beta matches the 5% scoring tolerance.
            # Ratios/counts already have discrete heads; focus regression on bps.
            losses["numeric_loss"] = F.smooth_l1_loss(prediction[:, :4], truth[:, :4], beta=.05)
        if all("facts" in target for target in targets):
            if any(target["window_size"] != self.window_size for target in targets):
                raise ValueError("Fact count heads must match the source window size")
            hidden = self._fact_hidden(fused_state)
            trends = [("upward", "downward", "flat").index(t["facts"]["trend"]) for t in targets]
            zeros = [round(t["facts"]["zero_ratio"] * self.window_size) for t in targets]
            bursts = [int(t["facts"]["burst_count"]) for t in targets]
            with torch.autocast(device_type=hidden.device.type, enabled=False):
                classification = sum(F.cross_entropy(head(hidden),
                                      torch.tensor(labels, device=hidden.device))
                                     for head, labels in ((self.trend_head, trends),
                                         (self.zero_count_head, zeros), (self.burst_count_head, bursts))) / 3
            losses["numeric_loss"] = losses.get("numeric_loss", 0.) + classification
        if self.diagnostic_dim and all('diagnostic_values' in target for target in targets):
            import numpy as np
            losses['diagnostic_loss'] = self.diagnostic_training_loss(fused_state,
                np.asarray([t['diagnostic_values'] for t in targets]), np.asarray([t['diagnostic_mask'] for t in targets]),
                [t['diagnostic_label'] for t in targets],
                np.asarray([t['diagnostic_zero'] for t in targets]) if all('diagnostic_zero' in t for t in targets) else None,
                fault_z=fault_z)
        return losses
