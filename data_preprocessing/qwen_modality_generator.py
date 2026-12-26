# -*- coding: utf-8 -*-
from data_preprocessing.text_facts import fact_text_instruction, fallback_fact_text
import os
import json
import re
from dataclasses import dataclass, field
from contextlib import nullcontext
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch


# The pipeline uses PyTorch only; avoid importing TensorFlow through Transformers.
os.environ.setdefault("USE_TF", "0")


# ============================================================
# Natural-language text description builder
# ============================================================

def _build_natural_text_description(
    protocol: str,
    trend: str,
    stability: str,
    load_level: str,
    shape: str,
    mean_bps: float,
    std_bps: float,
    max_bps: float,
    burst_count: int,
    zero_ratio: float,
    peak_count: int,
    cv: float,
    slope: float,
    lag1_autocorr: float,
    dominant_freq_ratio: float,
    entropy: float,
    fault_type: str = "",
) -> str:
    """
    Convert a compact window summary into a single natural-language sentence
    describing the network-traffic window, e.g.:
        'Within this time window, the network traffic exhibits clear abnormal behavior.
         The volume of incoming packets increases sharply, while the average
         transmission latency and packet loss rate continue to rise. ...'
    Only ONE cohesive sentence is produced — no multiple sentences or bullet fragments.
    """
    clauses: List[str] = []

    # --- Core characterization ---
    if load_level in ("high", "very high"):
        clauses.append(f"the traffic load is high with a significant volume of concurrent flows")
    elif load_level in ("low", "very low"):
        clauses.append(f"the traffic load is relatively low with sparse activity")
    else:
        clauses.append(f"the traffic load remains at a moderate {load_level} level")

    # --- Trend ---
    if trend == "upward":
        clauses.append("throughput shows an upward trend with a gradual increase in transmitted data volume")
    elif trend == "downward":
        clauses.append("throughput exhibits a downward trend reflecting a steady decline in data transmission")
    else:
        clauses.append("throughput remains relatively flat and stable throughout the window")

    # --- Shape ---
    if shape == "spiky":
        clauses.append("the pattern is highly spiky with numerous sharp peaks interspersed with low-activity periods")
    elif shape == "oscillatory":
        clauses.append("the pattern exhibits oscillatory behavior with periodic throughput fluctuations")
    elif shape == "single_peak":
        clauses.append("the profile shows a single dominant peak where throughput rises to a maximum and then subsides")
    elif shape == "multi_peak":
        clauses.append("the pattern contains multiple distinct peaks indicating intermittent bursts of high activity")
    elif shape == "ramp_up":
        clauses.append("the pattern displays a ramp-up shape with throughput gradually accelerating from a low baseline")
    elif shape == "ramp_down":
        clauses.append("the pattern displays a ramp-down shape with throughput gradually declining toward the end")
    else:
        clauses.append("the pattern is generally flat without significant irregularities")

    # --- Throughput level (discrete — Plan A: numeric strings degrade BLEU/ROUGE) ---
    if mean_bps > 0:
        if mean_bps >= 500000:
            tp_level = "high"
        elif mean_bps >= 100000:
            tp_level = "moderate"
        else:
            tp_level = "low"
        clauses.append(f"the average throughput level is {tp_level}")
    if max_bps > 0 and mean_bps > 0:
        peak_ratio = max_bps / max(mean_bps, 1.0)
        if peak_ratio >= 2.0:
            peak_desc = "the peak throughput substantially exceeds the average"
        elif peak_ratio >= 1.2:
            peak_desc = "the peak throughput moderately exceeds the average"
        else:
            peak_desc = "the peak throughput is comparable to the average"
        clauses.append(peak_desc)
    if std_bps > 0 and mean_bps > 0:
        rel_std = std_bps / mean_bps if mean_bps > 0 else 0.0
        if rel_std > 0.5:
            clauses.append("the variability is high indicating substantial fluctuations")
        elif rel_std > 0.2:
            clauses.append("the variability is moderate indicating irregular throughput")
        else:
            clauses.append("the variability is low indicating stable throughput")

    # --- Burst presence (discrete) ---
    if burst_count >= 3:
        clauses.append("multiple burst events have been detected where traffic momentarily spikes")
    elif burst_count > 0:
        clauses.append("a few burst events have been detected where traffic momentarily spikes")
    if zero_ratio > 0.10:
        clauses.append("a notable fraction of sampling intervals recorded zero throughput indicating idle periods")
    elif zero_ratio > 0.05:
        clauses.append("some sampling intervals recorded zero throughput indicating brief idle periods")

    # --- Peak count (discrete) ---
    if peak_count >= 10:
        clauses.append("numerous throughput peaks have been identified within the window")
    elif peak_count >= 5:
        clauses.append("several throughput peaks have been identified within the window")
    elif peak_count > 0:
        clauses.append("a few throughput peaks have been identified within the window")

    # --- Autocorrelation (discrete) ---
    if abs(lag1_autocorr) >= 0.7:
        clauses.append("the temporal structure is highly persistent indicating smooth behavior")
    elif abs(lag1_autocorr) >= 0.3:
        clauses.append("the temporal structure shows moderate persistence")

    # --- Stability ---
    if stability in ("unstable", "highly unstable"):
        clauses.append("the traffic behavior is classified as unstable with significant fluctuations deviating from the baseline")
    elif stability == "stable":
        clauses.append("the traffic exhibits stable behavior with consistent characteristics across the observation window")
    else:
        clauses.append(f"the traffic stability is reported as {stability}")

    # --- Fault type ---
    if fault_type:
        clauses.append(f"the dataset fault condition is '{fault_type}'")

    # --- Join into ONE natural sentence ---
    joined = "; ".join(clauses)
    return f"Within this time window, {joined}."


@dataclass
class QwenDecision:
    text: str
    log: str
    ts_constraints: Dict[str, Any] = field(default_factory=dict)
    condition_text: str = ""
    generation_source: str = "fallback"
    predicted_facts: Dict[str, Any] = field(default_factory=dict)
    diagnostic_values: Optional[List[Optional[float]]] = None
    realization_attempts: int = 1
    realization_errors: List[str] = field(default_factory=list)


class QwenModalityGenerator:
    """
    Local optional post-fusion helper.

    The main pipeline calls generate_from_fused_batch: tensor-conditioned
    language decoding without raw-fact prompts or deterministic fallbacks.
    Legacy prompt-based refinement and posterior judging remain separate APIs.
    """

    fused_decode_protocol = 'predicted_plan_realization_retry_v1'
    numeric_log_decode_protocol = 'qwen_numeric_json_scalar_retry_v1'

    def __init__(
        self,
        enabled: bool = False,
        model_path: Optional[str] = None,
        device: str = "cuda",
        max_new_tokens: int = 512,
        generation_use_lora: bool = False,
    ):
        self.enabled = bool(enabled)
        self.model_path = model_path
        self.device = device
        self.max_new_tokens = int(max_new_tokens)
        self.generation_use_lora = bool(generation_use_lora)
        self.judge_max_batch_size = 8
        self.judge_token_budget = 8192
        self.tokenizer = None
        self.model = None
        self.load_error = None
        if self.enabled and self.model_path:
            self._lazy_init()

    def _lazy_init(self):
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer

            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_path,
                local_files_only=True,
                trust_remote_code=True,
            )
            # Decoder-only models should use left padding for batched generation.
            self.tokenizer.padding_side = "left"
            if self.tokenizer.pad_token is None and self.tokenizer.eos_token is not None:
                self.tokenizer.pad_token = self.tokenizer.eos_token

            model_kwargs = {
                "local_files_only": True,
                "trust_remote_code": True,
            }
            if str(self.device).lower() == "cpu":
                model_kwargs["device_map"] = {"": "cpu"}
            else:
                model_kwargs["device_map"] = "auto"
                model_kwargs["torch_dtype"] = "auto"

            self.model = AutoModelForCausalLM.from_pretrained(self.model_path, **model_kwargs)
            self.model.eval()
            self.load_error = None
        except Exception as exc:
            self.tokenizer = None
            self.model = None
            self.load_error = exc
            self.enabled = False

    def is_available(self) -> bool:
        return bool(self.enabled and self.tokenizer is not None and self.model is not None)

    def bind_shared_backbone(self, model):
        """Retain the PEFT wrapper so generation can temporarily bypass task LoRA.

        The same weights remain available to the TS encoder; no model copy or
        adapter merge is needed. Pass the wrapper, not its mutated base model.
        """
        if getattr(model, "peft_config", None) and not callable(getattr(model, "disable_adapter", None)):
            raise ValueError("Pass the PEFT wrapper to bind_shared_backbone, not its base model")
        self.model = model

    def _generate_ids(self, inputs, max_new_tokens, use_lora=None):
        # Strict fused decoding uses joint-trained adapters. The legacy judge
        # retains its independent policy and does not define the decoder path.
        use_lora = self.generation_use_lora if use_lora is None else use_lora
        disable_adapter = getattr(self.model, "disable_adapter", None)
        adapter_context = (
            disable_adapter()
            if not use_lora and callable(disable_adapter)
            else nullcontext()
        )
        # PEFT restores the original adapter state even if generation raises.
        with adapter_context, torch.inference_mode():
            return self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                **({'repetition_penalty': 1.0, 'use_cache': True} if use_lora else {}),
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )

    def bind_language_head(self, head):
        """Share the trained connector; keep a single Qwen/LoRA instance."""
        self.language_head = head

    @torch.inference_mode()
    def _generate_diagnostic_chunks(self, fused_states, fault_z, diagnostic_plans=None, initial_records=None):
        """Batch short schema chunks; retry only failed parts, never fill numbers."""
        from data_preprocessing.text_facts import constrain_diagnostic_profile
        head, embedding = self.language_head, self.model.get_input_embeddings()
        states = torch.as_tensor(fused_states, device=embedding.weight.device, dtype=torch.float32)
        conditions = torch.as_tensor(fault_z, device=states.device, dtype=torch.float32)
        chunk = head.diagnostic_chunk_fields
        tasks = [(i, start, min(start + chunk, head.diagnostic_dim))
                 for start in range(0, head.diagnostic_dim, chunk) for i in range(len(states))]
        decoded = [dict() for _ in states]
        # This is the decoder's own predicted plan, not measured source facts.
        # Verify faithful realization without correcting the model's factual errors.
        plan_rows = head.predicted_diagnostics(states, conditions) if diagnostic_plans is None else diagnostic_plans
        plan = np.asarray(plan_rows, dtype=float)
        expected = np.isfinite(plan)
        bounded_plan = constrain_diagnostic_profile(plan, head.diagnostic_schema['fields'], expected)
        if not np.allclose(plan[expected], bounded_plan[expected], rtol=1e-4, atol=1e-6):
            raise ValueError('Predicted diagnostic plan violates the field definitions')
        if initial_records is not None:
            from data_preprocessing.text_facts import parse_diagnostic_line
            if len(initial_records) != len(states):
                raise ValueError('Cached Qwen records must align with the fused conditions')
            cached = np.asarray([parse_diagnostic_line(text, head.diagnostic_dim) for text in initial_records], dtype=float)
            decoded = [{j: float(v) if np.isfinite(v) else None for j, v in enumerate(row)} for row in cached]
            invalid = (np.isfinite(cached) != np.isfinite(plan)) | (
                np.isfinite(plan) & ~np.isclose(cached, plan, rtol=1e-5, atol=1e-8))
            tasks = [(int(i), int(j), int(j) + 1) for i, j in np.argwhere(invalid)]
        validation_round = 0
        while tasks:
            retry = []
            for offset in range(0, len(tasks), 128):
                batch = tasks[offset:offset + 128]
                ids, embeds, prefills = [], [], []
                # Group identical schemas when constructing soft prefixes.
                for start, end in dict.fromkeys((a, b) for _, a, b in batch):
                    members = [row for row in batch if row[1:] == (start, end)]
                    owners = [row[0] for row in members]
                    head.diagnostic_chunk = (start, end)
                    prefix = head.prefix(self.model, self.tokenizer, states[owners], conditions[owners],
                                         diagnostic_plans=[plan_rows[i] for i in owners])
                    prefill = '{"d' + str(start) + '":'
                    suffix = self.tokenizer(prefill, add_special_tokens=False, return_tensors='pt')['input_ids'][0].to(states.device)
                    for j in range(len(owners)):
                        keep = prefix['attention_mask'][j].bool()
                        ids.append(torch.cat((prefix['input_ids'][j][keep], suffix)))
                        embeds.append(torch.cat((prefix['inputs_embeds'][j][keep], embedding(suffix))))
                        prefills.append(prefill)
                # Tasks are ordered by schema, including their retry halves.
                batch = [row for a, b in dict.fromkeys((a, b) for _, a, b in batch)
                         for row in batch if row[1:] == (a, b)]
                width = max(len(row) for row in ids)
                inputs = dict(input_ids=torch.stack([torch.nn.functional.pad(row, (width - len(row), 0), value=self.tokenizer.pad_token_id) for row in ids]),
                    inputs_embeds=torch.stack([torch.nn.functional.pad(row, (0, 0, width - len(row), 0)) for row in embeds]),
                    attention_mask=torch.stack([torch.nn.functional.pad(torch.ones_like(row), (width - len(row), 0)) for row in ids]))
                self._last_diagnostic_batch_tasks = batch
                # The trained fused head supplies this numerical plan. Use the
                # same base Qwen to realize its JSON: task LoRA can bias rare
                # numbers toward zero. Prose/warning decoding keeps task LoRA.
                generated = self._generate_ids(inputs, 256, use_lora=False)
                for row, prefill, (owner, start, end) in zip(generated, prefills, batch):
                    raw = prefill + self.tokenizer.decode(row[width:], skip_special_tokens=True)
                    obj = self._extract_json(raw)
                    keys = ['d' + str(i) for i in range(start, end)]
                    valid = (isinstance(obj, dict) and all(key in obj and (obj[key] is None or
                        isinstance(obj[key], (int, float)) and not isinstance(obj[key], bool) and np.isfinite(obj[key])) for key in keys))
                    valid = valid and all(len(re.findall('"' + key + r'"\s*:', raw)) == 1 for key in keys)
                    if valid:
                        decoded[owner].update({i: head.diagnostic_wire_value(i, obj['d' + str(i)])
                                               for i in range(start, end)})
                    elif end - start > 1:
                        middle = (start + end) // 2
                        retry.extend(((owner, start, middle), (owner, middle, end)))
                    else:
                        # Preserve explicit failure. Other records in this batch
                        # remain usable; downstream rejects incomplete records.
                        decoded[owner][start] = None
            if not retry:
                # Inspect generated numbers only. Invalid fields get a new,
                # single-field Qwen call; no source/predicted answer is inserted.
                for owner, record in enumerate(decoded):
                    values = np.asarray([record.get(i) for i in range(head.diagnostic_dim)], dtype=float)
                    known = np.isfinite(values)
                    # The complete predicted plan was validated above. Compare
                    # each actual output to it; renormalizing a TFIDF group with
                    # one wrong value falsely rejects its correctly decoded members.
                    invalid = (known != expected[owner]) | (known & expected[owner] &
                        ~np.isclose(values, plan[owner], rtol=1e-5, atol=1e-8))
                    retry.extend((owner, int(i), int(i) + 1) for i in np.flatnonzero(invalid))
                if retry and validation_round >= 3:
                    for owner, start, _ in retry:
                        decoded[owner][start] = None
                    retry = []
                validation_round += 1
            tasks = retry
        self._last_diagnostic_batch_tasks = None
        self.diagnostic_decode_audit = dict(expected_fields=int(np.isfinite(plan).sum()),
            unresolved_fields=sum(np.isfinite(plan[i, j]) and row.get(j) is None
                                  for i, row in enumerate(decoded) for j in range(head.diagnostic_dim)),
            fallback_numbers_inserted=0)
        from data_preprocessing.text_facts import diagnostic_line
        return [json.dumps(dict(text='', log=diagnostic_line([row.get(i) for i in range(head.diagnostic_dim)])))
                for row in decoded]

    def _generate_fused_batch(self, fused_states, fault_z, max_new_tokens, return_facts=False, diagnostic_plans=None,
                              decoding_repair=False):
        if not self.is_available():
            raise RuntimeError("Fused text/log decoding requires an available Qwen model")
        head = getattr(self, "language_head", None)
        if head is None or head.trained_steps.item() == 0:
            raise RuntimeError("Joint text/log language head is untrained; continue joint training first")
        if getattr(head, 'diagnostic_dim', 0) and head.diagnostic_trained_steps.item() == 0:
            raise RuntimeError('Diagnostic decoder is untrained; train with the observed scene facts first')
        if getattr(head, 'diagnostic_dim', 0) and head.diagnostic_chunk is None:
            # Every number below is generated by Qwen. Chunking bounds sequence
            # length; assembly only joins its actual log lines, without filling facts.
            parts = []
            try:
                head.diagnostic_chunk = (0, 0)
                head.skip_diagnostic_plan = True
                base_rows, facts = self._generate_fused_batch(fused_states, fault_z, max_new_tokens, return_facts=True,
                                                             diagnostic_plans=diagnostic_plans, decoding_repair=decoding_repair)
                if head.structured_scene_events:
                    # The joint decoder already generated the machine record.
                    # Qwen generates prose/logs from that same record; it need
                    # not transcribe hundreds of floats into a second copy.
                    return (base_rows, facts) if return_facts else base_rows
                parts.append(base_rows)
                head.skip_diagnostic_plan = False
                head.diagnostic_log_only = True
                parts.append(self._generate_diagnostic_chunks(fused_states, fault_z, diagnostic_plans))
                combined = []
                for index in range(len(fused_states)):
                    objects = [self._extract_json(rows[index]) for rows in parts]
                    bad = next((j for j, obj in enumerate(objects) if not isinstance(obj, dict)
                                or not isinstance(obj.get('text'), str) or not isinstance(obj.get('log'), str)), None)
                    if bad is not None:
                        combined.append(parts[bad][index])
                        continue
                    logs = [objects[0]['log']] + [line for obj in objects[1:] for line in obj['log'].splitlines()
                                                          if line.startswith('DIAGNOSTIC scope=scene_record ')]
                    combined.append(json.dumps(dict(text=objects[0]['text'], log='\n'.join(logs))))
                return (combined, facts) if return_facts else combined
            finally:
                head.diagnostic_chunk = None
                head.skip_diagnostic_plan = False
                head.diagnostic_log_only = False
                self._last_diagnostic_batch_tasks = None
        if getattr(head, 'diagnostic_dim', 0):
            max_new_tokens = max(1024, max_new_tokens)
        with torch.inference_mode():
            repair = {'decoding_repair': True} if decoding_repair else {}
            inputs, facts = head.prefix(self.model, self.tokenizer, fused_states, fault_z, return_facts=True,
                                        diagnostic_plans=diagnostic_plans, **repair)
            # Fix syntax only for the extended output schema. All descriptive
            # content still comes from Qwen, with no facts or source text inserted.
            prefill = '{"text": "' if (getattr(head, 'include_runtime_context', False) or getattr(head, 'diagnostic_dim', 0)) else ''
            if decoding_repair and not getattr(head, 'diagnostic_log_only', False):
                # Syntax/field label only; Qwen still generates EVERY fact value.
                prefill = '{"text": "The overall trend is '
            if getattr(head, 'diagnostic_log_only', False):
                # Prefix fixes schema syntax only. Every value is decoded by Qwen.
                prefill = '{"d' + str(head.diagnostic_chunk[0]) + '":'
            if prefill:
                ids = self.tokenizer(prefill, add_special_tokens=False, return_tensors='pt')['input_ids'].to(inputs['input_ids'].device)
                ids = ids.expand(len(fused_states), -1)
                inputs['input_ids'] = torch.cat((inputs['input_ids'], ids), dim=1)
                inputs['inputs_embeds'] = torch.cat((inputs['inputs_embeds'], self.model.get_input_embeddings()(ids)), dim=1)
                inputs['attention_mask'] = torch.cat((inputs['attention_mask'], torch.ones_like(ids)), dim=1)
            generated = self._generate_ids(inputs, max_new_tokens, use_lora=True)
        texts = [prefill + self.tokenizer.decode(row[inputs["input_ids"].shape[1]:], skip_special_tokens=True)
                 for row in generated]
        if getattr(head, 'diagnostic_log_only', False):
            normalized = []
            for raw in texts:
                obj = self._extract_json(raw)
                if not isinstance(obj, dict):
                    normalized.append(raw)
                    continue
                fields = []
                for i in range(*head.diagnostic_chunk):
                    key = 'd' + str(i)
                    if key not in obj:
                        continue
                    value = obj[key]
                    value = head.diagnostic_wire_value(i, value) if value is None or isinstance(value, (int, float)) else value
                    if value is None:
                        fields.append(key + '=unknown')
                    elif isinstance(value, (int, float)) and not isinstance(value, bool) and np.isfinite(value):
                        fields.append(key + '=' + str(value))
                normalized.append(json.dumps(dict(text='', log='DIAGNOSTIC scope=scene_record ' + ' '.join(fields))))
            texts = normalized
        return (texts, facts) if return_facts else texts

    @staticmethod
    def _realization_errors(decision, plan, log_numeric_facts=False):
        """Check the decoder's own predictions, never source data or TS outputs."""
        from data_preprocessing.text_facts import FACT_FIELDS
        from eval_utils.fault_consistency import _claims
        if not isinstance(plan, dict) or set(plan) != set(FACT_FIELDS):
            return ['predicted_fact_plan']
        errors = []
        log_fields = FACT_FIELDS if log_numeric_facts else FACT_FIELDS[:3]
        for modality, fields in (('text', FACT_FIELDS), ('log', log_fields)):
            claims = _claims(getattr(decision, modality))
            for field in fields:
                actual, expected = claims.get(field), plan[field]
                matches = actual is not None and actual == expected
                if actual is not None and field.endswith('_bps'):
                    # Realization precision, stricter than the evaluator's 5%.
                    matches = abs(actual - expected) <= max(1e-6, 1e-4 * abs(expected))
                elif actual is not None and field == 'zero_ratio':
                    matches = abs(actual - expected) <= 1e-6
                if not matches:
                    errors.append(modality + '.' + field)
        return errors

    @torch.inference_mode()
    def _generate_numeric_log_lines(self, fused_states, fault_z):
        """Qwen decodes the six numeric log values; never fill from a fact plan.

        Separate the new numeric JSON task from the existing prose/warning
        schema. As with diagnostic JSON, use the base Qwen for number copying.
        Validation checks the model's own predictions only, not source answers.
        """
        from data_preprocessing.text_facts import FACT_FIELDS
        head, embedding = self.language_head, self.model.get_input_embeddings()
        states = torch.as_tensor(fused_states, device=embedding.weight.device, dtype=torch.float32)
        z = torch.as_tensor(fault_z, device=states.device, dtype=torch.float32)
        fields = FACT_FIELDS[3:]
        if len(states) == 0:
            self.numeric_log_decode_audit = dict(rows=0, unresolved_rows=[], raw_responses=[],
                uses_source_facts=False, fallback_numbers_inserted=0)
            return []
        expected = head.predicted_facts(states)
        best = [dict.fromkeys(fields) for _ in states]
        raw_responses = [[] for _ in states]
        previous = getattr(head, 'numeric_log_only', False)
        previous_fields = getattr(head, 'numeric_log_fields', fields)
        def matches(value, target):
            return value is not None and abs(value - target) <= max(1e-6, 1e-4 * abs(target))
        try:
            head.numeric_log_only = True
            for attempt in range(3):
                groups = [fields] if attempt == 0 else [(field,) for field in fields]
                for requested in groups:
                    pending = [i for i in range(len(states)) if any(
                        not matches(best[i][field], expected[i][field]) for field in requested)]
                    if not pending:
                        continue
                    # A failed full JSON is retried as scalar JSON tasks. Repeating
                    # the identical greedy prompt would reproduce its syntax error.
                    head.numeric_log_fields = requested
                    prefix = head.prefix(self.model, self.tokenizer, states[pending], z[pending])
                    prefill = '{"' + requested[0] + '":'
                    suffix = self.tokenizer(prefill, add_special_tokens=False, return_tensors='pt')['input_ids'].to(states.device)
                    suffix = suffix.expand(len(pending), -1)
                    prefix['input_ids'] = torch.cat((prefix['input_ids'], suffix), dim=1)
                    prefix['inputs_embeds'] = torch.cat((prefix['inputs_embeds'], embedding(suffix)), dim=1)
                    prefix['attention_mask'] = torch.cat((prefix['attention_mask'], torch.ones_like(suffix)), dim=1)
                    width = prefix['input_ids'].shape[1]
                    generated = self._generate_ids(prefix, 256 if len(requested) > 1 else 48, use_lora=False)
                    for owner, row in zip(pending, generated):
                        raw = prefill + self.tokenizer.decode(row[width:], skip_special_tokens=True)
                        raw_responses[owner].append(raw)
                        obj = self._extract_json(raw)
                        for field in requested:
                            value = obj.get(field) if isinstance(obj, dict) else None
                            valid = (isinstance(value, (int, float)) and not isinstance(value, bool)
                                     and np.isfinite(value) and value >= 0
                                     and len(re.findall('"' + field + r'"\s*:', raw)) == 1)
                            if valid and field == 'zero_ratio':
                                valid = value <= 1
                            if valid and field == 'burst_count':
                                valid = float(value).is_integer()
                            if valid and (best[owner][field] is None or matches(value, expected[owner][field])):
                                best[owner][field] = value
        finally:
            head.numeric_log_only, head.numeric_log_fields = previous, previous_fields
        pending = [i for i in range(len(states)) if any(
            not matches(best[i][field], expected[i][field]) for field in fields)]
        self.numeric_log_decode_audit = dict(rows=len(states), unresolved_rows=pending,
            raw_responses=raw_responses, uses_source_facts=False, fallback_numbers_inserted=0)
        # Serialization only: every finite value below is from an actual Qwen
        # response. Unknown markers expose failed fields rather than fill them.
        return ['NUMERIC ' + ' '.join(field + '=' + (
            str(values.get(field)) if values and values.get(field) is not None else 'unknown')
            for field in fields) for values in best]

    @torch.inference_mode()
    def generate_warning_logs_from_fused(self, fused_states, fault_z, *, use_lora=True, warning_plans=None):
        """Decode warning-only JSON from the fused state and its learned warning plan."""
        inputs = self.language_head.prefix(self.model, self.tokenizer, fused_states, fault_z, warning_only=True,
                                           warning_plans=warning_plans)
        width = inputs['input_ids'].shape[1]
        rows = self._generate_ids(inputs, 96, use_lora=use_lora)
        logs = []
        for row in rows:
            decoded = self._extract_json(self.tokenizer.decode(row[width:], skip_special_tokens=True))
            value = decoded.get('log') if isinstance(decoded, dict) else None
            logs.append(value if isinstance(value, str) else None)
        return logs

    def generate_from_fused_batch(self, fused_states, fault_z, diagnostic_plans=None):
        """Fused decoding; optional scene plans are the joint decoder's output.

        Measured target facts, labels, exemplars and fallback prose are excluded.
        """
        head = getattr(self, 'language_head', None)
        if getattr(head, 'log_numeric_facts', False):
            # Keep the previously trained text/warning task intact. Numeric log
            # fields are an additional actual Qwen decoding task, not a prompt
            # change that makes an old prose decoder omit half the schema.
            head.log_numeric_facts = False
            try:
                decisions = self.generate_from_fused_batch(fused_states, fault_z, diagnostic_plans)
            finally:
                head.log_numeric_facts = True
            lines = self._generate_numeric_log_lines(fused_states, fault_z)
            for decision, line in zip(decisions, lines):
                decision.log += '\n' + line
                decision.realization_errors = self._realization_errors(
                    decision, decision.predicted_facts, log_numeric_facts=True)
            self.realization_audit.update(numeric_log=self.numeric_log_decode_audit,
                unresolved_rows=[i for i, d in enumerate(decisions) if d.realization_errors])
            return decisions
        states = np.asarray(fused_states, dtype=np.float32)
        if states.ndim not in (2, 3):
            raise ValueError("Expected fused states [batch, (tokens), hidden_size]")
        z = np.asarray(fault_z, dtype=np.float32)
        if z.ndim != 2 or len(z) != len(states):
            raise ValueError("Shared fault conditions must align with fused states")
        if len(states) == 0:
            return []
        if diagnostic_plans is not None and len(diagnostic_plans) != len(states):
            raise ValueError('Joint decoder scene plans must align with the fused conditions')
        if getattr(getattr(self, 'language_head', None), 'structured_scene_events', False) and diagnostic_plans is None:
            device = self.model.get_input_embeddings().weight.device
            diagnostic_plans = self.language_head.predicted_diagnostics(
                torch.as_tensor(states, device=device), torch.as_tensor(z, device=device))
        blank = QwenDecision(text="", log="")
        out = [None] * len(states)
        pending = list(range(len(states)))
        retried = []
        budgets = ((max(1024, self.max_new_tokens), max(1536, self.max_new_tokens + 512))
                   if getattr(getattr(self, 'language_head', None), 'diagnostic_dim', 0) else
                   (self.max_new_tokens, max(512, self.max_new_tokens + 256)))
        for attempt, budget in enumerate(budgets):
            kwargs = ({'diagnostic_plans': [diagnostic_plans[i] for i in pending]}
                      if diagnostic_plans is not None else {})
            if attempt:
                retried = list(pending)
                kwargs['decoding_repair'] = True
            responses, plans = self._generate_fused_batch(states[pending], z[pending], budget, return_facts=True, **kwargs)
            if len(responses) != len(pending) or len(plans) != len(pending):
                raise RuntimeError("Fused decoder response count mismatch")
            for index, raw, plan in zip(pending, responses, plans):
                # Empty plan: never overwrite decoded fields with external truth.
                candidate = self._decision_from_json(raw, blank, {})
                if candidate is not None:
                    candidate.predicted_facts = plan
                    candidate.realization_errors = self._realization_errors(
                        candidate, plan, log_numeric_facts=bool(getattr(self.language_head, 'log_numeric_facts', False)))
                    candidate.realization_attempts = attempt + 1
                    if getattr(self.language_head, 'structured_scene_events', False):
                        candidate.diagnostic_values = list(diagnostic_plans[index])
                    if out[index] is None or len(candidate.realization_errors) < len(out[index].realization_errors):
                        out[index] = candidate
            pending = [i for i in pending if out[i] is None or out[i].realization_errors]
            if not pending:
                break
        failed = [i for i, decision in enumerate(out) if decision is None]
        if failed:
            raise RuntimeError(
                f"Fused text/log decoding failed for rows {failed}; no fact/template fallback. "
                "Check language alignment of this checkpoint and the generation token budget."
            )
        # Keep unresolved actual outputs for honest scoring. No row deletion,
        # source-truth backfilling, or forced numeric/semantic replacements.
        for i, decision in enumerate(out):
            decision.realization_attempts = 1 + int(i in retried)
        self.realization_audit = dict(protocol=self.fused_decode_protocol, rows=len(out),
            retried_rows=retried, unresolved_rows=[i for i, d in enumerate(out) if d.realization_errors],
            fallback_fields_inserted=0, uses_source_facts=False)
        if retried:
            print(f"[QWEN-REALIZATION] retried {len(retried)}/{len(out)} rows; "
                  f"unresolved {len(self.realization_audit['unresolved_rows'])}; no fields backfilled")
        return out

    def _batched_generate(self, prompts: List[str], max_new_tokens: Optional[int] = None) -> List[str]:
        items = [str(p) for p in list(prompts or [])]
        if not items:
            return []
        if not self.is_available():
            return [""] * len(items)
        gen_tokens = int(self.max_new_tokens if max_new_tokens is None else max_new_tokens)
        try:
            chat_items = [
                self.tokenizer.apply_chat_template(
                    [{"role": "user", "content": prompt}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                for prompt in items
            ]
        except Exception as exc:
            print(f"[QWEN] chat template failed: {type(exc).__name__}: {exc}")
            return [""] * len(items)

        # Tokenize on CPU first. Bound padded tokens, including the KV cache
        # budget, before allocating GPU inputs for posterior judging.
        encoded = self.tokenizer(chat_items, return_tensors="pt", padding=True, truncation=False)
        prompt_width = int(encoded['input_ids'].shape[1])
        limit = max(1, min(self.judge_max_batch_size,
                          self.judge_token_budget // max(1, prompt_width + gen_tokens)))
        def decode_rows(lo, hi):
            inputs = output_ids = None
            try:
                inputs = {key: value[lo:hi].to(self.model.device) for key, value in encoded.items()}
                output_ids = self._generate_ids(inputs, gen_tokens)
                return [self.tokenizer.decode(row[prompt_width:], skip_special_tokens=True) for row in output_ids]
            except Exception as exc:
                if hi - lo == 1:
                    print(f"[QWEN] generation failed: {type(exc).__name__}: {exc}")
                elif isinstance(exc, torch.OutOfMemoryError) or 'out of memory' in str(exc).lower():
                    self.judge_max_batch_size = min(self.judge_max_batch_size, max(1, (hi - lo) // 2))
                    print(f"[QWEN] reducing judge batch to {self.judge_max_batch_size} after OOM")
            # Leave the exception scope and release failed inputs before retry.
            inputs = output_ids = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if hi - lo == 1:
                return ['']
            mid = (lo + hi) // 2
            return decode_rows(lo, mid) + decode_rows(mid, hi)
        result = []
        for lo in range(0, len(items), limit):
            result.extend(decode_rows(lo, min(lo + limit, len(items))))
        return result

    @staticmethod
    def _extract_json(text: str) -> Optional[Dict[str, Any]]:
        text = text.strip()
        if not text:
            return None
        try:
            obj = json.loads(text)
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
        decoder = json.JSONDecoder()
        last_obj = None
        position = 0
        while position < len(text):
            start = text.find("{", position)
            if start < 0:
                break
            try:
                obj, end = decoder.raw_decode(text, start)
                if isinstance(obj, dict):
                    last_obj = obj
                # Skip the entire object: its nested constraints/scores must
                # not replace the complete response when fences/junk are present.
                position = end
            except json.JSONDecodeError:
                position = start + 1
        return last_obj

    @staticmethod
    def summarize_fused_state(fused_state: np.ndarray, preview_dims: int = 8) -> Dict[str, Any]:
        x = np.asarray(fused_state, dtype=np.float32).reshape(-1)
        if x.size == 0:
            return {
                "dim": 0,
                "mean": 0.0,
                "std": 0.0,
                "min": 0.0,
                "max": 0.0,
                "l2": 0.0,
                "preview": [],
            }
        return {
            "dim": int(x.size),
            "mean": float(np.mean(x)),
            "std": float(np.std(x)),
            "min": float(np.min(x)),
            "max": float(np.max(x)),
            "l2": float(np.linalg.norm(x)),
            "preview": [round(float(v), 5) for v in x[:preview_dims].tolist()],
        }

    @staticmethod
    def _fallback(summary: Dict[str, Any], base_text: str, base_log: str,
                  fault_plan: Optional[Dict[str, Any]] = None) -> QwenDecision:
        protocol = str(summary.get("protocol", "tcp")).upper()
        trend = str(summary.get("trend", "flat")).replace("_", " ")
        stability = str(summary.get("stability", "stable")).replace("_", " ")
        load_level = str(summary.get("load_level", "medium")).replace("_", " ")
        shape = str(summary.get("shape", "flat")).replace("_", " ")
        mean_bps = float(summary.get("mean_bps", 0.0))
        std_bps = float(summary.get("std_bps", 0.0))
        max_bps = float(summary.get("max_bps", 0.0))
        burst_count = int(summary.get("burst_count", 0))
        zero_ratio = float(summary.get("zero_ratio", 0.0))
        peak_count = int(summary.get("peak_count", 0))
        cv = float(summary.get("cv", 0.0))
        slope = float(summary.get("slope", 0.0))
        lag1_autocorr = float(summary.get("lag1_autocorr", 0.0))
        dominant_freq_ratio = float(summary.get("dominant_freq_ratio", 0.0))
        entropy = float(summary.get("entropy", 0.0))
        # Extract fault_type from fault_plan — critical for guiding time-series generation
        fault_type = ""
        if fault_plan and isinstance(fault_plan, dict):
            fault_type = str(fault_plan.get("fault_type", "")).strip()
        ts_constraints = {
            "fault_type": fault_type,
            "trend": summary.get("trend", "unknown"),
            "load_level": summary.get("load_level", "unknown"),
            "shape": summary.get("shape", "unknown"),
            "zero_ratio_hint": float(summary.get("zero_ratio", 0.0)),
            "burst_count_hint": int(summary.get("burst_count", 0)),
            "peak_count_hint": int(summary.get("peak_count", 0)),
        }
        cond_text = (
            f"traffic trend={summary.get('trend', 'unknown')}, load={summary.get('load_level', 'unknown')}, "
            f"shape={summary.get('shape', 'unknown')}, stability={summary.get('stability', 'unknown')}, "
            f"zero_ratio={ts_constraints['zero_ratio_hint']:.3f}, "
            f"burst_count={ts_constraints['burst_count_hint']}, peak_count={ts_constraints['peak_count_hint']}"
            + (f", fault_type={fault_type}" if fault_type else "")
        )

        # ============================================================
        # Build natural long-sentence text description
        # ============================================================
        fallback_text = _build_natural_text_description(
            protocol=protocol,
            trend=trend,
            stability=stability,
            load_level=load_level,
            shape=shape,
            mean_bps=mean_bps,
            std_bps=std_bps,
            max_bps=max_bps,
            burst_count=burst_count,
            zero_ratio=zero_ratio,
            peak_count=peak_count,
            cv=cv,
            slope=slope,
            lag1_autocorr=lag1_autocorr,
            dominant_freq_ratio=dominant_freq_ratio,
            entropy=entropy,
            fault_type=fault_type,
        )

        if summary.get("_source_text_facts") is not None:
            fallback_text = fallback_fact_text(summary["_source_text_facts"])

        fallback_log = (
            f"1970-01-01T00:00:00Z INFO inferred.window protocol={protocol} "
            f"load_level={summary.get('load_level', 'medium')} trend={summary.get('trend', 'flat')} "
            f"shape={summary.get('shape', 'flat')} stability={summary.get('stability', 'stable')}\n"
            f"1970-01-01T00:00:01Z INFO inferred.stats mean_bps={mean_bps:.6f} std_bps={std_bps:.6f} "
            f"burst_count={burst_count} peak_count={peak_count} zero_ratio={zero_ratio:.6f}"
        )
        return QwenDecision(
            text=fallback_text,
            log=fallback_log,
            ts_constraints=ts_constraints,
            condition_text=cond_text,
        )

    def _prompt(
        self,
        fused_stats: Dict[str, Any],
        summary: Dict[str, Any],
        base_text: str,
        base_log: str,
        fault_plan: Optional[Dict[str, Any]] = None,
        real_fault_exemplars: Optional[List[Dict[str, Any]]] = None,
    ) -> str:
        schema = {
            "text": "natural-language description of the network window",
            "log": "RFC3339 LEVEL fault.signature type=FAULT trend=upward|downward|flat burst=present|absent interruption=present|absent",
            "ts_constraints": {
                "fault_type": "AppCrash | AppSlowdown | BeaconLoss | BufferBloat | HiddenNode | NodeCrash | PoorLinkQuality | ProbeFailure | QueueOverflow | RateAdaptation | TrafficOverload",
                "trend": "upward | downward | flat",
                "load_level": "low | medium | high",
                "shape": "flat | spiky | oscillatory | single_peak | multi_peak | ramp_up | ramp_down",
                "zero_ratio_hint": 0.0,
                "burst_count_hint": 0,
                "peak_count_hint": 0,
            },
            "condition_text": "one concise text string describing guidance for diffusion"
        }
        if summary.get("_source_text_facts") is not None:
            return (
                "Return ONLY complete valid JSON with text, log, ts_constraints, condition_text.\n"
                + fact_text_instruction(summary["_source_text_facts"])
                + "The log and diffusion constraints are separate outputs for the target fault condition. "
                  "Use fault_plan and training examples for those outputs only. "
                  "Log must contain 2-3 timestamped lines and explicit trend=upward/downward/flat, "
                  "burst=present/absent, interruption=present/absent (one value each). "
                  "These log fields predict the future generated window. "
                  "Set ts_constraints.fault_type from fault_plan.fault_type. "
                  "Do not insert target fault diagnoses into the measured text. "
                  "Escape internal newlines. Do not add markdown fences.\n"
                + f"JSON schema: {json.dumps(schema)}\n"
                + f"fault_plan: {json.dumps(fault_plan or {})}\n"
                + f"training examples for log only: {json.dumps(real_fault_exemplars or [])}\n"
                + f"fused_state_stats for diffusion only: {json.dumps(fused_stats)}\n"
                + f"base_log: {base_log}\n"
            )
        return (
            "You are assisting multimodal decoding after a fused representation x has already been formed.\n"
            "Use fault_plan and the retrieved training fault examples for fault semantics; "
            "use fused_state_stats and window_summary for context.\n"
            "Return ONLY valid JSON and do not add markdown fences.\n"
            "The goal is to generate text/log under the same fault condition used by the time-series branch.\n"
            "Requirements:\n"
            "1) text must be one fluent prose paragraph of 2-4 sentences, at most 100 words, describing throughput, trend, load, shape, bursts, faults, and stability. Do not use bullets or repeat phrases.\n"
            "2) log must summarize the meaning of base_log in 2-3 short raw log lines with RFC3339 timestamps, LEVEL, event name, and concise key=value fields. Include key events only; do not enumerate each time step or repeat an event at many timestamps.\n"
            "2.0) Include all three explicit fields in log: trend=upward/downward/flat, "
            "burst=present/absent, interruption=present/absent. Choose ONE value per field. "
            "These are predictions about the future generated throughput window, not measured facts. "
            "Trend describes the whole window, not a brief local drop: upward/downward mean a "
            "time-throughput correlation at least +0.45 / at most -0.45; otherwise flat. "
            "Burst means at least one sample above the window mean plus two standard deviations. "
            "Interruption means more than 5 percent of samples have nonpositive throughput. "
            "Make text and ts_constraints express the same predictions. Do not substitute "
            "fault-plan drop_ratio, burst_ratio or drift for these observable fields.\n"
            "2.1) text and log must be JSON strings; escape internal newlines as \\n. Complete all four top-level fields and close the JSON object.\n"
            "2.5) if fault_plan is provided, text/log must be semantically consistent with that target fault condition.\n"
            "2.6) training fault examples show possible manifestations, not the target window. "
            "Do not copy their timestamps, identifiers, or exact measurements. "
            "Do not assert exact values from window_summary as measurements of the future generated window.\n"
            "3) ts_constraints.fault_type MUST be set from fault_plan.fault_type — this is the most critical field for guiding time-series generation.\n"
            "4) ts_constraints and condition_text summarize the shared condition for later checks.\n\n"
            f"JSON schema example:\n{json.dumps(schema, ensure_ascii=False)}\n\n"
            f"fused_state_stats:\n{json.dumps(fused_stats, ensure_ascii=False)}\n\n"
            f"window_summary:\n{json.dumps(summary, ensure_ascii=False)}\n\n"
            f"fault_plan:\n{json.dumps(fault_plan or {}, ensure_ascii=False)}\n\n"
            f"real_fault_exemplars_from_training_only:\n{json.dumps(real_fault_exemplars or [], ensure_ascii=False)}\n\n"
            f"base_text:\n{base_text}\n\n"
            f"base_log:\n{base_log}\n"
        )

    def _rerank_prompt(
        self,
        fused_stats: Dict[str, Any],
        summary: Dict[str, Any],
        candidates: list,
        modality: str = "text",
        fault_plan: Optional[Dict[str, Any]] = None,
    ) -> str:
        mode = "text" if str(modality).lower().strip() == "text" else "log"
        schema = {
            "best_index": 0,
            "scores": [0.0],
            "reason": "short reason",
        }
        return (
            "You are reranking candidate generations for a multimodal decoder.\n"
            f"Modality={mode}. Choose the candidate that is most consistent with fused_state_stats, window_summary, and fault_plan.\n"
            "For text: prefer long-sentence fluency, semantic completeness, and fault consistency.\n"
            "For log: prefer strict structure, timestamp/level/event fields, and fault consistency.\n"
            "Return ONLY JSON with this schema:\n"
            f"{json.dumps(schema, ensure_ascii=False)}\n\n"
            f"fused_state_stats:\n{json.dumps(fused_stats, ensure_ascii=False)}\n\n"
            f"window_summary:\n{json.dumps(summary, ensure_ascii=False)}\n\n"
            f"fault_plan:\n{json.dumps(fault_plan or {}, ensure_ascii=False)}\n\n"
            f"candidates:\n{json.dumps(candidates, ensure_ascii=False)}\n"
        )

    def refine_from_fused_state(
        self,
        fused_state: np.ndarray,
        summary: Dict[str, Any],
        base_text: str,
        base_log: str,
        fault_plan: Optional[Dict[str, Any]] = None,
        real_fault_exemplars: Optional[List[Dict[str, Any]]] = None,
    ) -> QwenDecision:
        return self.refine_from_fused_state_batch([{
            "fused_state": fused_state,
            "summary": summary,
            "base_text": base_text,
            "base_log": base_log,
            "fault_plan": fault_plan,
            "real_fault_exemplars": real_fault_exemplars,
        }])[0]

    @classmethod
    def _decision_from_json(
        cls, raw: str, fallback: QwenDecision, fault_plan: Dict[str, Any]
    ) -> Optional[QwenDecision]:
        parsed = cls._extract_json(raw)
        if not isinstance(parsed, dict):
            return None
        text = parsed.get("text")
        log = parsed.get("log")
        if not isinstance(text, str) or not text.strip() or not isinstance(log, str) or not log.strip():
            return None
        # Retry missing claims before TS sampling; never backfill from the TS
        # being evaluated, which would manufacture agreement.
        from eval_utils.fault_consistency import _claims
        claims = _claims(log)
        if any(claims.get(key) is None for key in ("trend", "burst", "interruption")):
            return None
        constraints = parsed.get("ts_constraints")
        constraints = dict(constraints) if isinstance(constraints, dict) else dict(fallback.ts_constraints)
        fault_type = str(fault_plan.get("fault_type", "")).strip()
        if fault_type:
            constraints["fault_type"] = fault_type
        condition_text = parsed.get("condition_text")
        if not isinstance(condition_text, str) or not condition_text.strip():
            condition_text = fallback.condition_text
        return QwenDecision(
            text=text.strip(),
            log=log.strip(),
            ts_constraints=constraints,
            condition_text=condition_text.strip(),
            generation_source="qwen",
        )

    def rerank_candidates_from_fused_state(
        self,
        fused_state: np.ndarray,
        summary: Dict[str, Any],
        candidates: list,
        modality: str = "text",
        fault_plan: Optional[Dict[str, Any]] = None,
    ):
        return self.rerank_candidates_batch_from_fused_state([{
            "fused_state": fused_state,
            "summary": summary,
            "candidates": candidates,
            "fault_plan": fault_plan,
        }], modality=modality)[0]

    def rerank_candidates_batch_from_fused_state(
        self,
        items: List[Dict[str, Any]],
        modality: str = "text",
    ) -> List[Tuple[str, List[float]]]:
        reqs = [dict(x or {}) for x in list(items or [])]
        if not reqs:
            return []
        mode = "text" if str(modality).lower().strip() == "text" else "log"
        out: List[Tuple[str, List[float]]] = []
        prompts: List[str] = []
        prompt_owner: List[int] = []
        for i, r in enumerate(reqs):
            cands = [str(x).strip() for x in list(r.get("candidates", []) or []) if str(x).strip()]
            if not cands:
                out.append(("", []))
                continue
            if len(cands) == 1:
                out.append((cands[0], [1.0]))
                continue
            fused_stats = self.summarize_fused_state(np.asarray(r.get("fused_state", np.zeros((0,), dtype=np.float32))))
            if not self.is_available():
                out.append((cands[0], [1.0] + [0.0] * (len(cands) - 1)))
                continue
            summary = dict(r.get("summary", {}) or {})
            fault_plan = r.get("fault_plan", {}) if isinstance(r.get("fault_plan"), dict) else {}
            prompts.append(
                self._rerank_prompt(
                    fused_stats=fused_stats,
                    summary=summary,
                    candidates=cands,
                    modality=mode,
                    fault_plan=fault_plan,
                )
            )
            prompt_owner.append(i)
            out.append((cands[0], [1.0] + [0.0] * (len(cands) - 1)))

        if len(prompts) == 0 or not self.is_available():
            return out

        generated = self._batched_generate(prompts, max_new_tokens=min(self.max_new_tokens, 160))
        for pi, raw in enumerate(generated):
            oi = int(prompt_owner[pi]) if pi < len(prompt_owner) else -1
            if oi < 0 or oi >= len(reqs):
                continue
            cands = [str(x).strip() for x in list(reqs[oi].get("candidates", []) or []) if str(x).strip()]
            if len(cands) <= 1:
                continue
            parsed = self._extract_json(raw)
            if not isinstance(parsed, dict):
                continue
            idx = self._safe_int(parsed.get("best_index", 0), default=0)
            if idx < 0 or idx >= len(cands):
                idx = 0
            raw_scores = parsed.get("scores", [])
            scores: List[float] = []
            if isinstance(raw_scores, list):
                for ci in range(len(cands)):
                    val = raw_scores[ci] if ci < len(raw_scores) else 0.0
                    try:
                        scores.append(float(val))
                    except Exception:
                        scores.append(0.0)
            else:
                scores = [1.0 if ci == idx else 0.0 for ci in range(len(cands))]
            out[oi] = (cands[idx], scores)
        return out

    def refine_from_fused_state_batch(
        self,
        items: List[Dict[str, Any]],
    ) -> List[QwenDecision]:
        reqs = [dict(x or {}) for x in list(items or [])]
        if not reqs:
            return []
        fallbacks: List[QwenDecision] = []
        prompts: List[str] = []
        prompt_owner: List[int] = []
        for i, r in enumerate(reqs):
            fused_state = np.asarray(r.get("fused_state", np.zeros((0,), dtype=np.float32)))
            summary = dict(r.get("summary", {}) or {})
            base_text = str(r.get("base_text", ""))
            base_log = str(r.get("base_log", ""))
            fault_plan = r.get("fault_plan", {}) if isinstance(r.get("fault_plan"), dict) else {}
            exemplars = r.get("real_fault_exemplars", [])
            fb = self._fallback(summary, base_text, base_log, fault_plan=fault_plan)
            fallbacks.append(fb)
            if not self.is_available():
                continue
            fused_stats = self.summarize_fused_state(fused_state)
            prompts.append(self._prompt(
                fused_stats, summary, base_text, base_log,
                fault_plan=fault_plan, real_fault_exemplars=exemplars,
            ))
            prompt_owner.append(i)

        if len(prompts) == 0 or not self.is_available():
            return fallbacks

        generated = self._batched_generate(prompts, max_new_tokens=self.max_new_tokens)
        out: List[QwenDecision] = list(fallbacks)
        failed: List[int] = []
        for pi, raw in enumerate(generated):
            oi = int(prompt_owner[pi]) if pi < len(prompt_owner) else -1
            if oi < 0 or oi >= len(out):
                continue
            plan = reqs[oi].get("fault_plan")
            plan = plan if isinstance(plan, dict) else {}
            decision = self._decision_from_json(raw, fallbacks[oi], plan)
            if decision is None:
                failed.append(pi)
            else:
                out[oi] = decision
        if failed:
            retry_tokens = max(512, self.max_new_tokens + 256)
            retried = self._batched_generate([prompts[i] for i in failed], max_new_tokens=retry_tokens)
            remaining = 0
            for pi, raw in zip(failed, retried):
                oi = int(prompt_owner[pi])
                plan = reqs[oi].get("fault_plan")
                plan = plan if isinstance(plan, dict) else {}
                decision = self._decision_from_json(raw, fallbacks[oi], plan)
                if decision is None:
                    remaining += 1
                else:
                    out[oi] = decision
            remaining += max(0, len(failed) - len(retried))
            if remaining:
                print(
                    f"[QWEN] {remaining}/{len(prompts)} condition responses invalid after "
                    f"retry; deterministic fallback used"
                )
        return out

    @staticmethod
    def _clamp01(v: Any, default: float = 0.0) -> float:
        try:
            return float(np.clip(float(v), 0.0, 1.0))
        except Exception:
            return float(default)

    @staticmethod
    def _safe_int(v: Any, default: int = 0) -> int:
        try:
            if v is None:
                return int(default)
            return int(v)
        except Exception:
            try:
                return int(float(v))
            except Exception:
                return int(default)

    @staticmethod
    def _token_set(text: str) -> set:
        return set(re.findall(r"[a-z0-9_]+", str(text or "").lower()))

    @staticmethod
    def _label_variants(value: Any) -> List[str]:
        s = str(value or "").strip().lower()
        if not s:
            return []
        out = {s, s.replace("_", " "), s.replace("_", "")}
        return sorted(x for x in out if x)

    def _fallback_consistency_score(
        self,
        summary: Dict[str, Any],
        text: str,
        log: str,
        fault_plan: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        text_l = str(text or "").lower()
        log_l = str(log or "").lower()
        expected = [
            summary.get("protocol", ""),
            summary.get("trend", ""),
            summary.get("load_level", ""),
            summary.get("shape", ""),
            summary.get("stability", ""),
        ]

        def _hit_ratio(target: str) -> float:
            hits = 0
            total = 0
            for item in expected:
                vs = self._label_variants(item)
                if not vs:
                    continue
                total += 1
                if any(v in target for v in vs):
                    hits += 1
            if total <= 0:
                return 0.0
            return float(hits) / float(total)

        text_ts = _hit_ratio(text_l)
        log_sem = _hit_ratio(log_l)
        log_struct = 0.0
        if re.search(r"\d{4}-\d{2}-\d{2}t\d{2}:\d{2}:\d{2}", log_l):
            log_struct += 0.4
        if "=" in str(log or ""):
            log_struct += 0.3
        if any(level in log_l for level in [" info ", " warn ", " error ", " debug ", "\ninfo ", "\nwarn ", "\nerror ", "\ndebug "]):
            log_struct += 0.3
        log_ts = self._clamp01(0.7 * log_sem + 0.3 * log_struct)

        t_set = self._token_set(text_l)
        l_set = self._token_set(log_l)
        inter = len(t_set.intersection(l_set))
        union = len(t_set.union(l_set))
        text_log = float(inter) / float(union) if union > 0 else 0.0

        p = dict(fault_plan or {})
        fault_type = str(p.get("fault_type", "")).strip().lower()
        if fault_type:
            fvars = self._label_variants(fault_type)
            type_hit = 1.0 if any(v in text_l or v in log_l for v in fvars) else 0.0
            fault_kw = 1.0 if ("fault" in text_l or "fault" in log_l) else 0.0
            fault_alignment = self._clamp01(0.65 * type_hit + 0.35 * fault_kw)
        else:
            fault_alignment = 1.0

        overall = self._clamp01(0.35 * text_ts + 0.35 * log_ts + 0.2 * text_log + 0.1 * fault_alignment)
        issues = []
        if text_ts < 0.5:
            issues.append("text is weakly aligned with time-series summary")
        if log_ts < 0.5:
            issues.append("log is weakly aligned or not structured enough")
        if text_log < 0.2:
            issues.append("text/log semantic overlap is low")
        if fault_alignment < 0.5:
            issues.append("fault semantics are weak")
        return {
            "overall": overall,
            "text_ts": self._clamp01(text_ts),
            "log_ts": self._clamp01(log_ts),
            "text_log": self._clamp01(text_log),
            "fault_alignment": self._clamp01(fault_alignment),
            "issues": issues,
            "scorer": "fallback",
        }

    def _consistency_prompt(
        self,
        summary: Dict[str, Any],
        text: str,
        log: str,
        fault_plan: Optional[Dict[str, Any]] = None,
        ts_constraints: Optional[Dict[str, Any]] = None,
        condition_text: str = "",
    ) -> str:
        schema = {
            "overall": 0.0,
            "text_ts": 0.0,
            "log_ts": 0.0,
            "text_log": 0.0,
            "fault_alignment": 0.0,
            "issues": ["short issue"],
        }
        return (
            "You are a strict posterior tri-modal consistency judge for network generation.\n"
            "Evaluate semantic consistency among: generated time-series summary, generated text, and generated log.\n"
            "Return ONLY one JSON object without markdown.\n"
            "Scoring rules: each score must be in [0,1].\n"
            "- text_ts: whether text matches time-series semantics.\n"
            "- log_ts: whether log matches time-series semantics and keeps structured log style.\n"
            "- text_log: whether text and log describe the same window.\n"
            "- fault_alignment: whether fault semantics match fault_plan when provided.\n"
            "- overall: holistic consistency score.\n\n"
            f"JSON schema:\n{json.dumps(schema, ensure_ascii=False)}\n\n"
            f"time_series_summary:\n{json.dumps(summary, ensure_ascii=False)}\n\n"
            f"fault_plan:\n{json.dumps(fault_plan or {}, ensure_ascii=False)}\n\n"
            f"ts_constraints:\n{json.dumps(ts_constraints or {}, ensure_ascii=False)}\n\n"
            f"condition_text:\n{condition_text}\n\n"
            f"text:\n{text}\n\n"
            f"log:\n{log}\n"
        )

    def score_triplet_consistency(
        self,
        summary: Dict[str, Any],
        text: str,
        log: str,
        fault_plan: Optional[Dict[str, Any]] = None,
        ts_constraints: Optional[Dict[str, Any]] = None,
        condition_text: str = "",
    ) -> Dict[str, Any]:
        fallback = self._fallback_consistency_score(summary, text, log, fault_plan=fault_plan)
        if not self.is_available():
            return fallback

        prompt = self._consistency_prompt(
            summary=summary,
            text=text,
            log=log,
            fault_plan=fault_plan,
            ts_constraints=ts_constraints,
            condition_text=condition_text,
        )
        try:
            parsed = self._extract_json(self._batched_generate(
                [prompt], max_new_tokens=min(self.max_new_tokens, 220)
            )[0])
            if not isinstance(parsed, dict):
                return fallback

            text_ts = self._clamp01(parsed.get("text_ts", fallback["text_ts"]), fallback["text_ts"])
            log_ts = self._clamp01(parsed.get("log_ts", fallback["log_ts"]), fallback["log_ts"])
            text_log = self._clamp01(parsed.get("text_log", fallback["text_log"]), fallback["text_log"])
            fault_alignment = self._clamp01(parsed.get("fault_alignment", fallback["fault_alignment"]), fallback["fault_alignment"])
            if "overall" in parsed:
                overall = self._clamp01(parsed.get("overall", fallback["overall"]), fallback["overall"])
            else:
                overall = self._clamp01(0.35 * text_ts + 0.35 * log_ts + 0.2 * text_log + 0.1 * fault_alignment, fallback["overall"])

            issues_raw = parsed.get("issues", [])
            if isinstance(issues_raw, list):
                issues = [str(x).strip() for x in issues_raw if str(x).strip()]
            elif str(issues_raw).strip():
                issues = [str(issues_raw).strip()]
            else:
                issues = []
            return {
                "overall": overall,
                "text_ts": text_ts,
                "log_ts": log_ts,
                "text_log": text_log,
                "fault_alignment": fault_alignment,
                "issues": issues,
                "scorer": "qwen",
            }
        except Exception:
            return fallback

    def _repair_prompt(
        self,
        summary: Dict[str, Any],
        text: str,
        log: str,
        fault_plan: Optional[Dict[str, Any]] = None,
        ts_constraints: Optional[Dict[str, Any]] = None,
        condition_text: str = "",
    ) -> str:
        schema = {"text": "repaired text", "log": "repaired log", "reason": "short reason"}
        return (
            "You are repairing cross-modal semantic mismatch.\n"
            "Rewrite text and log so they are semantically consistent with time_series_summary.\n"
            "The text must be a natural long-sentence paragraph describing the network window in prose — do not use short bullet-like fragments.\n"
            "Log must use raw lines with RFC3339 timestamp, LEVEL, event_name, key=value format.\n"
            "Return ONLY JSON without markdown.\n\n"
            f"JSON schema:\n{json.dumps(schema, ensure_ascii=False)}\n\n"
            f"time_series_summary:\n{json.dumps(summary, ensure_ascii=False)}\n\n"
            f"fault_plan:\n{json.dumps(fault_plan or {}, ensure_ascii=False)}\n\n"
            f"ts_constraints:\n{json.dumps(ts_constraints or {}, ensure_ascii=False)}\n\n"
            f"condition_text:\n{condition_text}\n\n"
            f"current_text:\n{text}\n\n"
            f"current_log:\n{log}\n"
        )

    def repair_from_ts_summary(
        self,
        summary: Dict[str, Any],
        text: str,
        log: str,
        fault_plan: Optional[Dict[str, Any]] = None,
        ts_constraints: Optional[Dict[str, Any]] = None,
        condition_text: str = "",
    ) -> Tuple[str, str]:
        base_text = str(text or "").strip()
        base_log = str(log or "").strip()
        fallback = self._fallback(summary, base_text, base_log, fault_plan=fault_plan)
        if not self.is_available():
            repaired_text = base_text or fallback.text
            repaired_log = base_log or fallback.log
            return repaired_text, repaired_log

        prompt = self._repair_prompt(
            summary=summary,
            text=base_text,
            log=base_log,
            fault_plan=fault_plan,
            ts_constraints=ts_constraints,
            condition_text=condition_text,
        )
        try:
            parsed = self._extract_json(self._batched_generate(
                [prompt], max_new_tokens=self.max_new_tokens
            )[0])
            if not isinstance(parsed, dict):
                return base_text or fallback.text, base_log or fallback.log
            repaired_text = str(parsed.get("text", base_text)).strip() or base_text or fallback.text
            repaired_log = str(parsed.get("log", base_log)).strip() or base_log or fallback.log
            return repaired_text, repaired_log
        except Exception:
            return base_text or fallback.text, base_log or fallback.log

    def _triplet_rerank_prompt(self, candidates: List[Dict[str, Any]]) -> str:
        schema = {
            "best_index": 0,
            "scores": [0.0],
            "reason": "short reason",
        }
        records = [tuple(line for line in str((item if isinstance(item, dict) else {}).get('log', '')).splitlines()
                         if line.startswith('DIAGNOSTIC scope=scene_record ')) for item in candidates]
        shared_record = len(set(records)) <= 1
        compact = []
        for i, item in enumerate(candidates):
            d = item if isinstance(item, dict) else {}
            compact.append(
                {
                    "index": int(i),
                    "time_series_summary": d.get("summary", {}),
                    "fault_plan": d.get("fault_plan", {}),
                    "text": str(d.get("text", "")),
                    # Scene records are identical for candidates drawn under
                    # one condition. Keep them in outputs, omit from TS ranking.
                    "log": '\n'.join(line for line in str(d.get('log', '')).splitlines()
                                     if not (shared_record and line.startswith('DIAGNOSTIC scope=scene_record '))),
                }
            )
        return (
            "You are selecting the best triplet among multiple generation candidates.\n"
            "Each candidate contains time_series_summary, text, and log for the same target window.\n"
            "Select the candidate with the strongest cross-modal semantic consistency and fault alignment.\n"
            "Use supported observations and warnings. Do not require or invent timestamps, fault causes or event fields.\n"
            "Return ONLY one JSON object without markdown.\n"
            f"JSON schema:\n{json.dumps(schema, ensure_ascii=False)}\n\n"
            f"candidates:\n{json.dumps(compact, ensure_ascii=False)}\n"
        )

    def select_best_triplet_from_candidates(
        self,
        candidates: List[Dict[str, Any]],
    ) -> Tuple[int, List[float], str]:
        cands = [c if isinstance(c, dict) else {} for c in list(candidates or [])]
        if not cands:
            return 0, [], "empty"
        if len(cands) == 1:
            return 0, [1.0], "single"

        fallback_scores = []
        for c in cands:
            s = self._fallback_consistency_score(
                summary=dict(c.get("summary", {}) or {}),
                text=str(c.get("text", "")),
                log=str(c.get("log", "")),
                fault_plan=(c.get("fault_plan", {}) if isinstance(c.get("fault_plan"), dict) else {}),
            )
            fallback_scores.append(float(s.get("overall", 0.0)))
        best_fallback = int(max(range(len(fallback_scores)), key=lambda i: fallback_scores[i]))
        if not self.is_available():
            return best_fallback, fallback_scores, "fallback"

        prompt = self._triplet_rerank_prompt(cands)
        try:
            parsed = self._extract_json(self._batched_generate(
                [prompt], max_new_tokens=min(self.max_new_tokens, 220)
            )[0])
            if not isinstance(parsed, dict):
                return best_fallback, fallback_scores, "fallback_parse"

            idx = self._safe_int(parsed.get("best_index", best_fallback), default=best_fallback)
            if idx < 0 or idx >= len(cands):
                idx = best_fallback

            scores_raw = parsed.get("scores", [])
            if isinstance(scores_raw, list):
                scores = []
                for i in range(len(cands)):
                    if i < len(scores_raw):
                        scores.append(self._clamp01(scores_raw[i], fallback_scores[i]))
                    else:
                        scores.append(self._clamp01(fallback_scores[i], fallback_scores[i]))
            else:
                scores = [self._clamp01(v, v) for v in fallback_scores]
            return idx, scores, "qwen"
        except Exception:
            return best_fallback, fallback_scores, "fallback_error"

    def select_best_triplet_batch(
        self,
        batch_candidates: List[List[Dict[str, Any]]],
    ) -> List[Tuple[int, List[float], str]]:
        groups = [list(g or []) for g in list(batch_candidates or [])]
        if not groups:
            return []

        fallbacks = []
        prompts = []
        prompt_owner = []
        for gi, cands in enumerate(groups):
            normalized = [c if isinstance(c, dict) else {} for c in cands]
            groups[gi] = normalized
            if len(normalized) <= 1:
                if len(normalized) == 0:
                    fallbacks.append((0, [], "empty"))
                else:
                    fallbacks.append((0, [1.0], "single"))
                continue
            scores = []
            for c in normalized:
                s = self._fallback_consistency_score(
                    summary=dict(c.get("summary", {}) or {}),
                    text=str(c.get("text", "")),
                    log=str(c.get("log", "")),
                    fault_plan=(c.get("fault_plan", {}) if isinstance(c.get("fault_plan"), dict) else {}),
                )
                scores.append(float(s.get("overall", 0.0)))
            best_fallback = int(max(range(len(scores)), key=lambda i: scores[i])) if scores else 0
            fallbacks.append((best_fallback, scores, "fallback"))
            prompts.append(self._triplet_rerank_prompt(normalized))
            prompt_owner.append(gi)

        results = list(fallbacks)
        if not self.is_available() or len(prompts) == 0:
            return results

        generated = self._batched_generate(prompts, max_new_tokens=min(self.max_new_tokens, 220))
        for pi, raw in enumerate(generated):
            gi = int(prompt_owner[pi]) if pi < len(prompt_owner) else -1
            if gi < 0 or gi >= len(groups):
                continue
            cands = groups[gi]
            fb_idx, fb_scores, _ = fallbacks[gi]
            parsed = self._extract_json(raw)
            if not isinstance(parsed, dict):
                results[gi] = (fb_idx, fb_scores, "fallback_parse")
                continue
            idx = self._safe_int(parsed.get("best_index", fb_idx), default=fb_idx)
            if idx < 0 or idx >= len(cands):
                idx = fb_idx
            raw_scores = parsed.get("scores", [])
            if isinstance(raw_scores, list):
                scores = []
                for i in range(len(cands)):
                    if i < len(raw_scores):
                        scores.append(self._clamp01(raw_scores[i], fb_scores[i] if i < len(fb_scores) else 0.0))
                    else:
                        base = fb_scores[i] if i < len(fb_scores) else 0.0
                        scores.append(self._clamp01(base, base))
            else:
                scores = [self._clamp01(v, v) for v in fb_scores]
            results[gi] = (idx, scores, "qwen")
        return results
