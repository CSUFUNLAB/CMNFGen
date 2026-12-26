from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import logging
import re
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT.parent / 'cross_modal_baselines' / 'LogSynthFSM'))
from logsynthfsm.llm.client import LLMResponse
from logsynthfsm.pipeline import (PipelineConfig, pipeline_parse_raw, pipeline_discover_states,
                                  pipeline_induce_schema, pipeline_synthesis_validation_loop)


class LocalQwen:
    def __init__(self):
        local = ROOT / 'Qwen2.5-3B-Instruct'
        self.tokenizer = AutoTokenizer.from_pretrained(local, local_files_only=True)
        self.model = AutoModelForCausalLM.from_pretrained(local, local_files_only=True,
                                                          torch_dtype=torch.bfloat16).to('cuda').eval()

    @torch.inference_mode()
    def complete(self, messages, *, temperature=0., response_format='json'):
        chat = [dict(role=m.role, content=m.content) for m in messages]
        if response_format == 'json':
            chat.insert(0, dict(role='system', content='Return one valid JSON object.'))
        ids = self.tokenizer.apply_chat_template(chat, tokenize=True, add_generation_prompt=True,
                                                 return_tensors='pt').to('cuda')
        args = {'do_sample': temperature > 0, 'max_new_tokens': 2048,
                'pad_token_id': self.tokenizer.eos_token_id}
        if temperature > 0:
            args['temperature'] = temperature
        output = self.model.generate(ids, **args)[0, ids.shape[-1]:]
        return LLMResponse(content=self.tokenizer.decode(output, skip_special_tokens=True),
                           model='local Qwen2.5-3B-Instruct')


def wifi_train_lines():
    lock = json.loads((ROOT / 'OUTPUT/Experimental results/scene_event_repair/resume_lock_profile.json').read_text())
    train = set(lock['split_manifest']['train'])
    paths = defaultdict(set)
    for source in lock['source_files']:
        path = Path(source)
        scene = next((parent.name for parent in path.parents if parent.name in train), None)
        warning = path.parent / 'warning.json'
        if scene is not None and warning.is_file():
            paths[scene].add(warning)
    events = []
    for j, (scene, files) in enumerate(sorted(paths.items()), start=1):
        rows = {}
        for path in sorted(files):
            for line in path.read_text(errors='replace').splitlines():
                try:
                    ev = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(ev, dict) or not {'code', 'level'} <= ev.keys():
                    continue
                key = tuple(str(ev.get(k, '')) for k in ('time', 'index', 'ip', 'code', 'level'))
                rows[key] = ev
        if len(rows) < 3:
            continue
        # Encode original code and level reversibly without making them numeric
        # arguments in the official generic log template extractor.
        for i, (_, ev) in enumerate(sorted(rows.items())[:8]):
            code, level = (str(ev[key]).encode().hex().translate(str.maketrans('0123456789', 'ghijklmnop'))
                           for key in ('code', 'level'))
            events.append(f'2026-01-01 00:00:{i:02d},000 WARN [wifi] WifiWarning: application_{j:03d}_0001 code{code} level{level}')
        if len(events) >= 40:
            break
    if not events:
        raise ValueError('No valid native warning rows in the locked train split')
    return events


def main():
    torch.manual_seed(123)
    logging.basicConfig(level=logging.INFO, format='%(levelname)s %(message)s')
    with TemporaryDirectory(prefix='mcfgen-logsynth-native-') as name:
        work = Path(name)
        raw = work / 'Hadoop_wifi_train.log'
        lines = wifi_train_lines()
        raw.write_text('\n'.join(lines) + '\n')
        config = PipelineConfig(
            raw_path=raw, dataset='Hadoop_wifi_train', budget=3, max_iterations=1,
            processed_dir=work / 'parsed', fsm_dir=work / 'fsm',
            relational_dir=work / 'rel', synthetic_dir=work / 'generated',
            graph_dir=work / 'graph', report_dir=work / 'report',
            state_max_templates=20, state_max_traces=10, state_max_trace_length=8,
            state_max_iterations=1, min_states=2, max_states=6, seed=123)
        client = LocalQwen()
        print('[SMOKE]', len(lines), 'real training events, local LLM backend', flush=True)
        parsed = pipeline_parse_raw(config, client)
        fsm = pipeline_discover_states(config, client, parsed)
        rel = pipeline_induce_schema(config, client, parsed, fsm)
        print('[RELATIONAL TABLES]', len(rel), flush=True)
        result = pipeline_synthesis_validation_loop(config, client)
        report = result['validation_report']
        print('[SMOKE GENERATION]', report.accepted, report.metrics, flush=True)


if __name__ == '__main__':
    main()
