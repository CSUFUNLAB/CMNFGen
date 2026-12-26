"""Thin training drivers for the downloaded upstream implementations."""
import re
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn
from torch.nn import functional as F

from benchmark import SEED, WORK, as_tensor, caption, score, ts_facts, train_loop


def train_opentslm(cohort, smoke):
    sys.path.insert(0, str(WORK / 'OpenTSLM/src'))
    from opentslm.model.llm.OpenTSLMSP import OpenTSLMSP

    model = OpenTSLMSP(llm_id=str(WORK / 'models/Gemma-3-270M'), device='cuda')
    model.load_from_file(str(WORK / 'models/OpenTSLM-m4-sp/model_checkpoint.pt'))
    train, test = (cohort[p] for p in ('train', 'test'))
    scale = np.log1p(train['target'][:, :, 0].clip(0)).std()
    center = np.log1p(train['target'][:, :, 0].clip(0)).mean()

    def series(block):
        return (np.log1p(block['common_ts']) - center) / scale

    fixed_train, fixed_test = series(train), series(test)
    targets = [caption(row) + model.get_eos_token() for row in ts_facts(train['common_ts'])]

    def examples(waves, indices, labels=None):
        rows = []
        for i in indices:
            row = dict(pre_prompt='Describe this network throughput time series.', time_series_text=['Throughput:'],
                       time_series=torch.as_tensor(waves[i:i+1], dtype=torch.float32),
                       post_prompt='Describe the trend, mean, standard deviation, minimum and maximum in bps.\n')
            if labels is not None:
                row['answer'] = labels[i]
            rows.append(row)
        return rows

    def fit_step(rng):
        return model.compute_loss(examples(fixed_train, rng.integers(len(fixed_train), size=4), targets))

    def evaluate(limit):
        generated = []
        for start in range(0, len(fixed_test), 32):
            samples = examples(fixed_test, range(start, min(start+32, len(fixed_test))))
            generated.extend(model.generate(samples, max_new_tokens=80, do_sample=False, use_cache=True))
        return score('ts_text', test, waves=test['common_ts'], descriptions=generated)

    train_loop('OpenTSLM', model, fit_step, evaluate, smoke, learning_rate=0.00008)


def scene_features(cohort):
    train = cohort['train']
    scaler = StandardScaler().fit(train['scene_x'])
    return [scaler.transform(cohort[p]['scene_x']) for p in ('train','validation','test')]


def train_logsynthfsm(cohort, smoke):
    sys.path.insert(0, str(WORK / 'LogSynthFSM'))
    from logsynthfsm.fsm.model import TemplateStateMapping
    from logsynthfsm.fsm.transition_estimator import estimate_transitions_from_events
    from logsynthfsm.synthesis.trace_generator import SynthesisPolicy, synthesize_tables

    train, validation, test = (cohort[p] for p in ('train','validation','test'))
    train_np, valid_np, test_np = scene_features(cohort)
    trains, tests = as_tensor(train_np), as_tensor(test_np)
    train_target = as_tensor(train['scene_y'])
    keys = cohort['alert_keys']
    templates = {str(i): f'code={code} level={level}' for i,(code,level) in enumerate(keys)}
    templates.update(start='scene started', end='scene finished')
    mapping = {key: str(i) for i,key in enumerate(keys)}
    records = []
    for i, events in enumerate(train['events']):
        sequence = ['start', *(mapping[key] for _,key in events), 'end']
        records.extend(dict(trace_id=str(i), line_number=str(j), template_id=template)
                       for j, template in enumerate(sequence))
    edges = estimate_transitions_from_events(records, [TemplateStateMapping(key,key) for key in templates])
    unique_counts = train['scene_y'].sum(1) + 2
    tables = {
        'Templates': [dict(template_id=key,template_text=value) for key,value in templates.items()],
        'StateTemplateMap': [dict(state_id=key,template_id=key) for key in templates],
        'Events': records, 'Traces': [], 'EventParams': [],
        'TraceSummary': [dict(n_events=str(count)) for count in unique_counts],
    }
    policy = SynthesisPolicy(max_path_length=int(unique_counts.max()), terminal_states={'end'})
    model = nn.Sequential(nn.Linear(trains.shape[-1], 48),nn.SiLU(),nn.Dropout(.15),
                          nn.Linear(48, len(keys))).cuda()
    common_text = []
    for y in train['scene_y'].T:
        if y.all() or not y.any():
            common_text.append(np.full(len(test_np),bool(y[0])))
        else:
            common_text.append(LogisticRegression(C=.1,max_iter=200,class_weight='balanced')
                               .fit(train_np,y).predict(test_np))
    common_text = np.stack(common_text,axis=1)
    pos_weight = ((len(train_target)-train_target.sum(0))/train_target.sum(0).clamp_min(1)).clamp(1, 4)

    def fit_step(rng):
        j = rng.integers(len(trains),size=24)
        return F.binary_cross_entropy_with_logits(model(trains[j]), train_target[j],pos_weight=pos_weight)

    def evaluate(limit):
        generated = []
        for i, probability in enumerate(model(tests).sigmoid().cpu().numpy()):
            tables['Transitions'] = [dict(src_state=edge.src_state,dst_state=edge.dst_state,
                                          prob=str(edge.prob*(.01+probability[int(edge.dst_state)]**2)
                                                   if edge.dst_state.isdigit() else edge.prob)) for edge in edges]
            result = synthesize_tables(tables,budget=1,policy=policy,seed=SEED+i)
            seen = {row['template_id'] for row in result['SyntheticEvents']}
            generated.append([str(j) in seen for j in range(len(keys))])
        return score('text_log',test,scene_text=common_text,scene_log=np.array(generated))

    train_loop('LogSynthFSM', model, fit_step, evaluate, smoke)


def train_netnomos(cohort, smoke):
    import pandas as pd

    sys.path[:0] = [str(WORK / 'LeJIT'), str(WORK / 'NetNomos')]
    from lejit.config import ModelSourceConfig
    from lejit.constraints import ConstraintProgram
    from lejit.modeling import build_model
    from lejit.rules import RuleBundle
    from lejit.schema import FieldArtifact, SchemaArtifact
    from lejit.tokenizer import RowSerializer, TokenVocabulary, SPECIAL_TOKENS, field_token
    from netnomos.ast import BoolAnd, Compare, Constant, Implies, SymbolRef
    from netnomos.dataset import PreparedDataset
    from netnomos.learners import LearnedRule
    from netnomos.specs import DatasetSpec, FieldSpec, SourceSpec, SourceType

    train, test = (cohort[p] for p in ('train','test'))
    target = train['target'][:, :, 0]
    positive = target[target > 0]
    edges = np.unique(np.quantile(np.log1p(positive), np.linspace(0, 1, 33)))
    positive_midpoints = np.expm1((edges[1:] + edges[:-1]) / 2)
    centers = np.r_[0, positive_midpoints]
    available = list(range(len(centers)))
    inputs = ['interrupt', 'burst', *[f'h{i}' for i in range(8)]]
    outputs = [f'y{i}' for i in range(8)]
    order = inputs + outputs

    def bins(x):
        positive_bin = 1 + np.searchsorted(edges[1:-1], np.log1p(x.clip(0)))
        return np.where(x > 0, positive_bin, 0).astype(int)

    def visible(block):
        return np.column_stack((block['common_log'], bins(block['history'][:,:,0]))).astype(int)

    observed = visible(train)
    y = bins(target)
    rows = pd.DataFrame(np.column_stack((observed,y)), columns=order)
    domains = {field: ([0,1] if field in inputs[:2] else available) for field in order}
    specs = {field: FieldSpec(name=field,value_type='integer') for field in order}
    spec = DatasetSpec(name='locked_network_windows', source=SourceSpec(type='csv'), fields=list(specs.values()))
    prepared = PreparedDataset(spec,SourceType.CSV,rows,specs,domains,{},{},[],{})
    schema = SchemaArtifact(dataset_name=spec.name,field_order=order,
                            fields={f: FieldArtifact(name=f,value_type='integer',encoding_kind='categorical',domain=domains[f])
                                    for f in order},context_families={})
    vocab = TokenVocabulary.from_schema(schema)
    serializer = RowSerializer(schema,vocab)
    learned = []
    for interrupt in (0,1):
        for burst in (0,1):
            examples = y[(observed[:,:2] == [interrupt,burst]).all(1)]
            if len(examples) < 4:
                continue
            antecedent = BoolAnd((Compare('=',SymbolRef('interrupt'),Constant(interrupt)),
                                  Compare('=',SymbolRef('burst'),Constant(burst))))
            for i, field in enumerate(outputs):
                low, high = map(int,(examples[:,i].min(),examples[:,i].max()))
                bound = BoolAnd((Compare('>=',SymbolRef(field),Constant(low)),Compare('<=',SymbolRef(field),Constant(high))))
                name = f'{interrupt}-{burst}-{field}'
                learned.append(LearnedRule(rule_id=name,formula=Implies(antecedent,bound),
                                           display=name,support=float(len(examples)/len(y)),source={'split':'train'}))
    constraints = ConstraintProgram(schema,prepared,RuleBundle(WORK,learned,{}))
    from lejit.sampler import DecoderState, StepwiseConstrainedSampler
    from lejit.config import DecodeConfig

    model = build_model(ModelSourceConfig(config_overrides=dict(n_positions=96,n_ctx=96,n_embd=128,n_layer=3,n_head=4)),
                        len(vocab.id_to_token)).cuda()
    decoder = StepwiseConstrainedSampler(model,schema,vocab,serializer,constraints,DecodeConfig(),device='cuda')
    candidate_masks = np.zeros((4,len(outputs),len(vocab.id_to_token)),dtype=bool)
    for interrupt in (0,1):
        for burst in (0,1):
            for i in range(len(outputs)):
                state = DecoderState(assignment={'interrupt':interrupt,'burst':burst},field_index=len(inputs)+i,
                                     phase='value')
                mask = decoder._allowed_token_ids(state)
                if not mask:
                    raise ValueError('Training-derived rules admit no values')
                candidate_masks[2*interrupt+burst,i,mask] = True
    candidates = torch.as_tensor(candidate_masks,device='cuda')
    tokens = torch.tensor([vocab.encode(serializer.serialize_row(row)) for row in rows.to_dict('records')],device='cuda')
    prompt_rows = [dict(zip(inputs,row,strict=True)) for row in visible(test).tolist()]
    prefix = torch.tensor([vocab.encode(serializer.serialize_prompt(row,inputs)) for row in prompt_rows],device='cuda')
    groups = torch.tensor([2*row['interrupt']+row['burst'] for row in prompt_rows],device='cuda')
    value_tokens = [dict((vocab.encode(serializer.encode_field_value(field,v))[0],v) for v in available) for field in outputs]

    def fit_step(rng):
        x = tokens[rng.integers(len(tokens),size=32)]
        labels = x.clone()
        labels[:,:prefix.shape[1]] = -100
        return model(input_ids=x,labels=labels,use_cache=False).loss

    def evaluate(limit):
        parts = []
        for start in range(0,len(prefix),64):
            seq = prefix[start:start+64]
            idx = groups[start:start+64]
            decoded = []
            for j, field in enumerate(outputs):
                lead = torch.full((len(seq),1),vocab.token_to_id[field_token(field)],device='cuda')
                seq = torch.cat((seq,lead),dim=1)
                logits = model(input_ids=seq,use_cache=False).logits[:,-1].float()
                logits = logits.masked_fill(~candidates[idx,j],-torch.inf)
                selected = torch.multinomial(logits.softmax(1),1)
                end = torch.full_like(lead,vocab.token_to_id[SPECIAL_TOKENS['end_field']])
                seq = torch.cat((seq,selected,end),dim=1)
                decoded.append([value_tokens[j][v] for v in selected.flatten().tolist()])
            parts.append(np.array(decoded).T)
        waves = centers[np.concatenate(parts)]
        return score('ts_log',test,waves=waves,flags=test['common_log'])

    train_loop('NetNomos',model,fit_step,evaluate,smoke,learning_rate=.0005)


def train_cps(cohort, smoke):
    from types import SimpleNamespace as NS
    from unittest.mock import patch

    sys.path.insert(0,str(WORK / 'TimeWeaver-CPS'))
    from timeseries_synthesis.models.diffusion_models.timeseries_diffusion_models.csdi_denoiser_v5 import CSDITSDenoiser_v5
    from timeseries_synthesis.utils import constrained_synthesis_utils as projection

    train, test = (cohort[p] for p in ('train','test'))
    logged = np.log1p(train['target'][:,:,0].clip(0))
    center, spread = logged.mean(), logged.std()
    true_wave = as_tensor((logged-center)/spread)[:,None,:]
    normalize = lambda series: as_tensor((np.log1p(series.clip(0))-center)/spread)
    fields = ('min and argmin', 'max and argmax')

    def visible(block):
        seed = block['common_ts'].copy()
        marked = np.flatnonzero(block['common_log'][:,0])
        seed[marked,seed[marked].argmin(1)] = 0.
        seed = normalize(seed)
        condition = torch.column_stack((normalize(block['history'][:,:,0]),as_tensor(block['common_log']),
                                        seed.amin(1),seed.amax(1)))
        return condition, seed[:,None,:]

    train_condition,_ = visible(train)
    test_condition,warm = visible(test)
    arch = NS(positional_embedding_dim=16,channels=32,channel_embedding_dim=8,n_heads=4,n_layers=2,
              metadata_encoder_config=NS(use_sa_layer=False,channels=32,dropout=.1))
    config = NS(device='cuda',denoiser_name='csdi_timeseries_denoiser_v5',csdi_timeseries_denoiser_v5_config=arch,
                training=NS(schedule='linear'),dataset_name='traffic',
                traffic_dataset=NS(num_channels=1,equality_constraints_to_extract=list(range(train_condition.shape[1])),
                                   time_series_length=8))
    model = CSDITSDenoiser_v5(config).cuda()
    model.diffusion_hyperparameters = model.calc_diffusion_hyperparams(50, .0001, .25, 'linear')
    alpha = model.diffusion_hyperparameters['Alpha_bar']

    def input_from(sample,condition):
        return dict(sample=sample, continuous_cond_input=condition,
                    discrete_cond_input=sample.new_zeros((len(sample),8,0)))

    def fit_step(rng):
        indices = rng.integers(len(true_wave),size=32)
        sample = true_wave[indices]
        t = torch.randint(len(alpha),(len(sample),),device='cuda')
        level = alpha[t,None,None]
        eps = torch.randn_like(sample)
        args = input_from(sample,train_condition[indices])
        args.update(noisy_sample=level.sqrt()*sample+(1-level).sqrt()*eps,diffusion_step=t)
        return F.mse_loss(model(args),eps)

    def penalty_project(estimates, constraints, penalty_coefficient, **kwargs):
        # Vectorized proximal solution for the fixed-position min/max value penalties.
        projected = estimates.copy()
        rows = np.arange(len(estimates))
        for field, extreme in zip(fields,('min','max'),strict=True):
            positions = constraints[field][f'arg{extreme}'][:,0].astype(int)
            expected = constraints[field][extreme][:,0]
            error = projected[rows,0,positions] - expected
            projected[rows,0,positions] = expected + np.sign(error)*np.maximum(np.abs(error)-penalty_coefficient/2,0)
        return projected

    def evaluate(limit):
        waves = []
        for start in range(0,len(warm),64):
            batch = dict(timeseries_full=warm[start:start+64], continuous_cond_input=test_condition[start:start+64],
                         discrete_label_embedding=warm.new_zeros((len(warm[start:start+64]),8,0)),
                         continuous_label_embedding=test_condition[start:start+64])
            with patch.object(model,'prepare_training_input',lambda row: input_from(row['timeseries_full'],row['continuous_cond_input'])), \
                 patch.object(projection,'project_all_samples_to_equality_constraints',penalty_project), \
                 patch.object(projection,'tqdm',lambda iterable,**_: iterable):
                output = projection.synthesis_via_projected_diffusion(batch,model,fields,
                             {'gamma_choice':'quad','projection_during_synthesis':'penalty_based'})['timeseries'][:,0]
            raw = np.expm1(np.clip(output*spread+center,0,25))
            raw[raw < 1e-5] = 0.
            waves.append(raw)
        return score('ts_log',test,waves=np.concatenate(waves),flags=test['common_log'])

    train_loop('CPS',model,fit_step,evaluate,smoke)


def train_genextract(cohort, smoke):
    from transformers import AutoModelForCausalLM, AutoModelForSeq2SeqLM, AutoTokenizer
    from transformers.masking_utils import create_causal_mask
    from peft import LoraConfig, get_peft_model
    sys.path.insert(0, str(WORK / 'GenExtract'))
    from warpper_rl import sort_data

    train, test = (cohort[p] for p in ('train','test'))
    train_x, _, test_x = scene_features(cohort)
    keys = cohort['alert_keys']
    qwen_path = WORK.parent / 'padqwen_unified_heads/Qwen2.5-3B-Instruct'
    bart_path = WORK / 'models/BART-large'
    tok = AutoTokenizer.from_pretrained(qwen_path,local_files_only=True)
    extractor_tok = AutoTokenizer.from_pretrained(bart_path,local_files_only=True)
    generator = AutoModelForCausalLM.from_pretrained(qwen_path,torch_dtype=torch.bfloat16,
                                                     local_files_only=True,attn_implementation='sdpa').cuda()
    extractor = AutoModelForSeq2SeqLM.from_pretrained(bart_path,torch_dtype=torch.bfloat16,
                                                      local_files_only=True,attn_implementation='sdpa').cuda()
    generator = get_peft_model(generator,LoraConfig(r=8,lora_alpha=32,lora_dropout=.05,target_modules=['q_proj','v_proj'],
                                layers_to_transform=[generator.config.num_hidden_layers-1,generator.config.num_hidden_layers-2],
                                layers_pattern='layers', task_type='CAUSAL_LM'))
    extractor = get_peft_model(extractor,LoraConfig(r=8,lora_alpha=32,lora_dropout=.05,target_modules=['q_proj','v_proj'],
                                                    task_type='SEQ_2_SEQ_LM'))
    models = nn.ModuleList((generator,extractor))
    tok.padding_side = 'left'
    qwen = generator.get_base_model()
    frozen = qwen.model.layers[:-2]
    decoder = qwen.model.layers[-2:]
    assert not any(p.requires_grad for p in frozen.parameters())
    assert not qwen.model.has_sliding_layers and all(layer.self_attn.attention_dropout == 0 for layer in frozen)
    frozen_states = {}

    def pair_fields(y):
        return '; '.join(f'code={code} level={level}' for (code,level), keep in zip(keys,y,strict=True) if keep) or 'none observed'

    def prompt(row):
        groups = np.asarray(row).reshape(3,-1)
        summary = ' / '.join(','.join(f'{value:.1f}' for value in group[[0,1,5,8,11,17,21]]) for group in groups)
        return f'Network probe statistics by group: {summary}. State the observed alerts in Context and list them in Events.\n'

    descriptions = ['Scene warnings (scope=scene_record): ' + pair_fields(row) + '.' for row in train['scene_y']]
    events = [pair_fields(row) for row in train['scene_y']]
    prompts = [prompt(row) for row in train_x]
    test_prompts = [prompt(row) for row in test_x]
    start_ids = [tok.encode(s,add_special_tokens=False) for s in prompts]
    target_ids = [tok.encode(f'Context: {description}\nEvents: {event}'+tok.eos_token,add_special_tokens=False)
                  for description,event in zip(descriptions,events,strict=True)]

    def gen_batch(prefix, suffix):
        max_len = max(len(p)+len(s) for p,s in zip(prefix,suffix,strict=True))
        tokens, labels, masks = [], [], []
        for p,s in zip(prefix,suffix,strict=True):
            padding = max_len-len(p)-len(s)
            tokens.append(p+s+[tok.pad_token_id]*padding)
            labels.append([-100]*len(p)+s+[-100]*padding)
            masks.append([1]*(len(p)+len(s))+[0]*padding)
        return {key:torch.tensor(values,device='cuda') for key,values in
                dict(input_ids=tokens,labels=labels,attention_mask=masks).items()}

    def bart_batch(source, target):
        b = extractor_tok(source,padding=True,return_tensors='pt').to('cuda')
        labels = extractor_tok(target,padding=True,return_tensors='pt').input_ids.to('cuda')
        b['labels'] = labels.masked_fill(labels==extractor_tok.pad_token_id,-100)
        return b

    def token_nll(logits, labels):
        losses = F.cross_entropy(logits.float().transpose(1,2), labels, reduction='none')
        return losses.sum(1) / (labels != -100).sum(1).clamp_min(1)

    def layer_inputs(hidden, mask):
        position = torch.arange(hidden.shape[1], device=hidden.device)
        position_ids = position.unsqueeze(0)
        return {
            'attention_mask': create_causal_mask(qwen.config, hidden, mask, position, None, position_ids),
            'position_ids': position_ids, 'cache_position': position,
            'position_embeddings': qwen.model.rotary_emb(hidden, position_ids),
            'use_cache': False,
        }

    @torch.no_grad()
    def cache_frozen(records):
        empty = [tokens for tokens in dict.fromkeys(records) if tokens not in frozen_states]
        if empty:
            batch = gen_batch([list(tokens) for tokens in empty], [[] for _ in empty])
            hidden = qwen.model.embed_tokens(batch['input_ids'])
            kw = layer_inputs(hidden, batch['attention_mask'])
            for layer in frozen:
                hidden = layer(hidden, **kw)
            for tokens, row in zip(empty, hidden, strict=True):
                frozen_states[tokens] = row[:len(tokens)].contiguous().clone()

    def train_generator(prefix, suffix):
        records = [tuple(p+s) for p,s in zip(prefix, suffix, strict=True)]
        cache_frozen(records)
        hidden = nn.utils.rnn.pad_sequence([frozen_states[tokens] for tokens in records], batch_first=True)
        batch = gen_batch(prefix, suffix)
        labels = batch['labels'][:, 1:]
        kw = layer_inputs(hidden, batch['attention_mask'])
        for layer in decoder:
            hidden = layer(hidden, **kw)
        hidden = qwen.model.norm(hidden[:, :-1])
        kept = labels != -100
        selected = qwen.lm_head(hidden[kept])
        losses = F.cross_entropy(selected.float(), labels[kept], reduction='none')
        groups = kept.nonzero()[:, 0]
        return torch.zeros(len(records), device='cuda').scatter_add(0, groups, losses) / kept.sum(1).clamp_min(1)

    def parse(text):
        pairs = {(int(x),int(y)) for x,y in re.findall(r'code\s*[=:]\s*(\d+)\s*[, ]*level\s*[=:]\s*(\d+)',text,re.I)}
        return np.array([key in pairs for key in keys])

    @torch.no_grad()
    def refresh_pseudo(rng):
        candidates = []
        models.eval()
        picked = rng.choice(len(prompts), size=4 if smoke else 48, replace=False)
        for start in range(0, len(picked), 8):
            ids = picked[start:start+8]
            batch = tok([prompts[i] for i in ids], padding=True, return_tensors='pt').to('cuda')
            generated = generator.generate(**batch, max_new_tokens=96, num_return_sequences=2, do_sample=True,
                                           top_p=.95, temperature=.7, pad_token_id=tok.pad_token_id,
                                           return_dict_in_generate=True, output_scores=True)
            suffix = generated.sequences[:, batch.input_ids.shape[1]:]
            transition = generator.compute_transition_scores(generated.sequences, generated.scores, normalize_logits=True)
            valid = suffix.ne(tok.pad_token_id)
            generator_cost = -(transition * valid).sum(1) / valid.sum(1).clamp_min(1)
            decoded = tok.batch_decode(suffix, skip_special_tokens=True)
            rows = [re.split(r'\n?Events:\s*', sample, maxsplit=1) for sample in decoded]
            valid_rows = [i for i, row in enumerate(rows)
                          if len(row) == 2 and (parse(row[1]).any() or 'none observed' in row[1].lower())]
            if not valid_rows:
                continue
            proof = [rows[i][0] for i in valid_rows]
            proposed = [rows[i][1] for i in valid_rows]
            b = bart_batch(proof, proposed)
            extractor_cost = token_nll(extractor(**b, use_cache=False).logits, b['labels']).tolist()
            for k, i in enumerate(valid_rows):
                sample = suffix[i].tolist()
                if tok.eos_token_id in sample:
                    sample = sample[:sample.index(tok.eos_token_id)+1]
                candidates.append({
                    'Event type': 'network warning',
                    'prefix': start_ids[ids[i//2]],
                    'suffix': sample,
                    'context': proof[k],
                    'event': proposed[k],
                    'cond_generator_nll': float(generator_cost[i]),
                    'extractor_nll': extractor_cost[k],
                })
        models.train()
        if not candidates:
            return []
        return [row for row in sort_data(candidates)['network warning'][:len(picked)] if row['reward'] > 0]

    step = 0
    pseudo = []
    def fit_step(rng):
        nonlocal step, pseudo
        step += 1
        if (smoke and step == 2) or (not smoke and step % 1000 == 0):
            pseudo = refresh_pseudo(rng)
            reusable = {tuple(p+s) for p,s in zip(start_ids,target_ids,strict=True)}
            for tokens in frozen_states.keys() - reusable:
                del frozen_states[tokens]
            print(f'[GenExtract] step={step} reward-weighted train candidates={len(pseudo)}', flush=True)
        j = rng.integers(len(train_x), size=2)
        p = pseudo[rng.integers(len(pseudo))] if pseudo else None
        prefix = [start_ids[i] for i in j]
        suffix = [target_ids[i] for i in j]
        contexts = [descriptions[i] for i in j]
        arguments = [events[i] for i in j]
        weights = [1., 1.]
        if p is not None:
            prefix.append(p['prefix'])
            suffix.append(p['suffix'])
            contexts.append(p['context'])
            arguments.append(p['event'])
            weights.append(p['reward'])
        generation_loss = train_generator(prefix, suffix)
        b = bart_batch(contexts, arguments)
        extraction_loss = token_nll(extractor(**b,use_cache=False).logits, b['labels'])
        weight = as_tensor(weights)
        return ((generation_loss + .25*extraction_loss) * weight).sum() / weight.sum()

    def evaluate(limit):
        text_predictions, log_predictions = [], []
        for start in range(0,len(test_prompts),6):
            prompts = tok(test_prompts[start:start+6],return_tensors='pt',padding=True).to('cuda')
            result = generator.generate(**prompts,max_new_tokens=100,num_return_sequences=3,do_sample=True,
                                        top_p=.95,temperature=.45,pad_token_id=tok.pad_token_id)
            candidates = tok.batch_decode(result[:,prompts.input_ids.shape[1]:],skip_special_tokens=True)
            rows = [re.split(r'\n?Events:\s*',sample,maxsplit=1) for sample in candidates]
            prose = [row[0] for row in rows]
            structured = [row[1] if len(row)>1 else '' for row in rows]
            observed = [parse(x) for x in prose]
            proposed = [parse(x) for x in structured]
            b = extractor_tok(prose,padding=True,return_tensors='pt').to('cuda')
            checks = extractor_tok.batch_decode(extractor.generate(**b,max_new_tokens=56,do_sample=False),skip_special_tokens=True)
            checked = [parse(s) for s in checks]
            for group in range(0,len(rows),3):
                choice = max(range(group,group+3),key=lambda j: (
                    2*int((checked[j]&proposed[j]).sum())/max(1,int(checked[j].sum()+proposed[j].sum())),
                    len(rows[j])==2,
                ))
                text_predictions.append(observed[choice])
                log_predictions.append(proposed[choice])
        return score('text_log',test,scene_text=np.array(text_predictions),scene_log=np.array(log_predictions))

    train_loop('GenExtract',models,fit_step,evaluate,smoke,learning_rate=.00008)
