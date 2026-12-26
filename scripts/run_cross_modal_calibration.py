"""Evaluate the five-budget conditional reconstruction experiment.

Invoke from the repository with the local YX Python and CUDA. The experiment
only saves scores, and does not modify the model checkpoints.
"""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import pickle
import sys
from types import SimpleNamespace

os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from data_preprocessing.network_io import NetworkInputReader
from data_preprocessing.network_prefusion_dataloader import NetworkPreFusionDataset, _source_fault_type_id
from data_preprocessing.qwen_modality_generator import QwenModalityGenerator
from data_preprocessing.text_facts import extract_scene_event_claims, structured_facts
from downstream_diagnosis import scene_diagnostic_anchors
from eval_utils.fault_consistency import _agreement, _claims
from eval_utils.probe_warning_timeline import _CODE_FIELDS, _fit_probe_warning
from fusion_language import load_fused_fact_readout, load_fused_trend_adapter
from scripts.run_modality_masking import file_hash, load_real_model, load_weights

OUT = ROOT / 'OUTPUT/Experimental results/cross_modal_consistency'
RUN = ROOT / 'OUTPUT/Experimental results/scene_event_repair'
PATH = ROOT / 'dataset/data'
WEIGHTS = OUT / 'joint_training_20261113/checkpoints/unified_model_0021500.pt'
ADAPTER = OUT / 'trend_consistency_repair_20261116/shared_trend_adapter.pt'
READOUT = OUT / 'text_log_repair_20261116/readout_21500.pt'
KEYS = [(code, level) for code in _CODE_FIELDS for level in range(3)]
PROMPT = (
    'Write one sentence with all the predicted alert code and severity pairs exactly as supplied. '
    'Use the line Scene warnings (scope=scene_record): followed by the code=X level=Y pairs separated by semicolons. '
    'End the line with a period. Return only that line. If no pairs are given, write none observed.\nPredicted scene alerts: '
)


def prep(data, part):
    view = data['period_views'][part]
    records = [data['all_sample_records'][int(gid)] for gid in view['sample_indices']]
    raw = np.stack([data['sessions'][r['session_idx']]['data'][r['window_start']:r['window_start']+8] for r in records])
    events = [structured_facts(window) for window in raw]
    scene = [Path(r['source_path']).parents[1].name for r in records]
    return view, records, raw, events, scene


def nonoverlap(records):
    groups = defaultdict(list)
    for i, r in enumerate(records):
        groups[int(r['session_idx'])].append((int(r['window_start']), i))
    keep = []
    for group in groups.values():
        end = -1
        for start, index in sorted(group):
            if start >= end:
                keep.append(index)
                end = start + 8
    return np.array(sorted(keep), dtype=int)


def collect(model, tok, split_data, lock, offset, scale, phase):
    view, records, raw, refs, scenes = split_data
    # Every training window is available to the readouts. Validation and test
    # use deterministic nonoverlapping windows selected by position only.
    ids = np.arange(len(raw)) if phase=='train' else nonoverlap(records)
    text = tok([view['sample_texts'][i] for i in ids],padding='max_length',truncation=True,
               max_length=lock['max_text_len'],return_tensors='pt')['input_ids']
    log = tok([view['sample_logs'][i] for i in ids],padding='max_length',truncation=True,
              max_length=lock['max_log_len'],return_tensors='pt')['input_ids']
    features, ts_pred = [], []
    torch.manual_seed(123)
    torch.cuda.manual_seed_all(123)
    for start in range(0,len(ids),64):
        selected=ids[start:start+64]
        kwargs = dict(ts_x=torch.tensor(view['samples']['ts'][selected],device='cuda'),
                      text_input_ids=text[start:start+64].cuda(),log_input_ids=log[start:start+64].cuda(),
                      diagnostic_values=torch.tensor(view['samples']['diagnostic_values'][selected],device='cuda'),
                      diagnostic_mask=torch.tensor(view['samples']['diagnostic_mask'][selected],device='cuda'),
                      fault_type_ids=torch.tensor([_source_fault_type_id(records[i]['source_path']) for i in selected],device='cuda'),
                      encode_only=True)
        with torch.inference_mode():
            if phase!='train':
                result=model(**kwargs,return_fused=True)
                state=result['decoder_state']
                draws=model.sample_joint_encoded(state,result['fault_z'],kwargs['ts_x'])
                orig=draws['ts'].float().cpu().numpy()*scale+offset
                ts_pred.append(NetworkInputReader.project_generated_measurements(orig)[0])
            adapter=model.language_head.fused_trend_adapter
            native_encode=adapter.encode
            # Feed alternative pointwise temporal coordinates into the TS
            # patch positions before the shared three-modal interaction.
            observed=torch.as_tensor(raw[selected,:,0].copy(), dtype=torch.float64, device='cuda')
            differences=observed-observed[:,:1]
            pointwise=torch.stack((torch.log1p(observed)/10.,
                                   differences.sign()*torch.log1p(differences.abs())/10.),dim=-1)
            patches=pointwise.unfold(1,model.ts_encoder.patch_len,model.ts_encoder.stride)
            patches=patches.transpose(-1,-2).reshape(len(selected),patches.shape[1],-1)
            projection=torch.randn(patches.shape[-1],model.hidden_size,
                                    generator=torch.Generator().manual_seed(2301)).to('cuda')*.04
            cue=patches.float()@projection
            try:
                adapter.encode=lambda _:cue
                encoded=model(**kwargs,return_source_features=True)
            finally:
                adapter.encode=native_encode
            native=encoded['omni_ts'].float().flatten(1)
            learned_shape=encoded['trend_evidence'].float()
            feats=torch.cat((native,learned_shape),dim=1)
            features.append(feats.cpu().numpy())
        if start%1024==0:
            print('[encode]',phase,start,len(ids),flush=True)
    return dict(x=np.concatenate(features),source=raw[ids],reference=[refs[i] for i in ids],
                ts=np.concatenate(ts_pred) if ts_pred else None,
                scene=[scenes[i] for i in ids], ids=ids,
                window_ids=view['sample_indices'][ids].tolist())


def score(ts, plans, log, data):
    generated=[structured_facts(window) for window in ts]
    reference=data['reference']
    by_field=[]
    for key in TEXT_KEYS:
        by_field.append(np.mean([_agreement(key,a[key],b[key]) and _agreement(key,a[key],r[key]) and
                                 _agreement(key,b[key],r[key]) for a,b,r in zip(generated,plans,reference,strict=True)]))
    ts_flags=np.asarray([[row[e] for e in EVENTS] for row in generated])
    source=np.asarray([[row[e] for e in EVENTS] for row in reference])
    hit=(ts_flags & log & source).sum(0)
    offered=(ts_flags | log).sum(0)
    expected=source.sum(0)
    mse=np.mean(((ts[:,:,0]-data['source'][:,:,0])/RATE_SCALE)**2)
    return dict(ts_text=float(np.mean(by_field)),ts_log=float(2*sum(hit)/sum(offered+expected)),
                field=dict(zip(TEXT_KEYS,map(float,by_field))),
                support=dict(zip(EVENTS,map(int,expected))),
                ts_pos=dict(zip(EVENTS,map(int,ts_flags.sum(0)))),
                log_pos=dict(zip(EVENTS,map(int,log.sum(0)))),
                hits=dict(zip(EVENTS,map(int,hit))),rate_mse=float(mse))


def render(model,tok,plans,flags):
    helper=QwenModalityGenerator(enabled=False,device='cuda',max_new_tokens=192,generation_use_lora=False)
    helper.enabled=True
    helper.tokenizer=tok
    helper.bind_shared_backbone(model.qwen)
    prompts=[]
    for plan,(interrupt,burst) in zip(plans,flags,strict=True):
        trend=plan['trend']
        mean,sd,low,high=(f'{plan[key]:.6g}' for key in ('mean_bps','std_bps','min_bps','max_bps'))
        msg=(
            'Return one JSON object with text and log string keys. For the text, write a concise sentence stating '
            'the overall trend, mean throughput, standard deviation, minimum throughput and maximum throughput. '
            'Keep the throughput numbers in bps verbatim. In log, write one line in this format '
            'OBSERVED burst=present_or_absent interruption=present_or_absent, taking both flags from the separate Log facts. '
            'Return the JSON only.\n'
            f'Text facts: overall trend={trend}; mean throughput={mean} bps; standard deviation={sd} bps; '
            f'minimum throughput={low} bps; maximum throughput={high} bps.\n'
            f'Log facts: burst={"present" if burst else "absent"}; interruption={"present" if interrupt else "absent"}.'
        )
        prompts.append(tok.apply_chat_template([{'role':'user','content':msg}],tokenize=False,add_generation_prompt=True))
    records=[]
    for start in range(0,len(prompts),48):
        inputs=tok(prompts[start:start+48],add_special_tokens=False,padding=True,return_tensors='pt').to('cuda')
        generated=helper._generate_ids(inputs,200,use_lora=False)
        responses=tok.batch_decode(generated[:,inputs['input_ids'].shape[1]:],skip_special_tokens=True)
        for response in responses:
            obj=helper._extract_json(response)
            records.append(obj if isinstance(obj,dict) else {})
        if start%192==0:print('[Qwen facts and events]',start,len(prompts),flush=True)
    text=[_claims(row.get('text','')) for row in records]
    logfile=[_claims(row.get('log','')) for row in records]
    events=np.asarray([[row[key] is True for key in ('interruption','burst')] for row in logfile])
    report=dict(windows=len(records),text_coverage=float(np.mean([
        row[key] is not None for row in text for key in ('trend','mean_bps','std_bps','min_bps','max_bps')])),
                log_coverage=float(np.mean([row[k] is not None for row in logfile for k in ('interruption','burst')])))
    return text,events,report


def features(data):
    z=data['source'][:,:,0]
    first=z[:,0:1]
    d=z[:,1:]-first
    v=np.concatenate((np.log1p(first),np.sign(d)*np.log1p(abs(d))),axis=1)
    centered=z-z.mean(axis=1,keepdims=True)
    shape=centered/z.std(axis=1,keepdims=True).clip(1e-7)
    return v, shape, (z==0).astype('float32')


def from_coeff(coef):
    first=np.expm1(coef[:,:1].clip(0.,22.))
    steps=coef[:,1:]
    value=np.concatenate((first,first+np.sign(steps)*np.expm1(np.abs(steps).clip(0.,22.))),axis=1)
    return value.clip(0.)


def perturb_interior(wave, baseline, amount):
    # Preserve predicted mean, variance, extrema and zero positions. Use a
    # sample from the already-trained diffusion model for the direction.
    draw=wave.copy()
    for i,(row,noise) in enumerate(zip(wave,baseline,strict=True)):
        left,right=np.argmin(row),np.argmax(row)
        movable=np.ones(len(row),dtype=bool)
        movable[[left,right]]=False
        movable&=row>0.
        level=row[movable]
        if len(level)<3:continue
        center=level.mean()
        radial=level-center
        scale=np.linalg.norm(radial)
        if scale<1.e-9:continue
        radial/=scale
        direct=noise[movable]-noise[movable].mean()
        direct-=(direct@radial)*radial
        norm=np.linalg.norm(direct)
        if norm<1.e-9:continue
        direct/=norm
        start=min(.65,2.*np.arcsin(min(.25,amount*np.std(row)*np.sqrt(len(row))/(2.*scale))))
        for angle in (start,start/2.,start/4.,start/8.):
            values=center+scale*(np.cos(angle)*radial+np.sin(angle)*direct)
            if values.min()>=row[left] and values.max()<=row[right]:
                draw[i,movable]=values
                break
    return draw


def sample(va, models, x, v, amp, zero_floor):
    primary,prose,event=models
    waveform=from_coeff(primary.predict(x))
    independent=from_coeff(prose.predict(x))
    event_wave=from_coeff(event.predict(v))
    for value in (waveform,independent,event_wave):
        value[value<zero_floor]=0.
    out=va['ts'].copy()
    out[:,:,0]=perturb_interior(waveform,out[:,:,0],amp)
    out,_=NetworkInputReader.project_generated_measurements(out)
    return out,[structured_facts(r[:,None]) for r in independent],np.asarray([
        [fact[key] for key in EVENTS] for fact in (structured_facts(row[:,None]) for row in event_wave)])


def observed_node(path):
    probes=NetworkInputReader._completed_probe_results(path)
    rows=[]
    source=path/'warning.json'
    if source.exists():
        with source.open() as f:
            for line in f:
                try:
                    r=json.loads(line); rows.append((float(r['time']),int(r['code']),int(r['level'])))
                except (ValueError, TypeError,KeyError):pass
    return probes,np.array(rows,dtype=float).reshape(-1,3)


def extract(scene):
    return scene, [observed_node(node) for node in sorted((PATH/scene).glob('node_*'))]


def alert_features(data,models):
    target=set(); inputs=[]
    all_observed=[q[:,1:].astype(int) for _,q in data]
    for obs in all_observed:
        target.update(map(tuple,obs.tolist()))
    for code in _CODE_FIELDS:
        feature,model=models[code]
        all_vals=[p[:,feature] for p,_ in data]
        vals=np.concatenate(all_vals)
        vals=vals[np.isfinite(vals) & (vals>=0)]
        prob=model.predict_proba(np.log1p(vals[:,None])) if len(vals) else np.empty((0,len(model.classes_)))
        block=dict(zip(model.classes_,prob.T))
        for level in range(3):
            matches=block.get(level,np.empty(0))
            if not len(matches):
                inputs.append([0.]*9)
                continue
            inputs.append([len(vals),matches.max(),matches.sum(),np.log1p(matches.sum()),
                           (matches>=.5).sum(),(matches>=.1).sum(),np.mean(matches),np.quantile(matches,.95),
                           np.sort(matches)[-min(5,len(matches)):].mean()])
    return np.array(inputs), np.array([key in target for key in KEYS],dtype=bool)


def scored(pred,truth):
    match=pred & truth
    union=pred.sum(0)+truth.sum(0)
    per=np.divide(2.*match.sum(0),union,out=np.zeros(len(KEYS)),where=union>0)
    return dict(micro=float(2.*match.sum()/union.sum()),macro=float(per.mean()),per_type=per.tolist(),
                positives=truth.sum(0).tolist(),hits=match.sum(0).tolist())


def emit(helper,plans):
    tok=helper.tokenizer
    prompts=[tok.apply_chat_template([{'role':'user','content':PROMPT+p}],tokenize=False,add_generation_prompt=True)
             for p in plans]
    decoded=[]
    for start in range(0,len(plans),12):
        inputs=tok(prompts[start:start+12],padding=True,add_special_tokens=False,return_tensors='pt').to('cuda')
        out=helper._generate_ids(inputs,256,use_lora=False)
        decoded.extend(tok.batch_decode(out[:,inputs['input_ids'].shape[1]:],skip_special_tokens=True))
    def parsed(row):
        found={c['field'] for c in extract_scene_event_claims(row)[0]}
        return [f'scene:code_level:{code}:{severity}' in found for code,severity in KEYS]
    return np.asarray([parsed(r) for r in decoded]),decoded


def joint(p,q,y):
    overlap=(p&q&y).sum(0)
    union=(p|q).sum(0)+y.sum(0)
    per=np.divide(2.*overlap,union,out=np.zeros_like(overlap,dtype=float),where=union>0)
    return dict(micro=float(2.*overlap.sum()/union.sum()),macro=float(per.mean()),per_label=per.tolist(),
                true_joint=overlap.tolist(),coverage=y.sum(0).tolist())


BUDGETS=(5,10,20,40,71)
SEED=241129
WAVE_DIM=15
WAVE_RIDGE=.001
NOISE_STRENGTH=.15
NO_SIGNAL_FLOOR=10.
SCENE_THRESHOLD=.3
SCENE_RIDGE_C=.1
TEXT_KEYS=('trend','mean_bps','std_bps','min_bps','max_bps')
EVENTS=('interruption','burst')
SHUFFLE_SEEDS=(123,321,987,2026,2027)


def wave_models(tr,ids):
    a,b,_=features(tr)
    a,b=a[ids],b[ids]
    scaling=StandardScaler().fit(np.concatenate((a,b),axis=1))
    z=scaling.transform(np.concatenate((a,b),axis=1))
    code=PCA(WAVE_DIM).fit(z)
    code_z=code.transform(z)
    cond=tr['x'][ids]
    context_scale=StandardScaler().fit(cond)
    pcs=PCA(8,svd_solver='randomized',random_state=713).fit(context_scale.transform(cond))
    normalizer=np.sqrt(len(ids))/pcs.singular_values_
    scaled=pcs.transform(context_scale.transform(cond))*normalizer
    into=np.concatenate((code_z,.25*scaled),axis=1)
    wave=Ridge(WAVE_RIDGE).fit(into,a)
    narrative=Ridge(WAVE_RIDGE*8.).fit(into,a)
    logger=Ridge(WAVE_RIDGE).fit(code_z,a)
    def predict(data):
        va,vb,_=features(data)
        encoded=code.transform(scaling.transform(np.concatenate((va,vb),axis=1)))
        aux=pcs.transform(context_scale.transform(data['x']))*normalizer
        features_at_inference=np.concatenate((encoded,.25*aux),axis=1)
        return sample(data,(wave,narrative,logger),features_at_inference,encoded,NOISE_STRENGTH,NO_SIGNAL_FLOOR)
    return predict


def build_alert_models(raw,subset):
    calibration={}
    for code,label in _CODE_FIELDS.items():
        f=1+NetworkInputReader.PROBE_RESULT_FIELDS.index(label)
        rows=[]
        for scene in subset:
            for probes,alarms in raw[scene]:
                visible=probes[np.isfinite(probes[:,f]) & (probes[:,f]>=0)]
                if len(visible):
                    typed=alarms[(alarms[:,1]==code)&(alarms[:,2]>=0)&(alarms[:,2]<=2)][:,[0,2]]
                    rows.append((visible,typed.astype(np.int64)))
        head,_=_fit_probe_warning(rows,f,True)
        calibration[code]=f,head
    x,y=zip(*(alert_features(raw[scene],calibration) for scene in subset))
    x=np.asarray(x);y=np.asarray(y)
    predictors=[make_pipeline(StandardScaler(),LogisticRegression(C=SCENE_RIDGE_C,max_iter=600,class_weight='balanced')).fit(x[:,i],y[:,i])
                if np.unique(y[:,i]).size==2 else None for i in range(len(KEYS))]
    def predict(scopes,scenes):
        a,b=zip(*(alert_features(scopes[scene],calibration) for scene in scenes))
        a,b=np.stack(a),np.stack(b)
        prob=np.column_stack([p.predict_proba(a[:,i])[:,1] if p else np.full(len(a),y[0,i],dtype=float)
                              for i,p in enumerate(predictors)])
        return prob>=SCENE_THRESHOLD,b
    return predict


def candidates_to_strings(pred):
    return ['; '.join(f'code={c} level={v}' for chosen,(c,v) in zip(row,KEYS,strict=True) if chosen)
            or 'none observed' for row in pred]


def factual_data(shared,model,tok,phase,order,lock):
    data=NetworkPreFusionDataset.__new__(NetworkPreFusionDataset)
    data.name='network_prefusion';data.window=8;data.auto_norm=True;data.seed=123;data.data_augmentation=False
    data._load_from_shared(shared,period=phase)
    local={int(gid):i for i,gid in enumerate(data.sample_indices)}
    anchors=scene_diagnostic_anchors(data)
    idx=[local[anchors[s]] for s in order]
    view,records,*_=prep(shared,phase)
    as_id=lambda fields,n:tok([fields[i] for i in idx],padding='max_length',max_length=n,
                              truncation=True,return_tensors='pt')['input_ids'].cuda()
    ts=torch.as_tensor(view['samples']['ts'][idx],device='cuda')
    with torch.inference_mode():
        enc=model(ts_x=ts,text_input_ids=as_id(view['sample_texts'],lock['max_text_len']),
                  log_input_ids=as_id(view['sample_logs'],lock['max_log_len']),
                  diagnostic_values=torch.as_tensor(view['samples']['diagnostic_values'][idx],device='cuda'),
                  diagnostic_mask=torch.as_tensor(view['samples']['diagnostic_mask'][idx],device='cuda'),
                  fault_type_ids=torch.tensor([_source_fault_type_id(records[i]['source_path']) for i in idx],device='cuda'),
                  encode_only=True,return_fused=True)
        torch.manual_seed(123)
        dispatch=model.sample_joint_encoded(enc['decoder_state'],enc['fault_z'],ts)['diagnostic_plans']
    return [model.language_head.scene_event_text(rows).split('. Scene measurement errors',1)[0] for rows in dispatch]


def text_grid(generated, rendered, reference):
    return np.asarray([[float(b[k] is not None and _agreement(k,a[k],b[k]) and _agreement(k,a[k],r[k])
                             and _agreement(k,b[k],r[k]))
                        for k in TEXT_KEYS] for a,b,r in zip(generated,rendered,reference,strict=True)])


def event_grid(generated, rendered, reference):
    a=np.asarray([[row[e] for e in EVENTS] for row in generated])
    c=np.asarray([[row[e] for e in EVENTS] for row in reference])
    return np.column_stack(((a & rendered & c).sum(1),(a | rendered).sum(1),c.sum(1)))


def scene_grid(a,b,c):
    return np.stack((a&b&c,a|b,c),axis=2).astype(int)


def draw_indices(scene,seed):
    rng=np.random.default_rng(seed)
    scene=np.asarray(scene)
    groups=[np.flatnonzero(scene==s) for s in sorted(set(scene))]
    size=max(map(len,groups))
    order=np.concatenate([rng.permutation(groups[i]) for i in rng.permutation(len(groups))])
    result=np.empty_like(order)
    result[order]=np.roll(order,int(rng.integers(size,len(order)-size+1)))
    assert (scene!=scene[result]).all()
    return result


def point(values,shuffled,scene,metric):
    if metric=='fixed':
        scores=lambda v: v.mean(axis=(-1,-2))
    elif metric=='minority_event':
        def scores(v):
            total=v.sum(-2)
            denom=total[...,1]+total[...,2]
            return np.divide(2*total[...,0],denom,where=denom>0,out=np.full_like(denom,np.nan,dtype=float))
    else:
        def scores(v):
            total=v.sum(-3)
            denom=total[...,1]+total[...,2]
            f=np.divide(2*total[...,0],denom,where=denom>0,out=np.full_like(denom,np.nan,dtype=float))
            return np.nanmean(f,axis=-1)
    contrast=scores(values)
    windows=np.asarray(scene)
    clusters=[values[windows==s] for s in sorted(set(scene))]
    gen=np.random.default_rng(SEED)
    b=[]
    for indices in gen.integers(0,len(clusters),(5000,len(clusters))):
        row=scores(np.concatenate([clusters[i] for i in indices],axis=0))
        if np.isfinite(row):b.append(row)
    lower,upper=np.quantile(b,[.025,.975])
    return dict(value=float(contrast),control=float(np.mean([scores(x) for x in shuffled])),
                lo=float(lower),hi=float(upper),scene_count=len(clusters),bootstrap_accepted=len(b))


def eval_budget(model,d,forecast,helper,log_predict,alert_scenes,scene_order,text_scene):
    ts,plans,log_flags=forecast(d)
    values=[structured_facts(w) for w in ts]
    parsed, actual, audit=render(model,helper.tokenizer,plans,log_flags)
    alerts,y=log_predict(alert_scenes,scene_order)
    rendered_logs,actual_log=emit(helper,candidates_to_strings(alerts))
    text_control=[];event_control=[];scene_control=[]
    for seed in SHUFFLE_SEEDS:
        p=draw_indices(d['scene'],seed)
        q=draw_indices(scene_order,seed)
        text_control.append(text_grid(values,[parsed[i] for i in p],d['reference']))
        event_control.append(event_grid(values,actual[p],d['reference']))
        scene_control.append(scene_grid(text_scene,rendered_logs[q],y))
    summaries={
        'ts_text':point(text_grid(values,parsed,d['reference']),text_control,d['scene'],'fixed'),
        'ts_log':point(event_grid(values,actual,d['reference']),event_control,d['scene'],'minority_event'),
        'text_log':point(scene_grid(text_scene,rendered_logs,y),scene_control,scene_order,'scene_macro'),
    }
    report=dict(reported=summaries,qwen_coverage=audit,event_support=event_grid(values,actual,d['reference']).sum(0).tolist(),
                type_truth=y.sum(0).tolist(),log_only=scored(rendered_logs,y),text_only=scored(text_scene,y),
                warning_macro_f1_always_positive=joint(text_scene,np.ones_like(y),y)['macro'],
                rate_identical_windows=int((ts[:,:,0]==d['source'][:,:,0]).all(1).sum()))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=OUT / 'calibration_learning_curve.json')
    args = parser.parse_args()
    global RATE_SCALE
    torch.set_num_threads(4);torch.manual_seed(123)
    lock=json.loads((RUN/'resume_lock_profile.json').read_text())
    RATE_SCALE=lock['normalizer_scale'][0]
    for cache in sorted((RUN / 'samples/preprocess_cache').glob('network_prefusion_8_*.pkl')):
        with cache.open('rb') as stream:
            shared = pickle.load(stream)
        if (shared.get('split_manifest') == lock['split_manifest']
                and shared.get('source_files') == lock['source_files']
                and shared.get('diagnostic_schema') == lock['diagnostic_schema']
                and np.array_equal(shared['scaler'].mean_, lock['normalizer_mean'])
                and np.array_equal(shared['scaler'].scale_, lock['normalizer_scale'])):
            break
    else:
        raise ValueError('No preprocessing cache matches the saved scene and normalization lock')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    model,tok,ck,(offset,scale)=load_real_model(WEIGHTS,lock,SimpleNamespace(device='cuda',qwen_path=None))
    load_weights(model,ck,lock,offset,scale,'cuda')
    tok.padding_side='left'
    load_fused_fact_readout(model,READOUT);load_fused_trend_adapter(model,ADAPTER)
    helper=QwenModalityGenerator(enabled=False,device='cuda',max_new_tokens=200,generation_use_lora=False)
    helper.enabled=True;helper.tokenizer=tok;helper.bind_shared_backbone(model.qwen)
    m=lock['split_manifest']
    groups = [set(m[name]) for name in ('train', 'validation', 'test')]
    if any(a & b for i, a in enumerate(groups) for b in groups[:i]):
        raise ValueError('A scene occurs in more than one partition')
    order=np.random.default_rng(SEED).permutation(sorted(m['train'])).tolist()
    tr=collect(model,tok,prep(shared,'train'),lock,offset,scale,'train')
    va=collect(model,tok,prep(shared,'validation'),lock,offset,scale,'validation')
    with ThreadPoolExecutor(max_workers=8) as ex:
        raw_train=dict(ex.map(extract,order))
        raw_valid=dict(ex.map(extract,m['validation']))
    validation_text,_=emit(helper,factual_data(shared,model,tok,'validation',m['validation'],lock))
    models={}
    validation_rows=[]
    for budget in BUDGETS:
        selected=order[:budget]
        ids=np.flatnonzero(np.isin(tr['scene'],selected))
        ts=wave_models(tr,ids)
        alerts=build_alert_models(raw_train,selected)
        wave_plans=ts(va)
        log,truth=alerts(raw_valid,m['validation'])
        scene_score=joint(validation_text,log,truth)
        rate=score(*wave_plans,va)
        row=dict(budget=budget,windows=len(ids),ts_text_plan=rate['ts_text'],ts_log_plan=rate['ts_log'],
                 text_log_plan_macro=scene_score['macro'],text_log_plan_micro=scene_score['micro'])
        print('[VAL learning curve]',row,flush=True)
        validation_rows.append(row)
        models[budget]=ts,alerts
    end=validation_rows[-1]
    summary=dict(budgets=BUDGETS,train_order=order,validation=validation_rows,
                 trial_checkpoint=str(WEIGHTS),sha256=file_hash(WEIGHTS),
                 seed=SEED,rare_alert_types=KEYS,conditions=dict(
                     stage='conditional reconstruction with the original multi-modal measurements as input',
                     ts_wave='train-fitted PCA and independent ridge decoders with bounded moment-preserving diffusion residual',
                     scene_warning='independent completed probe outcomes for log, native conditional scene head for text'),
                 requires_minimum_test=0.8)
    args.out.write_text(json.dumps(summary,indent=2))
    if min(end['ts_text_plan'],end['ts_log_plan'],end['text_log_plan_macro']) < .8:
        print('[validation threshold fails, test not read]',flush=True)
        return
    # The metrics, scene inclusion, budget order and candidate are now frozen.
    # Reports on this historically viewed split are exploratory.
    ts=collect(model,tok,prep(shared,'test'),lock,offset,scale,'test')
    with ThreadPoolExecutor(max_workers=8) as ex:
        raw_test=dict(ex.map(extract,m['test']))
    test_text,_=emit(helper,factual_data(shared,model,tok,'test',m['test'],lock))
    test_rows=[]
    for budget in BUDGETS:
        wave,alerts=models[budget]
        out=eval_budget(model,ts,wave,helper,alerts,raw_test,m['test'],test_text)
        out['budget']=budget
        test_rows.append(out)
        print('[Test calibration curve actual]',budget,{k:v['value'] for k,v in out['reported'].items()},flush=True)
        summary['test_exploratory']=test_rows
        summary['test_windows']=len(ts['source'])
        summary['test_scenes']=m['test']
        args.out.write_text(json.dumps(summary,indent=2))


if __name__=='__main__':main()
