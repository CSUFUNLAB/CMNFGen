"""Verify the original WITNESS cohort and rebuild the locked preprocessing cache."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from configs.network_prefusion_config import Data_args, Training_args


def cohort(data_dir):
    lock = json.loads((ROOT / 'configs/witness_cohort.json').read_text(encoding='utf-8'))
    digest = hashlib.sha256()
    files = []
    for name in lock['source_files']:
        path = data_dir / name
        digest.update(name.encode() + b'\0' + hashlib.sha256(path.read_bytes()).digest())
        files.append(str(path))
    if digest.hexdigest() != lock.pop('raw_files_sha256'):
        raise ValueError('WITNESS input files differ from the original cohort.')
    lock.update(data_path=str(data_dir), source_files=files,
                source_files_sha1=hashlib.sha1('\n'.join(files).encode()).hexdigest())
    for modality in ('text', 'log'):
        tokens = lock[f'{modality}_vocab_tokens']
        if hashlib.sha1('\n'.join(tokens).encode()).hexdigest() != lock[f'{modality}_vocab_sha1']:
            raise ValueError(f'Changed {modality} vocabulary')
    # Same signature as run._build_resume_fingerprint, including local absolute paths.
    signature = dict(window=lock['window'], ts_dim=len(lock['feature_names']),
                     model=lock['model_signature'],
                     data_lock={k: v for k, v in lock.items()
                                if k not in ('model_signature', 'txt_vocab_size', 'log_vocab_size')})
    for key in ('max_text_len', 'max_log_len', 'txt_vocab_size', 'log_vocab_size'):
        signature[key] = lock[key]
    raw = json.dumps(signature, sort_keys=True, ensure_ascii=False, separators=(',', ':'))
    lock['resume_fingerprint'] = hashlib.sha1(raw.encode()).hexdigest()
    return lock


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='Verify inputs without creating any files')
    parser.add_argument('--output', type=Path, default=ROOT / Training_args.save_dir)
    args = parser.parse_args()
    dest = args.output.resolve()
    path = dest / 'resume_lock_profile.json'
    lock = cohort(Path(Data_args.data_root))
    if path.exists() and json.loads(path.read_text(encoding='utf-8')) != lock:
        raise ValueError(f'Refusing to replace another cohort at {path}')
    print('Verified', len(lock['source_files']), 'sources. Scenes:',
          {k: len(v) for k, v in lock['split_manifest'].items()}, flush=True)
    if args.check:
        return
    from data_preprocessing.network_prefusion_dataloader import NetworkPreFusionDataset
    d = Data_args()
    ds = NetworkPreFusionDataset(
        name=d.name, data_path=d.data_root, proportion=d.proportion, window=d.window,
        save2npy=d.save2npy, neg_one_to_one=d.neg_one_to_one, seed=d.seed, period='train',
        output_dir=str(dest), split_mode=d.split_mode, max_text_len=d.max_text_len,
        max_log_len=d.max_log_len, text_min_freq=d.text_vocab_min_freq, log_min_freq=d.log_vocab_min_freq,
        max_files=d.max_files, fixed_source_files=lock['source_files'],
        fixed_text_vocab_tokens=lock['text_vocab_tokens'], fixed_log_vocab_tokens=lock['log_vocab_tokens'],
        strict_resume_lock=True, preprocess_disk_cache=True, use_multimodal_fusion=d.use_multimodal_fusion,
        include_runtime_context=d.include_runtime_context, diagnostic_context=d.diagnostic_context,
        data_augmentation=d.data_augmentation)
    payload = ds.build_resume_lock_payload()
    changed = [k for k in set(payload) | (set(lock) - {'resume_fingerprint', 'model_signature',
                                                    'txt_vocab_size', 'log_vocab_size'})
               if payload.get(k) != lock.get(k)]
    if changed:
        raise ValueError(f'Preprocessing mismatch in {sorted(changed)}. No lock written.')
    if not path.exists():
        with path.open('x', encoding='utf-8') as stream:
            json.dump(lock, stream, ensure_ascii=False, indent=2)
    print('Verified preprocessing for', lock['sample_num_total'], 'windows at', dest)


if __name__ == '__main__':
    main()
