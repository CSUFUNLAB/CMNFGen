"""Recheck existing generated outputs without loading Qwen or retraining diffusion."""
import argparse
import json
import os
from pathlib import Path
import sys
import subprocess

# CPU rechecks need neither large BLAS thread pools nor model initialization.
for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(name, '1')

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval_utils.text_generation_eval import evaluate_structured_facts
from eval_utils.fault_consistency import evaluate_files
from eval_utils.result_summary import write_evaluation_summary


def _cached_scene_dataset(output, lock):
    """Read the original observed inputs without importing Torch or the model."""
    import gc
    import pickle
    from types import SimpleNamespace
    class CacheUnpickler(pickle.Unpickler):
        def find_class(self, module, name):
            if module == 'sklearn.preprocessing._data' and name == 'StandardScaler':
                # Only compare the saved mean/scale state; never call transforms.
                return SimpleNamespace
            return super().find_class(module, name)
    for path in sorted((output / 'samples' / 'preprocess_cache').glob('*.pkl')):
        print(f'[CPU] Reading preprocessing cache: {path.name}', flush=True)
        with path.open('rb') as handle:
            shared = CacheUnpickler(handle).load()
        if (shared.get('source_files') != lock['source_files']
                or shared.get('split_manifest') != lock['split_manifest']
                or shared.get('diagnostic_schema') != lock['diagnostic_schema']
                or getattr(shared.get('summary_builder'), 'window', None) != lock['window']
                or bool(shared.get('include_runtime_context')) != bool(lock.get('runtime_context'))
                or not np.array_equal(shared['scaler'].mean_, lock['normalizer_mean'])
                or not np.array_equal(shared['scaler'].scale_, lock['normalizer_scale'])):
            del shared
            gc.collect()
            continue
        dataset = SimpleNamespace(window=lock['window'], diagnostic_schema=shared['diagnostic_schema'],
            all_sample_records=shared['all_sample_records'],
            split_manifest=shared['split_manifest'])
        # Diagnosis uses the first complete scene record, not one independent
        # record per window. Release the repeated dense [windows, fields] cache.
        from data_preprocessing.scenario_split import scenario_name
        scene_values = {}
        dataset.all_diagnostic_raw = []
        for index, record in enumerate(dataset.all_sample_records):
            scene = scenario_name(record['source_path'])
            if scene not in scene_values:
                scene_values[scene] = np.array(shared['all_diagnostic_raw'][index], copy=True)
            dataset.all_diagnostic_raw.append(scene_values[scene])
        windows = [session['data'] for session in shared['sessions']]
        texts, logs = shared['all_sample_texts'], shared['all_sample_logs']
        def context(global_index):
            record = dataset.all_sample_records[global_index]
            start = int(record['window_start'])
            return dict(raw_window=windows[int(record['session_idx'])][start:start + dataset.window],
                        bundle=SimpleNamespace(text=texts[global_index], log=logs[global_index]))
        dataset.get_window_context = context
        del shared
        gc.collect()
        return dataset, path
    raise FileNotFoundError('No preprocessing cache matches the original scene data lock; '
                            'retain samples/preprocess_cache and resume_lock_profile.json from the source run.')


def _recheck_scene_diagnosis(output, destination, args):
    from configs.network_prefusion_config import Data_args
    lock = json.loads((output / 'resume_lock_profile.json').read_text())
    dataset, cache = _cached_scene_dataset(output, lock)
    print('[CPU] Locked cache loaded; reading saved generated TS/text/log files', flush=True)
    joint = Path(args.generated_dir) if getattr(args, 'generated_dir', None) else output / 'joint_eval_text'
    texts = json.loads((joint / 'joint_recon_text_generated_train_conditions.json').read_text())
    logs = json.loads((joint / 'joint_recon_log_generated_train_conditions.json').read_text())
    fake = np.load(joint / 'joint_recon_ts_generated_train_conditions.npy')
    if len(texts) != len(logs) or len(logs) != len(fake):
        raise ValueError('Exported TS/text/log sample counts differ')
    source_path = joint / 'joint_source_ts_generated_train_conditions.npy'
    if getattr(args, 'generated_dir', None) and not source_path.exists():
        raise FileNotFoundError('Alternate generated pools require aligned original source windows to verify their locked cohort')
    source_windows = np.load(source_path, mmap_mode='r') if source_path.exists() else None
    if source_windows is not None and source_windows.shape != fake.shape:
        raise ValueError('Exported original source windows and generated TS shapes differ')
    traces = []
    for index, (text, log) in enumerate(zip(texts, logs)):
        if (text['sample_id'] != index or log['sample_id'] != index
                or text['window_id'] != log['window_id']):
            raise ValueError('Exported TS/text/log sample IDs are not aligned')
        window_id = int(log['window_id'])
        if not 0 <= window_id < len(dataset.all_sample_records):
            raise ValueError('Exported window ID is outside the locked real cohort')
        if source_windows is not None and not np.allclose(source_windows[index],
                dataset.get_window_context(window_id)['raw_window'], rtol=1e-6, atol=1e-6):
            raise ValueError('Exported original source windows do not match the locked real cohort')
        source = log.get('log_source', 'generated')
        if any(str(v).startswith('fallback') for v in (source, text.get('text_source', ''))):
            source = 'fallback'
        meta = dict(window_id=int(log['window_id']), text=text['text'], log=log['log'], generation_source=source)
        for key in ('diagnostic_mix_parent_window_id', 'diagnostic_mix_weight', 'diagnostic_values', 'diagnostic_source'):
            if key in log:
                meta[key] = log[key]
        traces.append(dict(meta=meta))
    del texts, logs
    from downstream_diagnosis import run_diagnostic_record_augmentation
    print(f'[CPU] Reusing locked real inputs: {cache}; no Qwen or diffusion inference', flush=True)
    result = run_diagnostic_record_augmentation(dataset, fake, traces, str(destination), seed=args.seed,
        ratios=Data_args.diagnosis_augmentation_ratios, include_window_modalities=True,
        evaluate_test=not getattr(args, 'validation_only', False),
        classifier_seeds=args.classifier_seeds if args.classifier_seeds is not None else Data_args.diagnosis_classifier_seeds,
        selection_seeds=args.selection_seeds if args.selection_seeds is not None else Data_args.diagnosis_selection_seeds,
        synthetic_mass=(getattr(args, 'synthetic_mass', None) if getattr(args, 'synthetic_mass', None) is not None
                        else getattr(Data_args, 'diagnosis_synthetic_mass', None)), require_accuracy_gain=True,
        quality_filter=getattr(Data_args, 'diagnosis_quality_filter', 'crossfit_top1'),
        use_all_generated=getattr(Data_args, 'diagnosis_use_all_generated', False))
    result['recheck'] = dict(device='cpu', regenerated=False, preprocess_cache=str(cache),
                             generated_dir=str(joint), validation_only=getattr(args, 'validation_only', False),
                             source_windows_verified=source_windows is not None)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', default='OUTPUT/Experimental results')
    parser.add_argument('--results-dir', help='Optional separate destination; generated inputs remain in --output-dir')
    parser.add_argument('--generated-dir', help='Scene diagnosis only: alternate saved TS/text/log export directory; real inputs stay locked to --output-dir')
    parser.add_argument('--validation-only', action='store_true', help='Scene diagnosis only: compute training/validation checks without scoring test scenes')
    parser.add_argument('--data-root', default='dataset/data')
    parser.add_argument('--backend', choices=['auto', 'cpu_auto', 'cnn', 'feature_trees', 'feature_hist'], default='cpu_auto')
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--skip-diagnosis', action='store_true')
    modes.add_argument('--only-diagnosis', action='store_true')
    modes.add_argument('--window-labels-only', action='store_true')
    parser.add_argument('--defer-summary', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--seed', type=int, default=123)
    parser.add_argument('--classifier-seeds', nargs='+', type=int, help='Scene diagnosis only; default: configured classifier seeds')
    parser.add_argument('--selection-seeds', nargs='+', type=int, help='Scene diagnosis only; default: configured sample-selection seeds')
    parser.add_argument('--synthetic-mass', type=float, help='Scene diagnosis only: override the generated weight within each source scene (0 < alpha < 1)')
    parser.add_argument('--source-ts-npy', help='Original source windows aligned by sample_id (legacy exports)')
    modes.add_argument('--text-only', action='store_true', help='Only recompute the four text-fact metrics')
    parser.add_argument('--relative-tolerance', type=float, default=.05)
    parser.add_argument('--absolute-bps-tolerance', type=float, default=1.)
    args = parser.parse_args()
    if (args.generated_dir or args.validation_only or args.synthetic_mass is not None) and not args.only_diagnosis:
        parser.error('--generated-dir, --validation-only and --synthetic-mass require --only-diagnosis')
    if args.synthetic_mass is not None and not 0 < args.synthetic_mass < 1:
        parser.error('--synthetic-mass must be strictly between zero and one; alpha=0 is the real-only reference')
    if not (args.skip_diagnosis or args.only_diagnosis or args.window_labels_only or args.text_only):
        # Release text audit memory before importing the classifier stack.
        base_command = [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]]
        subprocess.run(base_command + ['--skip-diagnosis', '--defer-summary'], check=True)
        subprocess.run(base_command + ['--only-diagnosis'], check=True)
        return
    output = Path(args.output_dir)
    destination = Path(args.results_dir) if args.results_dir else output / 'evaluation_recheck'
    destination.mkdir(parents=True, exist_ok=True)
    base = output / 'evaluation_summary.json'
    if (args.only_diagnosis or args.window_labels_only) and (destination / 'evaluation_summary.json').exists():
        base = destination / 'evaluation_summary.json'
    report = json.loads(base.read_text()) if base.exists() else {}
    report['recheck'] = {'source_report': str(output / 'evaluation_summary.json'), 'regenerated': False,
                         'retained_sections': ['numerical', 'semantic_alignment']}
    joint = output / 'joint_eval_text'
    text = joint / 'joint_recon_text_generated_train_conditions.json'
    log = joint / 'joint_recon_log_generated_train_conditions.json'
    ts = joint / 'joint_recon_ts_generated_train_conditions.npy'
    if args.only_diagnosis or args.window_labels_only:
        report['recheck']['retained_sections'].extend(['text_eval', 'fault_consistency'])
    if not (args.only_diagnosis or args.window_labels_only):
        source_ts = Path(args.source_ts_npy) if args.source_ts_npy else joint / 'joint_source_ts_generated_train_conditions.npy'
        if not source_ts.exists():
            raise FileNotFoundError(
                "Original source windows are missing. Re-run the new export or provide --source-ts-npy "
                "aligned by sample_id; generated windows cannot stand in for the original source.")
        print('[RECHECK] scoring text against original structured facts', flush=True)
        references = None
        lock_path = output / 'resume_lock_profile.json'
        if lock_path.exists() and json.loads(lock_path.read_text()).get('diagnostic_schema'):
            from data_preprocessing.text_facts import scene_event_references
            reference_dataset, _ = _cached_scene_dataset(output, json.loads(lock_path.read_text()))
            references = scene_event_references(reference_dataset)
        report['text_eval'] = evaluate_structured_facts(
            text, source_ts, destination / 'text_facts.json',
            args.relative_tolerance, args.absolute_bps_tolerance, source_basis='original_source_window',
            scene_event_references=references)
        report['text_eval']['independent_test'] = False
        if not args.text_only:
            print('[RECHECK] evaluating existing log claims (no post-hoc backfilling)', flush=True)
            report['fault_consistency'] = {'summary': evaluate_files(
                ts, text, log, destination / 'fault_consistency.json', source_ts_path=source_ts)}
        else:
            report['recheck']['retained_sections'].append('fault_consistency')
    if not (args.skip_diagnosis or args.text_only):
        lock_path = output / 'resume_lock_profile.json'
        scene_mode = (not args.window_labels_only and lock_path.exists()
                      and bool(json.loads(lock_path.read_text()).get('diagnostic_schema')))
        if scene_mode:
            print('[RECHECK] CPU repeated scene diagnosis on saved generated outputs', flush=True)
            report['scene_diagnosis'] = _recheck_scene_diagnosis(output, destination, args)
            report['recheck']['diagnosis_device'] = 'cpu'
            report['completed'] = True
            summary = write_evaluation_summary(report, destination)
            if not args.defer_summary:
                print(summary, flush=True)
            print(f'[RECHECK] results: {destination.resolve()}', flush=True)
            return
        if args.generated_dir or args.validation_only:
            raise ValueError('Alternate exports and validation-only rechecks require a locked scene diagnostic schema')
        print('[RECHECK] fitting diagnosis candidates using real scenario validation', flush=True)
        from downstream_diagnosis import load_real_binary_diagnosis_split, run_binary_augmentation_evaluation
        window_size = np.load(ts, mmap_mode='r').shape[1]
        aligned = output / f'ddpm_fake_network_prefusion_{window_size}_semantic_aligned_raw.npy'
        fake = np.load(aligned if aligned.exists() else ts)
        # Use the same aligned synthetic pool as the main downstream evaluation.
        train, train_y, test, test_y, metadata = load_real_binary_diagnosis_split(
            args.data_root, window_size=fake.shape[1], seed=args.seed)
        if not args.window_labels_only:
            report['binary_diagnosis'] = run_binary_augmentation_evaluation(
                fake, train, train_y, test, test_y, seed=args.seed,
                save_dir=str(destination), real_data_metadata=metadata, backend=args.backend)
        from eval_utils.window_labels import prepare_window_labels, evaluate_window_labels
        packet_path = prepare_window_labels(train, test, metadata, args.data_root,
                                             output / 'window_annotations')
        diagnosis = report.get('binary_diagnosis') or {}
        diagnosis = diagnosis.get('binary_diagnosis', diagnosis)
        diagnosis['target'] = 'scenario_origin'
        diagnosis['window_anomaly'] = evaluate_window_labels(
            train, test, metadata, args.data_root, packet_path, destination,
            seed=args.seed, backend=args.backend)
        report['binary_diagnosis'] = diagnosis
        (destination / 'downstream_binary_augmentation.json').write_text(
            json.dumps(diagnosis, ensure_ascii=False, indent=2, allow_nan=False))
        print(f'[RECHECK] window review packet: {packet_path}', flush=True)
    else:
        report['recheck']['retained_sections'].append('binary_diagnosis')
    report['completed'] = True
    summary = write_evaluation_summary(report, destination)
    if not args.defer_summary:
        print(summary, flush=True)
    print(f'[RECHECK] results: {destination.resolve()}', flush=True)


if __name__ == '__main__':
    main()
