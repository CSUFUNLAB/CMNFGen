"""Combine all five independently generated Wi-Fi result files, with no archived rows."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from eval_utils.text_generation_eval import fixed_schema_fact_accuracy

METHODS = {'logsynth': 'LogSynthFSM-WiFi', 'caps': 'CAPS-WiFi', 'sbog': 'SBOG-SOE-WiFi',
           'ano': 'AnoStyler-WiFi', 'mcfgen': 'MCFGen-WiFi'}
DEST = ROOT / 'OUTPUT/Experimental results/wifi_fault_generation_official_code_results.txt'


def build(directory):
    runs = {k: json.loads((directory / f'{k}_full_metrics.json').read_text(encoding='utf-8'))
            for k in METHODS}
    cohorts = {item['cohort'] for item in runs.values()}
    if len(cohorts) != 1 or runs['caps']['stages'] != [600, 600]:
        raise ValueError('Different evaluation sets or incompatible CAPS budget')
    ts = ['[Time series] Method\tVDS\tFDDS\tDS\tPS']
    text = ['[Text] Method\tFact Accuracy\tCategorical Accuracy\tNumeric Accuracy']
    logs = ['[First warning] Method\tBLEU-4\tROUGE-L\tEvent F1\tTP/FP/FN']
    for tag, name in METHODS.items():
        actual, scores, _, log, counts = runs[tag]['row']
        if (not actual.startswith(name.split('-WiFi')[0]) or counts['evaluated'] != 429
                or log['num_windows'] != counts['evaluated']):
            raise ValueError(f'Missing windows or wrong method for {tag}')
        facts = fixed_schema_fact_accuracy(counts)
        ts.append('\t'.join([name, *(f'{scores[k][0]:.6f} ± {scores[k][1]:.6f}'
                                    for k in ('VDS', 'FDDS', 'DS', 'PS'))]))
        text.append('\t'.join([name, *(f'{facts[k]:.2%}' for k in
                                     ('fact_accuracy', 'categorical_accuracy', 'numeric_accuracy'))]))
        logs.append('\t'.join([name, *(f'{log[k]:.2%}' for k in ('bleu4', 'rouge_l', 'event_f1')),
                               f'{log["tp"]}/{log["fp"]}/{log["fn"]}']))
    return '\n'.join(['Wi-Fi fault generation with adapted generators', cohorts.pop(),
                      'Different training budgets. Text uses the shared nine-field template.',
                      '', *ts, '', *text, '', *logs, ''])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=Path(__file__).parent)
    parser.add_argument('--output', type=Path, default=DEST)
    args = parser.parse_args()
    report = build(args.input)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(report, encoding='utf-8')
    print(args.output)
