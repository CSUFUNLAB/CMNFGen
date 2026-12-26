"""Compact, shared presentation of final evaluation results (no model execution)."""
import json
import math
from pathlib import Path


def _number(value, percent=False):
    if isinstance(value, dict):
        mean = _number(value.get("mean"), percent)
        interval = value.get("interval95_half_width")
        return mean if interval is None else f"{mean} ± {_number(interval, percent)}"
    if value is None:
        return "N/A"
    try:
        value = float(value)
    except (ValueError, TypeError):
        return "N/A"
    if not math.isfinite(value):
        return "N/A"
    return f"{value * 100:.2f}%" if percent else f"{value:.6f}"


def _repeated_scene_summary(scene, labels):
    repeats, arms = scene['repeats'], scene.get('arms') or {}
    repeated_arms = '混合/仅生成各' if scene.get('synthetic_only_arm') else '增强'
    lines = [f"  基线 {repeats['baseline_runs']} 次；{repeated_arms} "
             f"{len(repeats['classifier_seeds'])}×{len(repeats['selection_seeds'])}={repeats['augmentation_runs']} 组；均值 ± 标准差。"]
    selected = scene.get('selected_augmentation_arm', scene.get('recommended_arm', 'real_100'))
    synthetic_key = scene.get('synthetic_only_arm')
    if synthetic_key:
        count = arms.get(selected, {}).get('synthetic_windows', 0)
        labels = [('real_100', '仅真实训练数据'), (selected, f'真实训练＋生成（{count}条）'),
                  (synthetic_key, f'仅生成数据（{count}条）')]
    displayed_splits = (('test', '同一个真实测试集'),) if 'test' in arms.get('real_100', {}) else (('validation', '真实验证集（选方案）'),)
    for split, title in displayed_splits:
        if split not in arms.get('real_100', {}):
            continue
        lines.append(f'  {title}：                          Accuracy              Macro-F1')
        for key, label in labels:
            row = (arms.get(key) or {}).get(split) or {}
            values = [f"{_number(row.get(key), True)} ± {_number(row.get(key + '_std'), True)}"
                      for key in ('accuracy', 'macro_f1')]
            if row.get('num_runs') == 0:
                values = ['不可计算', '不可计算']
            lines.append(f'  {label:<24} {values[0]:>20}  {values[1]:>20}')
    policy = '按验证集选择' if sum(key.startswith('real_100_plus_synthetic_') for key in arms) > 1 else '固定'
    if scene.get('use_all_generated'):
        lines.append('  使用全部有效生成视图；测试集不参与选择；仅生成组与混合组使用同一批生成样本。')
    else:
        lines.append(f'  {policy}增强比例：{selected}；测试集不参与选择；仅生成组与混合组使用同一批生成样本。')
    return lines


def format_evaluation_summary(report):
    numerical = report.get("numerical") or {}
    text = report.get("text_eval") or {}
    consistency = report.get("fault_consistency") or {}
    consistency = consistency.get("summary", consistency)
    diagnosis = report.get("binary_diagnosis") or {}
    diagnosis = diagnosis.get("binary_diagnosis", diagnosis)
    diagnosis = diagnosis if isinstance(diagnosis, dict) else {}
    lines = ["======最终评估结果======" if report.get("completed", True) else "======当前评估结果（运行未结束）======"]
    if report.get("step") is not None:
        lines.append(f"Checkpoint: {report['step']} steps")
    quality = report.get('data_quality') or {}
    if quality:
        lines.append(f"连续窗口：{quality.get('window')} 点；划分 {quality.get('split_windows')}")
    lines.append("[时序与分布]")
    dtw = numerical.get("dtw") or {}
    variant = dtw.get("selected_variant", "未计算")
    lines.append(f"  DTW / MDD ({variant}): {_number(dtw.get('dtw'))} / {_number(dtw.get('mdd'))}")
    comparison = report.get("ts_length_comparison")
    current_ts = report.get('generation_ts')
    if current_ts:
        lines.append(f"  当前模型条件生成（{current_ts['test_windows']} 个不重叠测试窗口，"
                     f"DS / PS 评估 {current_ts['repeats']} 次，PS 预测吞吐量）")
        for name in ('VDS', 'FDDS', 'DS', 'PS'):
            value = _number(current_ts['metrics'][name])
            std = current_ts['transfer_std'].get(name)
            lines.append(f"  {name}: {value}" + (f" ± {_number(std)}" if std is not None else ""))
    elif comparison:
        origin = '复用已完成的评估' if comparison['reused'] else '本次重新生成评估'
        lines.append(f"  统一长度对比（Length = {comparison['length']}，"
                     f"训练 {comparison['steps']} 步，{origin}）")
        for name in ("VDS", "FDDS", "DS", "PS"):
            mean, std = comparison['metrics'][name]
            historical = '（前一轮实测）' if name in ('DS', 'PS') and comparison.get('historical_ds_ps') else ''
            lines.append(f"  {name}: {_number(mean)} ± {_number(std)}{historical}")
    else:
        lines.append(f"  Discriminative: {_number(numerical.get('discriminative'))}")
        predictive = numerical.get("predictive") or {}
        if report.get('dataset') == 'network_prefusion':
            lines.append('  Predictive 下列四项预测标准化采样时长，不代表故障诊断精度。')
        for key, label in (("mae", "Predictive MAE"), ("mse", "Predictive MSE"),
                           ("zscore_mae", "Predictive Z-MAE"), ("zscore_mse", "Predictive Z-MSE")):
            lines.append(f"  {label}: {_number(predictive.get(key))}")
        for key, label in (("vds", "VDS"), ("fdds", "FDDS")):
            lines.append(f"  {label}: {_number(numerical.get(key))}")
    lines.append(f"  Context-FID: {_number(numerical.get('context_fid'))}")
    kl = numerical.get("kl") or {}
    lines.append(f"  KL (cross-correlation MMD): {_number(kl.get('kl_mean'))}")
    alignment = (report.get("semantic_alignment") or {}).get('after') or {}
    if alignment.get('mean_signature_distance') is not None:
        lines.append(f"  Semantic signature distance: {_number(alignment['mean_signature_distance'])}")
    heldout = report.get('heldout_language') or {}
    lines.append("[文本：原始结构化事实]")
    split_label = {'train': '训练来源', 'validation': '验证', 'test': '测试'}.get(heldout.get('split'), '独立')
    generated_text = heldout.get('generation_text')
    if generated_text:
        facts = ' / '.join(_number(generated_text[key], True)
                           for key in ('fact_accuracy', 'categorical_accuracy', 'numeric_accuracy'))
        lines.append(f"  {split_label}（{generated_text['num_windows']} 窗口） FA / CFA / NA: {facts}")
    else:
        text_rows = [(heldout, f"{split_label}（{heldout.get('num_windows', 0)} 窗口）"),
                     (text, '训练来源')] if heldout else [(text, '')]
        for scores, scope in text_rows:
            facts = ' / '.join(_number(scores.get(key), True)
                               for key in ('fact_precision', 'fact_recall', 'fact_f1'))
            prefix = scope + ' ' if scope else ''
            lines.append(f"  {prefix}Fact Precision / Recall / F1: {facts} | "
                         f"Numeric Accuracy: {_number(scores.get('numeric_accuracy'), True)}")
    if text.get("error"):
        lines.append(f"  文本评估未完成: {text['error']}")
    hidden = heldout.get('hidden_warning_generation')
    if hidden:
        evidence = hidden.get('input_modalities', ['ts'])
        condition = '仅时序输入'
        if 'completed_probe_results' in evidence:
            condition = '时序＋已结束探测结果'
            if 'probe_completion_timeline' in evidence:
                condition += '（逐事件对齐）'
            if 'bounded_runtime_observations' in evidence:
                condition += '＋运行观测'
        elif 'completed_probe_telemetry' in evidence:
            condition = '时序＋监测观测'
            if 'completed_packet_flows' in evidence:
                condition += '＋抓包统计'
            if 'warnings_strictly_before_window_start_minus_30s' in evidence:
                condition += '＋历史告警'
        lines.append(f"[日志生成：{condition}；{hidden['num_windows']} 个真实测试窗口]")
        scores = hidden.get('generated')
        if scores:
            lines.append(f"  BLEU-4 / ROUGE-L / 告警事件级 F1: {_number(scores['bleu4'], True)} / "
                         f"{_number(scores['rouge_l'], True)} / {_number(scores['event_f1'], True)}")
            lines.append(f"  告警命中 {scores['tp']}/{scores['lexical_windows']}，误报 {scores['fp']}，"
                         f"漏报 {scores['fn']}，解码失败 {hidden.get('failed_decodes', 0)}。")
        else:
            lines.append(f"  Qwen 解码未完成：{hidden.get('decoding_error', 'N/A')}")
    elif heldout.get('log_generation'):
        log_scores = heldout['log_generation']
        lines.append(f"[日志重建：已见源告警；{log_scores['num_windows']} 个窗口]")
        lines.append(f"  BLEU-4 / ROUGE-L / 告警事件级 F1: {_number(log_scores['bleu4'], True)} / "
                     f"{_number(log_scores['rouge_l'], True)} / {_number(log_scores['event_f1'], True)}")
    # Main runs report the held-out draw. Training-only offline reports retain
    # their own scope, and all audit details remain in the JSON.
    block = heldout.get('fault_consistency') if heldout else consistency
    if block:
        split = block.get('evaluation_split', heldout.get('split'))
        scopes = {'test': '独立测试窗口', 'validation': '独立验证窗口', 'train': '训练来源窗口'}
        scope = scopes.get(split, '独立窗口') if heldout else '训练来源窗口'
        count = block.get('num_samples')
        count_label = f'；{count} 个视图' if count is not None else ''
        lines.append(f'[跨模态一致性：{scope}{count_label}]')
        all_numeric = block.get('method') == 'fixed_schema_observable_consistency_v5_all_pairs_numeric'
        pairs = block.get('pairs') or {}
        if all_numeric:
            lines.append('  以三模态和故障类型为条件，评价 9 项吞吐量属性。')
        for key in ('ts_text', 'ts_log', 'text_log'):
            pair = pairs.get(key) or {}
            if key == 'text_log' and not all_numeric:
                lines.append(f"  text_log: {_number(pair.get('source_supported_agreement'), True)}（共同属性一致且符合原始事实）")
                continue
            value = _number(pair.get('agreement'), True)
            if all_numeric:
                value += f"（均符合原始时序 {_number(pair.get('source_supported_agreement'), True)}）"
            coverage = pair.get('field_coverage')
            if coverage is not None and coverage < 1.:
                value += f" | 字段覆盖 {_number(coverage, True)}"
            lines.append(f"  {key}: {value}")
        burst = (pairs.get('ts_log', {}).get('categorical_audit') or {}).get('burst')
        if burst and burst['positive_support'] == 0:
            lines.append('  生成时序中的突发样本为 0，突发召回不可计算。')
    if 'scene_diagnosis' in report:
        scene = report.get('scene_diagnosis') or {}
        scene_task = scene.get('task')
        evidence_scope = ('统一场景证据＋时序、文本与告警' if scene_task == 'scene_multimodal_diagnosis_v1' else
                          '完整场景结构化证据' if scene_task == 'scene_diagnosis_from_matched_diagnostic_records' else
                          '短窗口统计、描述与局部告警')
        if scene_task == 'scene_multimodal_diagnosis_v1':
            lines.append('[下游诊断：统一场景级多模态诊断验证；正常＋11类故障]')
            lines.append('  生成数据只加入训练集。')
        else:
            lines.append(f'[下游场景级故障识别：{evidence_scope}；正常＋11类故障]')
        unit = '生成场景视图' if scene_task == 'scene_multimodal_diagnosis_v1' else (
               '生成场景记录' if scene_task == 'scene_diagnosis_from_matched_diagnostic_records' else '生成窗口')
        ratios = sorted(int(key.rsplit('_', 1)[1]) for key in (scene.get('arms') or {})
                        if key.startswith('real_100_plus_synthetic_') and key.rsplit('_', 1)[1].isdigit())
        labels = [('real_100', '仅真实数据')] + [
                (f'real_100_plus_synthetic_{ratio}',
                 f"加入{(scene.get('arms') or {})[f'real_100_plus_synthetic_{ratio}'].get('synthetic_windows', 0)}条{unit}（请求{ratio}%）"
                 if scene_task == 'scene_multimodal_diagnosis_v1' else f'请求增加{ratio}%{unit}') for ratio in ratios]
        if 'real_100_plus_synthetic_all' in (scene.get('arms') or {}):
            labels.append(('real_100_plus_synthetic_all', '加入全部有效生成数据'))
        if scene.get('repeats'):
            lines.extend(_repeated_scene_summary(scene, labels))
        else:
            lines.append('                                 Accuracy   Macro-F1')
            for key, label in labels:
                row = ((scene.get('arms') or {}).get(key) or {}).get('test') or {}
                lines.append(f"  {label:<24} {_number(row.get('accuracy'), True):>9}  {_number(row.get('macro_f1'), True):>9}")
            gain = scene.get('selected_test_macro_f1_gain')
            gain_text = f'{100 * gain:+.2f} 个百分点' if gain is not None else 'N/A'
            lines.append(f"  验证集选择：{scene.get('recommended_arm', 'N/A')}；测试 Macro-F1 增益 {gain_text}")
            interval = scene.get('selected_test_gain_interval')
            if interval:
                if interval.get('identical_observed_predictions'):
                    lines.append('  测试预测完全相同，未观察到增益；小样本不能证明总体等效。')
                else:
                    lines.append(f"  增益的场景配对 bootstrap 95% 区间：[{100 * interval['lower']:+.2f}, {100 * interval['upper']:+.2f}] 个百分点（探索性）。")
        runtime = (scene.get('observed_runtime_baseline') or {}).get('test')
        if runtime and scene_task != 'scene_multimodal_diagnosis_v1':
            lines.append('  独立真实数据诊断基线（全场景运行记录及包流统计，输入范围不同，不代表生成增强效果）：')
            lines.append(f"  Accuracy / Macro-F1: {_number(runtime['accuracy'], True)} / {_number(runtime['macro_f1'], True)}")
    elif "forecast" in report:
        forecast = report.get("forecast") or {}
        lines.append(f"[下游吞吐量预测：前 {forecast.get('context_steps', 18)} 点 → 后 {forecast.get('horizon', 6)} 点，越低越好]")
        unit = forecast.get("units", "bps")
        scale = 1e6 if unit == "bps" else 1.
        display_unit = "Mbps" if unit == "bps" else unit
        lines.append(f"                                 MAE ({display_unit})       RMSE ({display_unit})")
        rows = {"persistence": (forecast.get("persistence") or {})}
        rows.update(forecast.get("arms") or {})
        labels = {"persistence": "沿用最后观测值", "real_100": "仅真实数据",
                  "real_100_plus_synthetic_10": "+10% 生成数据",
                  "real_100_plus_synthetic_20": "+20% 生成数据",
                  "real_100_plus_synthetic_50": "+50% 生成数据"}
        for key, row in rows.items():
            metrics = row.get("test") or {}
            mae = metrics.get("mae")
            rmse = metrics.get("rmse")
            lines.append(f"  {labels.get(key, key):<24} {_number(None if mae is None else mae / scale):>12}  "
                         f"{_number(None if rmse is None else rmse / scale):>12}")
        selected = forecast.get("recommended_arm")
        if selected:
            lines.append(f"  验证集选择：{labels.get(selected, selected)}；独立测试集 RMSE 降幅 "
                         f"{_number(forecast.get('selected_test_rmse_reduction_fraction'), True)}（负值表示变差）")
    else:
        window_diagnosis = diagnosis.get("window_anomaly") or {}
        label = "[下游二分类：场景标签基准]" if diagnosis.get("target") == "scenario_origin" else "[下游二分类]"
        lines.append(f"{label}                 Accuracy   Macro-F1")
        ratios = diagnosis.get("ratios") or {}
        for key, label in (("real_100", "仅真实数据"), ("real_100_plus_synthetic_10", "+10% 生成数据"),
                           ("real_100_plus_synthetic_20", "+20% 生成数据"), ("real_100_plus_synthetic_50", "+50% 生成数据")):
            row = ratios.get(key) or {}
            lines.append(f"  {label:<24} {_number(row.get('accuracy'), True):>9}  {_number(row.get('macro_f1', row.get('f1')), True):>9}")
        if window_diagnosis:
            if window_diagnosis.get("status") == "completed":
                row = window_diagnosis["metrics"]["ratios"]["real_100"]
                lines.append(f"[窗口异常二分类] Accuracy {_number(row.get('accuracy'), True)}; Macro-F1 {_number(row.get('macro_f1'), True)}")
            else:
                lines.append(f"[窗口异常二分类] 待确认窗口标签 {window_diagnosis.get('num_reviewed', 0)}/{window_diagnosis.get('num_selected', 0)}；场景基准不代表窗口异常精度。")
    errors = report.get("errors") or {}
    if errors:
        lines.append("计算失败/跳过: " + ", ".join(errors) + "（原因见系统运行日志）")
    if (report.get('scene_diagnosis') or {}).get('repeats'):
        lines.append("N/A 表示未得到有效结果；下游诊断 ± 为标准差，其他 ± 沿用各自评估定义。")
    else:
        lines.append("N/A 表示未得到有效结果；± 沿用原评估区间。")
    return "\n".join(lines) + "\n"


def write_evaluation_summary(report, output_dir, stem="evaluation_summary"):
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    summary = format_evaluation_summary(report)
    for suffix, content in ((".txt", summary), (".json", json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))):
        path = output / (stem + suffix)
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(content, encoding="utf-8")
        temporary.replace(path)
    return summary
