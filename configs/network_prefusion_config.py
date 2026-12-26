import argparse
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]


class Training_args(argparse.Namespace):
    data_dir = ""
    lr = 2e-5
    weight_decay = 0.0
    # Total optimizer steps, including any resumed checkpoint steps.
    max_steps = 20500  # Verified adapted checkpoint exists; matching reruns load it.
    scene_joint_finetune = False  # Train source encoders/fusion as well as the decoders.
    train_qwen_lora = False  # Adapt the small multimodal modules; keep Qwen frozen.
    scene_context_dropout = 0.15
    scene_group_dropout = 0.5  # Hide one event/statistics group on half the views.
    fact_calibration_steps = 0  # Keep legacy head refitting disabled; load the FP32 readout below.
    fact_calibration_lr = 2e-4
    # Readout uses learned FP32 cross-modal features; its encoder hash is checked.
    fact_readout_path = "./OUTPUT/Experimental results/cross_modal_consistency/text_log_repair_20261116/fused_fact_readout.pt"
    trend_adapter_path = "./OUTPUT/Experimental results/cross_modal_consistency/trend_consistency_repair_20261116/shared_trend_adapter.pt"
    # Cache fused states once; refine only the existing small fact predictor.
    fact_calibration_refine_steps = 2400
    fact_calibration_refine_lr = 5e-5
    # Frozen encoders/TS/fact heads; teach existing Qwen connector to express warnings.
    warning_calibration_steps = 0
    warning_calibration_lr = 2e-4
    window_warning_readout = True  # TRAIN-only slot readout on interacted log tokens.
    save_cycle = 1000
    diagnosis_validation_cycle = 6000  # Actual Qwen generation on TRAIN conditions; real validation only.
    log_interval = 500
    microbatch = 8  # Verified on the 96 GB PRO 6000; effective batch stays eight.
    gradient_checkpointing = False
    # Measured throughput knee on PRO 6000: batch 256 used more VRAM but was slower.
    sample_batch_size = 128
    bank_batch_size = 32
    # Formal evaluation budget; PREFUSION_EVAL_REPEATS=1 is for quick checks.
    eval_repeats = 5
    # Separate fresh weights from historical metrics; retain the original cohort.
    save_dir = "./OUTPUT/Experimental results/scene_event_repair/"
    warm_start_dir = None
    resume_lock_dir = None  # New versioned lock keeps the original 1000-file cohort.
    checkpoint_subdir = "checkpoints"
    reader_warmup_steps = 0
    auto_resume = True


class Model_args(argparse.Namespace):
    hidden_size = 128
    num_heads = 4
    input_shape = (8, 18)
    bridge_num_layers = 1
    bridge_tokens = 4
    omni_num_layers = 2
    use_bridge = True
    use_omni = True
    use_evidence_reader = True  # False provides the same-data pooling ablation.
    # Opt in only with adapted observation-protocol checkpoints.
    observational_fault = False
    ts_magnitude_encoding = False
    evidence_preserving_fusion = False
    fused_mean_residual = False
    standardized_mean_residual = False


class DataLoader_args(argparse.Namespace):
    batch_size = 8
    shuffle = True
    balanced_scenes = True
    balanced_window_patterns = True
    num_workers = 2
    drop_last = True
    pin_memory = False


class Data_args(argparse.Namespace):
    name = "network_prefusion"
    proportion = 0.8
    data_root = str(_ROOT / "dataset" / "data")
    max_files = 1000
    window = 8
    save2npy = True
    preprocess_disk_cache = True
    neg_one_to_one = True
    seed = 123
    period = "train"
    split_mode = "scenario"
    strict_resume_lock = True
    auto_adjust_dim = True
    dim = 18
    use_multimodal_fusion = False
    data_augmentation = False
    # Optional retrospective source-file evidence; not window-aligned fault labels.
    # Validation has not justified enabling it for the existing trained model.
    include_runtime_context = False
    # Trained scene suffix: observed scene facts enter fusion before Qwen decoding.
    diagnostic_context = True
    diagnosis_augmentation_ratios = (1.,)  # Used only when diagnosis_use_all_generated=False.
    diagnosis_use_all_generated = True  # Same complete valid pool in mixed and generated-only arms.
    diagnosis_quality_filter = 'structural'  # Audit class-checker errors without removing hard fault modes.
    diagnosis_synthetic_mass = 0.05  # Selected on real validation; preserve independent-parent weight.
    # Five classifier seeds; selection repeats apply only to sampled pools.
    diagnosis_classifier_seeds = (123, 124, 125, 126, 127)
    diagnosis_selection_seeds = (123, 321, 987, 2026, 2027)
    max_text_len = 64
    max_log_len = 96
    text_vocab_min_freq = 1
    log_vocab_min_freq = 1
    # Learn fault dynamics from unmodified real windows.

    # Source-fact text evaluation; raw bps, fixed before evaluating any outputs.
    text_numeric_relative_tolerance = 0.05
    text_numeric_absolute_bps_tolerance = 1.0
    # Two bounded tree candidates; select on real scene validation, CPU only.
    use_normal_reference = True

    # Local Qwen switch for post-fusion multimodal generation.
    use_qwen = True
    qwen_model_path = str(_ROOT / "Qwen2.5-3B-Instruct")
    qwen_device = "cuda"
    qwen_max_new_tokens = 512
    cross_modal_text_log_numeric = True  # Fixed nine-field, source-grounded text/log evaluation.
    # Judge/legacy prompt policy only; strict fused decoding always uses trained LoRA.
    qwen_generation_use_lora = False
    qwen_bank_size = 256
    qwen_condition_batch_size = 64  # Same batching used by the verified joint-generation run.
    # Reuse deterministic Qwen condition encodings within one sampling run.
    cache_condition_encodings = True
    cache_condition_banks = True
    unload_qwen_before_eval = True
    # Preserve each joint TS/scene draw through Qwen realization.
    qwen_online_supervision = False
    qwen_online_num_candidates = 2
    qwen_parallel_bestofk = True
    qwen_parallel_candidate_chunk = 2

    # Unified Qwen backbone + LoRA + shared-condition decoders.
    unified_qwen_lora_rank = 16
    unified_qwen_lora_alpha = 32
    unified_qwen_lora_target_modules = [
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ]
    unified_qwen_ts_diffusion_steps = 50
    unified_qwen_w_ts = 1.0
    # Reuse the existing denoised training prediction: no extra Qwen pass.
    unified_qwen_w_ts_shape = 0.05
    # Same TRAIN-scale supervision in every variant; no extra decoder pass.
    unified_qwen_w_ts_reconstruction = 0.1
    unified_qwen_w_numeric_scale = 3.0
    unified_qwen_w_numeric_absolute = 0.3
    # Existing fused fact heads condition BOTH decoders; no source-answer input.
    unified_qwen_shared_numeric_decoding = True
    unified_qwen_joint_scene_diffusion = True
    unified_qwen_shared_scene_readout = True
    unified_qwen_structured_scene_events = True  # Joint code/level atoms derive totals without moving learned field slots.
    joint_generation_views = 4  # Same candidate budget for checkpoint selection and final evaluation.
    # Frozen TRAIN judge: class loss + reliable source-relative fault margin.
    unified_qwen_w_output_fault = 0.1
    unified_qwen_w_ts_moment = 0.2
    # One shared teacher-forced Qwen pass supplies both language losses.
    unified_qwen_w_text = 0.1
    unified_qwen_w_log = 0.1
    # Reuse fused features; no extra Qwen forward or generated reference text.
    unified_qwen_w_numeric = 0.3
    unified_qwen_w_diagnostic = 1.0
    unified_qwen_language_max_tokens = 512

    # Learned shared fault condition z=(type, dynamics, time) controls all modalities.
    use_tardiff_fault = True
    cache_fault_banks = True
    # 8 continuous/control dimensions + 11 real dataset fault-type logits.
    fault_latent_dim = 24
    fault_bank_size = 256
    fault_type_loss_weight = 0.20
    fault_dynamic_loss_weight = 0.10
    fault_time_loss_weight = 0.10
    fault_prototype_loss_weight = 0.05

    # Lightweight semantic alignment: fit empirical signatures on real training
    # faults only, then softly calibrate generated samples by their fault plan.
    use_real_fault_signature_alignment = False  # Main diagnosis uses actual joint draws.
    real_fault_alignment_strength = 0.35
    real_fault_alignment_shape_strength = 0.15
