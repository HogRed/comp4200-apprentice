"""Per-week settings for the two run modes, in one screen of plain Python.

CONFIGS[week][mode] is a dict. Every entry carries:
    est_minutes     what the banner tells the student to expect
    budget_minutes  the hard limit tools/check_runtimes.py enforces for bench runs
Weeks add their own keys (batch_size, epochs, img_size, ...) as they need them.
"""

MODES = ("bench", "manufacture")

CONFIGS: dict[str, dict[str, dict]] = {
    "week01": {
        "bench": {
            "est_minutes": 1,
            "budget_minutes": 8,
            "n_train": 10_000,
            "n_val": 1_000,
            "batch_size": 64,
            "epochs": 3,
            "lr": 0.1,
            "hidden": 128,
        },
        "manufacture": {
            "est_minutes": 5,
            "budget_minutes": 15,
            "n_train": 60_000,
            "n_val": 10_000,
            "batch_size": 128,
            "epochs": 10,
            "lr": 0.1,
            "hidden": 128,
        },
    },
    "week02": {
        "bench": {
            "est_minutes": 3,
            "budget_minutes": 10,
            "n_train": 20_000,
            "n_val": 2_000,
            "batch_size": 64,
            "epochs": 10,
            "lr": 0.01,
            "momentum": 0.9,
        },
        "manufacture": {
            "est_minutes": 10,
            "budget_minutes": 30,
            "n_train": 50_000,
            "n_val": 10_000,
            "batch_size": 128,
            "epochs": 15,
            "lr": 0.01,
            "momentum": 0.9,
        },
    },
    "week03": {
        "bench": {
            "est_minutes": 3,
            "budget_minutes": 10,
            "n_train": 10_000,
            "n_val": 2_000,
            "batch_size": 64,
            "epochs": 7,
            "lr": 0.05,
            "momentum": 0.9,
            "weight_decay": 5e-4,
            "lensnet_epochs": 5,
            "lensnet_lr": 0.01,
            "per_class_train": 100,
            "per_class_val": 200,
            "scratch_epochs": 7,
            "head_epochs": 200,
            "head_lr": 0.01,
            "finetune_last_stage": False,
        },
        "manufacture": {
            "est_minutes": 15,
            "budget_minutes": 30,
            "n_train": 50_000,
            "n_val": 10_000,
            "batch_size": 128,
            "epochs": 30,
            "lr": 0.1,
            "momentum": 0.9,
            "weight_decay": 5e-4,
            "lensnet_epochs": 15,
            "lensnet_lr": 0.01,
            "per_class_train": 500,
            "per_class_val": 200,
            "scratch_epochs": 30,
            "head_epochs": 200,
            "head_lr": 0.01,
            "finetune_last_stage": True,
            "finetune_epochs": 5,
        },
    },
    "week04": {
        "bench": {
            "est_minutes": 2,
            # Raised from 8 (Joe, 2026-12-20): the whole notebook takes about 3 min on a laptop
            # and the CI test runner is about 3x slower (est. 8-9 min there). est_minutes is what the
            # banner shows: the laptop training run alone (about 2 min). 10 is the course cap.
            "budget_minutes": 10,
            "n_points": 8_000,
            "schedule": "linear",
            "T": 1000,
            "beta_start": 1e-4,
            "beta_end": 0.02,
            "steps": 10_000,
            "batch_size": 256,
            "lr": 1e-3,
            "time_dim": 32,
            "coord_dim": 32,
            "coord_scale": 25.0,
            "hidden": 128,
            "layers": 3,
            "n_samples": 2000,
            "checkpoint_every": 5000,
        },
        "manufacture": {
            "est_minutes": 6,
            "budget_minutes": 30,
            "n_points": 20_000,
            "schedule": "linear",
            "T": 1000,
            "beta_start": 1e-4,
            "beta_end": 0.02,
            "steps": 40_000,
            "batch_size": 256,
            "lr": 1e-3,
            "time_dim": 32,
            "coord_dim": 32,
            "coord_scale": 25.0,
            "hidden": 128,
            "layers": 3,
            "n_samples": 2000,
            "checkpoint_every": 5000,
        },
    },
    "week05": {
        "bench": {
            "est_minutes": 2,
            "budget_minutes": 10,
            "n_train": 10_000,
            "n_val": 1_000,
            "img_size": 16,
            "base": 16,
            "time_dim": 64,
            "T": 1000,
            "beta_start": 1e-4,
            "beta_end": 0.02,
            "batch_size": 64,
            "epochs": 8,
            "lr": 2e-3,
            "n_samples": 16,
            "n_ddim": 64,
            "ddim_steps": 50,
            "n_inpaint": 8,
            "resample": 1,
            "judge_epochs": 3,
            "pretrained_inpaint": False,
            "sd_model": "stable-diffusion-v1-5/stable-diffusion-inpainting",
            "sd_steps": 25,
        },
        "manufacture": {
            "est_minutes": 30,
            "budget_minutes": 90,
            "n_train": 60_000,
            "n_val": 10_000,
            "img_size": 28,
            "base": 32,
            "time_dim": 64,
            "T": 1000,
            "beta_start": 1e-4,
            "beta_end": 0.02,
            "batch_size": 128,
            "epochs": 20,
            "lr": 2e-3,
            "n_samples": 64,
            "n_ddim": 64,
            "ddim_steps": 50,
            "n_inpaint": 8,
            "resample": 5,
            "judge_epochs": 3,
            "pretrained_inpaint": True,
            "sd_model": "stable-diffusion-v1-5/stable-diffusion-inpainting",
            "sd_steps": 25,
        },
    },
    "week06": {
        "bench": {
            "est_minutes": 3,
            "budget_minutes": 5,
            "vocab_size": 2048,
            "parity_vocab_size": 512,
            "context": 256,
            "stride": 128,
            "batch_size": 8,
            "dim": 256,
        },
        "manufacture": {
            "est_minutes": 5,
            "budget_minutes": 10,
            "vocab_size": 4096,
            "parity_vocab_size": 1024,
            "context": 1024,
            "stride": 1024,
            "batch_size": 4,
            "dim": 768,
        },
    },
    "week07": {
        "bench": {
            "est_minutes": 1,
            "budget_minutes": 5,
            "context": 32,
            "batch_size": 32,
            "dim": 64,
            "steps": 300,
            "lr": 3e-3,
        },
        "manufacture": {
            "est_minutes": 3,
            "budget_minutes": 15,
            "context": 256,
            "batch_size": 16,
            "dim": 256,
            "steps": 600,
            "lr": 3e-3,
        },
    },
    "week08": {
        "bench": {
            "est_minutes": 1,
            "budget_minutes": 5,
            "context": 32,
            "batch_size": 32,
            "dim": 64,
            "heads": 4,
            "dropout": 0.1,
            "steps": 300,
            "lr": 3e-3,
        },
        "manufacture": {
            "est_minutes": 3,
            "budget_minutes": 20,
            "context": 256,
            "batch_size": 4,
            "dim": 64,
            "heads": 4,
            "dropout": 0.1,
            "steps": 300,
            "lr": 3e-3,
        },
    },
    "week09": {
        "bench": {
            "est_minutes": 1,
            "budget_minutes": 5,
            "prompt": "The master looked at",
            "new_tokens": 10,
        },
        "manufacture": {
            "est_minutes": 1,
            "budget_minutes": 5,
            "prompt": "The master looked at",
            "new_tokens": 30,
        },
    },
    "week10": {
        "bench": {
            "est_minutes": 4,
            # Over the 10-minute ceiling by Joe's exception (2026-12-14): 4.0 min on the
            # laptop, but past 10 on the 2-vCPU GitHub runner (conventions decision log).
            "budget_minutes": 15,
            "model": {
                "vocab_size": 50257,
                "context_length": 64,
                "emb_dim": 128,
                "n_heads": 4,
                "n_layers": 2,
                "drop_rate": 0.1,
                "qkv_bias": False,
            },
            "batch_size": 8,
            "stride": 64,
            "epochs": 20,
            "lr": 4e-4,
            "weight_decay": 0.1,
            "eval_freq": 16,
            "eval_iter": 4,
            "prompt": "The master looked at",
            "checkpoint": False,
        },
        "manufacture": {
            "est_minutes": 10,
            "budget_minutes": 30,
            "model": {
                "vocab_size": 50257,
                "context_length": 256,
                "emb_dim": 768,
                "n_heads": 12,
                "n_layers": 12,
                "drop_rate": 0.1,
                "qkv_bias": False,
            },
            "batch_size": 2,
            "stride": 256,
            "epochs": 10,
            "lr": 4e-4,
            "weight_decay": 0.1,
            "eval_freq": 5,
            "eval_iter": 5,
            "prompt": "The master looked at",
            "checkpoint": True,
        },
    },
    "week11": {
        # Bench fine-tunes on the first 32 of the 65 training windows (16 steps) so the
        # 2-vCPU CI runner stays under 10 minutes (week 11 spec §7.6).
        "bench": {
            "est_minutes": 3,
            "budget_minutes": 10,
            # GPT-2 124M's own shape (LLMFS 5.5): q/k/v biases on, 1024 positions, no dropout.
            "model": {
                "vocab_size": 50257,
                "context_length": 1024,
                "emb_dim": 768,
                "n_heads": 12,
                "n_layers": 12,
                "drop_rate": 0.0,
                "qkv_bias": True,
            },
            "weights": "gpt2-124M.pt",
            "context": 256,
            "batch_size": 2,
            "stride": 256,
            "train_windows": 32,
            "epochs": 1,
            "peak_lr": 5e-5,
            "initial_lr": 1e-6,
            "min_lr": 1e-6,
            "warmup_fraction": 0.2,
            "weight_decay": 0.1,
            "eval_freq": 4,
            "eval_iter": 4,
            "prompt": "The master looked at",
            "new_tokens": 30,
            "checkpoint": False,
        },
        "manufacture": {
            "est_minutes": 2,  # 1.6 min on a Colab T4, GPT-2 download included (2026-12-16)
            "budget_minutes": 30,
            # GPT-2 124M's own shape (LLMFS 5.5): q/k/v biases on, 1024 positions, no dropout.
            "model": {
                "vocab_size": 50257,
                "context_length": 1024,
                "emb_dim": 768,
                "n_heads": 12,
                "n_layers": 12,
                "drop_rate": 0.0,
                "qkv_bias": True,
            },
            "weights": "gpt2-124M.pt",
            "context": 256,
            "batch_size": 2,
            "stride": 256,
            "train_windows": None,
            "epochs": 3,
            "peak_lr": 5e-5,
            "initial_lr": 1e-6,
            "min_lr": 1e-6,
            "warmup_fraction": 0.2,
            "weight_decay": 0.1,
            "eval_freq": 8,
            "eval_iter": 4,
            "prompt": "The master looked at",
            "new_tokens": 30,
            "checkpoint": True,
        },
    },
    "week12": {
        # Classification fine-tuning on the de-duplicated, balanced SMS Spam Collection
        # (914 / 130 / 262 messages); bench caps messages at 64 tokens (week 12 spec §7.6).
        "bench": {
            "est_minutes": 4,
            # Over the 10-minute ceiling by Joe's exception (2026-12-18): 4.8 to 10.6 min on GitHub's
            # runners, whose speed varies (conventions decision log).
            "budget_minutes": 15,
            # GPT-2 124M's own shape (LLMFS 5.5): q/k/v biases on, 1024 positions, no dropout.
            "model": {
                "vocab_size": 50257,
                "context_length": 1024,
                "emb_dim": 768,
                "n_heads": 12,
                "n_layers": 12,
                "drop_rate": 0.0,
                "qkv_bias": True,
            },
            "weights": "gpt2-124M.pt",
            "max_length": 64,
            "epochs": 1,
            "batch_size": 8,
            "lr": 5e-5,
            "weight_decay": 0.1,
            "eval_freq": 50,
            "eval_iter": 5,
            "train_frac": 0.7,
            "val_frac": 0.1,
            "seed": 1851,
            "checkpoint": False,  # about 2 minutes on a CPU, one epoch: nothing worth saving
        },
        "manufacture": {
            "est_minutes": 8,
            "budget_minutes": 20,
            # GPT-2 124M's own shape (LLMFS 5.5): q/k/v biases on, 1024 positions, no dropout.
            "model": {
                "vocab_size": 50257,
                "context_length": 1024,
                "emb_dim": 768,
                "n_heads": 12,
                "n_layers": 12,
                "drop_rate": 0.0,
                "qkv_bias": True,
            },
            "weights": "gpt2-124M.pt",
            "max_length": None,  # pad to the longest training message, as LLMFS 6.3
            "epochs": 5,
            "batch_size": 8,
            "lr": 5e-5,
            "weight_decay": 0.1,
            "eval_freq": 50,
            "eval_iter": 5,
            "train_frac": 0.7,
            "val_frac": 0.1,
            "seed": 1851,
            "checkpoint": False,  # minutes on a T4; nothing worth saving between epochs
        },
    },
    "week13": {
        # Instruction fine-tuning and LoRA on the 1,100-entry instruction dataset (week 13 spec §8).
        "bench": {
            "est_minutes": 8,
            # Over the 10-minute ceiling by Joe's exception (2026-12-18): 4.8 to 10.1 min on GitHub's
            # runners, whose speed varies (conventions decision log).
            "budget_minutes": 15,
            # GPT-2 shape with q/k/v biases on and no dropout, as weeks 11-12 (exact parity at init).
            "model": {
                "vocab_size": 50257,
                "context_length": 1024,
                "emb_dim": 768,
                "n_heads": 12,
                "n_layers": 12,
                "drop_rate": 0.0,
                "qkv_bias": True,
            },
            "weights": "gpt2-124M.pt",
            "max_train": 200,
            "batch_size": 8,
            "epochs": 1,
            "lr": 5e-5,
            "lora_lr": 8e-4,  # lowest validation loss of 1e-4, 3e-4, 8e-4 (sweep, 2026-12-18)
            "weight_decay": 0.1,
            "lora_rank": 16,
            "lora_alpha": 16,
            "eval_freq": 10,
            "eval_iter": 2,
            "n_responses": 10,
            "max_new_tokens": 48,
            "allowed_max_length": 1024,
            "seed": 1851,
            "checkpoint": False,
        },
        "manufacture": {
            "est_minutes": 20,
            "budget_minutes": 45,
            # GPT-2 shape with q/k/v biases on and no dropout, as weeks 11-12 (exact parity at init).
            "model": {
                "vocab_size": 50257,
                "context_length": 1024,
                "emb_dim": 1024,
                "n_heads": 16,
                "n_layers": 24,
                "drop_rate": 0.0,
                "qkv_bias": True,
            },
            "weights": "gpt2-355M.pt",
            "max_train": None,
            "batch_size": 8,
            "epochs": 2,
            "lr": 5e-5,
            "lora_lr": 8e-4,  # the bench sweep's winner; the only rate tried on 355M
            "weight_decay": 0.1,
            "lora_rank": 16,
            "lora_alpha": 16,
            "eval_freq": 5,
            "eval_iter": 5,
            "n_responses": 107,
            "max_new_tokens": 256,
            "allowed_max_length": 1024,
            "seed": 1851,
            "checkpoint": False,
        },
    },
    "week14": {
        # A small ViT and a small CLIP, sized for class on a CPU, so both modes are the same.
        "bench": {
            "est_minutes": 3,
            "budget_minutes": 10,
            "n_train": 6000,  # the Masterpiece kit's toy images, half with one shape
            "n_val": 1000,
            "patch": 4,
            "dim": 64,
            "heads": 4,
            "layers": 2,
            "drop_rate": 0.0,
            "qkv_bias": True,
            "joint_dim": 64,  # width of the space images and captions share
            "vit_steps": 470,
            "masked_steps": 100,  # a blind class token learns nothing more from extra steps
            "clip_steps": 800,
            "batch_size": 64,
            "clip_batch": 32,
            "lr": 1e-3,
            "warmup_frac": 0.1,
            "init_temperature": 0.07,  # CLIP's start: scores are multiplied by 1 / 0.07
            "max_scale": 100,
            "seed": 1851,
        },
        "manufacture": {
            "est_minutes": 3,
            "budget_minutes": 10,
            "n_train": 6000,  # the Masterpiece kit's toy images, half with one shape
            "n_val": 1000,
            "patch": 4,
            "dim": 64,
            "heads": 4,
            "layers": 2,
            "drop_rate": 0.0,
            "qkv_bias": True,
            "joint_dim": 64,  # width of the space images and captions share
            "vit_steps": 470,
            "masked_steps": 100,  # a blind class token learns nothing more from extra steps
            "clip_steps": 800,
            "batch_size": 64,
            "clip_batch": 32,
            "lr": 1e-3,
            "warmup_frac": 0.1,
            "init_temperature": 0.07,  # CLIP's start: scores are multiplied by 1 / 0.07
            "max_scale": 100,
            "seed": 1851,
        },
    },
    "week15": {
        # Stage 1 (bench): the kit's toy shapes and toy encoder, P9's GPT at toy size, on a CPU.
        "bench": {
            "est_minutes": 1,  # measured 2026-12-21: stage1.ipynb in 20 s on the laptop CPU
            "budget_minutes": 10,
            "k": 2,  # prefix vectors the mapper hands the language model
            "encoder_dim": 64,  # the kit's toy encoder: one 64-number vector per image
            "gpt": {
                "vocab_size": 12,  # the toy captioner's word list
                "context_length": 10,  # K = 2 prefix slots + up to 8 words (no <start>)
                "emb_dim": 64,
                "n_heads": 4,
                "n_layers": 2,
                "drop_rate": 0.0,
                "qkv_bias": False,
            },
            "n_train": 6000,  # toy images, as in the kit and week 14
            "n_val": 1000,
            "batch_size": 64,
            "steps": 300,
            "lr": 1e-3,
            "seed": 1851,
        },
        # Stage 2 (manufacture): CLIP ViT-B/32 + GPT-2 124M with LoRA on COCO, one T4 session.
        "manufacture": {
            # Measured 2026-12-23 on a Colab T4 (reference/results-t4.json): embedding 84 s,
            # the 1,250 training steps 392 s, captioning the 500 test photos 15 s, peak GPU
            # memory 2.62 GB. About 8 minutes of work; the estimate leaves room for the first
            # run's downloads (about 1.2 GB) and slower team code.
            "est_minutes": 15,
            "budget_minutes": 90,
            "k": 10,  # prefix vectors from the mapper
            "lora_rank": 16,
            "lora_alpha": 16,
            "steps": 1250,
            "batch_size": 32,
            "lr_lora": 8e-4,
            "lr_mapper": 1e-3,
            "weight_decay": 0.01,
            "warmup_frac": 0.05,
            "grad_clip": 1.0,
            "max_tokens": 30,  # longest caption generated or trained on
            "checkpoint_every": 250,  # steps between saves, so a Colab disconnect costs little
            "seed": 1851,
            "n_train": 4000,
            "n_val": 500,
            "n_test": 500,
        },
    },
}


def get_config(week: str, mode: str) -> dict:
    """Return a copy of the settings for one week in one mode.

    Args:
        week: Week key such as "week01".
        mode: "bench" or "manufacture".

    Returns:
        A fresh dict, so a notebook can change values without touching CONFIGS.

    Raises:
        KeyError: if the week or mode has no entry.
    """
    if week not in CONFIGS:
        known = ", ".join(sorted(CONFIGS))
        raise KeyError(f"No config for week {week!r}. Known weeks: {known}")
    if mode not in CONFIGS[week]:
        raise KeyError(f"Week {week!r} has no {mode!r} config. Modes: {', '.join(MODES)}")
    return dict(CONFIGS[week][mode])
