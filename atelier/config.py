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
            "budget_minutes": 8,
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
