"""Per-week settings for the two run modes, in one screen of plain Python.

CONFIGS[week][mode] is a dict. Every entry carries:
    est_minutes     what the banner tells the student to expect
    budget_minutes  the hard limit tools/check_runtimes.py enforces for bench runs
Weeks add their own keys (batch_size, epochs, img_size, ...) as they need them.
"""

MODES = ("bench", "manufacture")

CONFIGS: dict[str, dict[str, dict]] = {
    "week00": {
        "bench": {"est_minutes": 1, "budget_minutes": 2},
        "manufacture": {"est_minutes": 1, "budget_minutes": 2},
    },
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
}


def get_config(week: str, mode: str) -> dict:
    """Return a copy of the settings for one week in one mode.

    Args:
        week: Week key such as "week00".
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
