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
