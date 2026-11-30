"""
load_config.py - central config loader for the training scripts.

    from load_config import load_config
    config = load_config()
    cfg, paths = config["training"], config["paths"]

Lookup order for the config file (first hit wins):
  1. load_config("path/to/file.yaml")        explicit argument
  2. $CONFIG_PATH                            environment variable
  3. ./config.yaml | ./config.yml | ./config.json            (current directory)
  4. same names next to this file, then in its parent directory (repo root)
If nothing is found, the built-in DEFAULTS are used.

Values from the file are merged over DEFAULTS (per section), so a config only
needs the keys it wants to change. Individual values can also be overridden with
environment variables, e.g.  TRAIN__LEARNING_RATE=1e-4  PATHS__OUTPUT_DIR=runs/a
(section and key separated by a double underscore, case-insensitive).
"""
import copy
import json
import os
from pathlib import Path

DEFAULTS = {
    "training": {
        "batch_size": 1,
        "epochs": 50,
        "learning_rate": 1e-4,
        "weight_decay": 1e-2,
        "num_workers": 4,
        "max_train_steps": 10000,
        "grad_accum_steps": 4,
        "patience": 5,
    },
    "paths": {
        "captions_file": "./data/captions_new_v2.json",
        "image_dir": "./data/images_new",
        "output_dir": "output",
    },
}

# Section name used in env overrides -> section name in the config.
_ENV_SECTIONS = {"TRAIN": "training", "TRAINING": "training", "PATHS": "paths"}
_CANDIDATES = ("config.yaml", "config.yml", "config.json")

# Type coercion: YAML (YAML 1.1) parses "1e-5" as a *string*, so force numeric types.
_FLOAT_KEYS = {"learning_rate", "weight_decay"}
_INT_KEYS = {"batch_size", "epochs", "num_workers", "max_train_steps", "grad_accum_steps", "patience"}


def _find_config_file(explicit=None):
    if explicit:
        p = Path(explicit)
        if not p.is_file():
            raise FileNotFoundError(f"Config file not found: {p}")
        return p
    env = os.environ.get("CONFIG_PATH")
    if env:
        p = Path(env)
        if not p.is_file():
            raise FileNotFoundError(f"$CONFIG_PATH points to a missing file: {p}")
        return p
    here = Path(__file__).resolve().parent
    for folder in (Path.cwd(), here, here.parent):
        for name in _CANDIDATES:
            p = folder / name
            if p.is_file():
                return p
    return None


def _read_file(path):
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        return json.loads(text) or {}
    try:
        import yaml
    except ImportError as e:
        raise ImportError(
            f"{path.name} is YAML but PyYAML is not installed (pip install pyyaml), "
            "or use a config.json instead."
        ) from e
    return yaml.safe_load(text) or {}


def _apply_env_overrides(config):
    for key, raw in os.environ.items():
        if "__" not in key:
            continue
        section_env, _, name = key.partition("__")
        section = _ENV_SECTIONS.get(section_env.upper())
        if section is None or not name:
            continue
        config[section][name.lower()] = raw  # coerced below


def _coerce(config):
    cfg = config["training"]
    for k in _FLOAT_KEYS & cfg.keys():
        cfg[k] = float(cfg[k])
    for k in _INT_KEYS & cfg.keys():
        cfg[k] = int(float(cfg[k]))  # accepts 10000, "10000", 1e4
    return config


def load_config(path=None):
    """Return {"training": {...}, "paths": {...}} (plus any extra sections in the file)."""
    config = copy.deepcopy(DEFAULTS)

    file = _find_config_file(path)
    if file is not None:
        user = _read_file(file)
        if not isinstance(user, dict):
            raise ValueError(f"{file}: top level must be a mapping, got {type(user).__name__}")
        for section, values in user.items():
            if isinstance(values, dict) and isinstance(config.get(section), dict):
                config[section].update(values)
            else:
                config[section] = values
        config["_source"] = str(file)
    else:
        config["_source"] = "built-in defaults"

    _apply_env_overrides(config)
    _coerce(config)

    missing = [k for k in ("captions_file", "image_dir", "output_dir") if not config["paths"].get(k)]
    if missing:
        raise ValueError(f"Missing path settings: {missing}")
    return config


if __name__ == "__main__":
    print(json.dumps(load_config(), indent=2))
