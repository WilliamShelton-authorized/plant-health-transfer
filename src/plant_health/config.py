"""Small YAML configuration layer; paths are relative to the repository cwd."""

from copy import deepcopy
from pathlib import Path
import importlib.metadata
import json
import numpy as np
import platform
import random
import torch
import yaml
from plant_health import __version__


def merge_dict(base, update):
    result = deepcopy(base)
    for key, value in update.items():
        if isinstance(value, dict) and key in result:
            result[key] = merge_dict(result[key], value)
        else:
            result[key] = deepcopy(value)
    return result


def read_experiments(directory):
    directory = Path(directory)
    index = yaml.safe_load((directory / "experiments.yaml").read_text(encoding="utf-8"))
    experiments = {}
    for filename in index["include"]:
        fragment = yaml.safe_load((directory / filename).read_text(encoding="utf-8"))["experiments"]
        experiments.update(fragment)
    return experiments


def read_config(path, experiment=None, overrides=()):
    path = Path(path)
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    parent = config.pop("base", None)
    if parent:
        config = merge_dict(read_config(path.parent / parent), config)
    if experiment:
        config = merge_dict(config, read_experiments(path.parent)[experiment])
        config["experiment"] = experiment
    for assignment in overrides:
        key, value = assignment.split("=", 1)
        node = config
        parts = key.split(".")
        for part in parts[:-1]:
            node = node[part]
        node[parts[-1]] = yaml.safe_load(value)
    return config


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def seed_worker(_worker_id):
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    random.seed(seed)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def environment(device):
    names = ["torch", "torchvision", "numpy", "scikit-learn", "PyYAML", "Pillow"]
    device = torch.device(device)
    return {
        "python": platform.python_version(),
        "source_version": __version__,
        "packages": {name: importlib.metadata.version(name) for name in names},
        "cuda": torch.version.cuda,
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
    }
