"""small helpers: load yaml config, dotenv, logging."""
import logging
import os
from pathlib import Path

import yaml


def load_config(path="configs/default.yaml"):
    p = Path(path)
    with p.open("r") as f:
        return yaml.safe_load(f)


def load_env(env_file=".env"):
    if not os.path.exists(env_file):
        return
    with open(env_file) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())


def get_logger(name):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    return logging.getLogger(name)
