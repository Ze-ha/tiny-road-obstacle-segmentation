"""I keep the model weights here and read the SOD archive from the parent project."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PROJECT = Path(os.environ.get("SOD_PROJECT", ROOT.parent)).resolve()
SOD = PROJECT / "data/small_obs_dataset.zip"
RESULTS = ROOT / "results"
MANIFEST = RESULTS / "manifest.csv"
CHECKPOINTS = ROOT / "checkpoints"
SEED = 302

WEATHERS = ("rain", "fog", "snow", "low_light")
LEVELS = ("light", "medium", "strong")
MEDIUM = ["original"]
ALL = ["original"]
for weather in WEATHERS:
    MEDIUM.append(weather + "_medium")
    for level in LEVELS:
        ALL.append(weather + "_" + level)

# These are the weights behind slides 10–16. New checkpoints take priority.
pilot = PROJECT / "results/final_study/models"
long = PROJECT / "results/research10h/long_training/models"
scale = PROJECT / "results/research10h/scale/models"
ORIGINAL_RUNS = {
    "clean_ce": pilot / "ce_clean_s302_e4_b8",
    "clean_wce": pilot / "wce_clean_s302_e4_b8",
    "clean_b8": pilot / "clean_s302_e4_b8",
    "weather_b8": pilot / "mix_s302_e4_b8",
    "rotate_b8": long / "clean_rotate_s302_e4_b8",
    "weather_rotate_b8": long / "weather_rotate_s302_e4_b8",
    "weather_b4": pilot / "mix_s302_e4_b4_fp32",
    "weather_rotate_b4": pilot / "rotate7_s302_e4_b4_fp32",
    "clean32": long / "clean_rotate_s302_e32_b8",
    "weather32": long / "weather_rotate_s302_e32_b8",
    "base20": pilot / "rotate7_s302_e20_b4_fp32",
    "ft640": scale / "whole_640/epoch_8",
    "ft960": scale / "whole_960/epoch_8",
    "ft1280": scale / "whole_native/epoch_8",
}


ARCHIVE = {}
for group in ("pilot", "weather", "resolution"):
    for folder in (CHECKPOINTS / group).glob("*"):
        if folder.is_dir():
            ARCHIVE[folder.name] = folder
