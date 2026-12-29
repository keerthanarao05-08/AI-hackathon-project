"""Train a single-label image classifier on local folders."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from medvision.training import run_training

if __name__ == "__main__":
    run_training("classify")
