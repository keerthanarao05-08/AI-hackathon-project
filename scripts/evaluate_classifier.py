"""Evaluate a classification checkpoint on a held-out split."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from medvision.training import run_evaluation

if __name__ == "__main__":
    run_evaluation("classify")
