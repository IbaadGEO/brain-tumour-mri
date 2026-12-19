"""Show live progress for every stage: unpack, convert, train, test.

Usage: python progress.py [DATA_DIR, default data] [RUNS_DIR, default runs]
(refreshes every 5 s; Ctrl+C to stop)
"""
import json
import sys
import time
from pathlib import Path

import pandas as pd

N_CASES = 484


def _bar(frac: float, width: int = 30) -> str:
    frac = min(max(frac, 0.0), 1.0)
    n = round(frac * width)
    return "[" + "#" * n + "-" * (width - n) + f"] {frac:4.0%}"


def _hms(seconds: float) -> str:
    m = int(seconds) // 60
    return f"{m // 60}h {m % 60:02d}m"


def _line(name: str, frac: float, note: str = "") -> str:
    return f"{name:<9} {_bar(frac)}  {note}".rstrip()


def render(data: Path, runs: Path) -> str:
    raw = data / "raw" / "Task01_BrainTumour"
    n_raw = sum(len(list((raw / d).glob("BRATS_*.nii.gz"))) for d in ("imagesTr", "labelsTr"))
    n_conv = len(list((data / "prepared").glob("*_lab.npy")))
    lines = [_line("Unpack", n_raw / (2 * N_CASES), f"{n_raw}/{2 * N_CASES} files (scans + labels)"),
             _line("Convert", n_conv / N_CASES, f"{n_conv}/{N_CASES} scans")]

    run_dirs = [d for d in Path(runs).glob("*") if (d / "config.json").exists()] if Path(runs).exists() else []
    if not run_dirs:
        return "\n".join(lines + [_line("Train", 0, "not started"), _line("Test", 0, "not started")])
    run = max(run_dirs, key=lambda d: (d / "config.json").stat().st_mtime)
    epochs = int(json.loads((run / "config.json").read_text())["epochs"])
    hist = pd.read_csv(run / "history.csv") if (run / "history.csv").exists() else pd.DataFrame()
    done = len(hist)
    if done:
        per_epoch = hist.train_s.mean() + (hist.val_s.sum() / done if "val_s" in hist else 0)
        best = hist.filter(like="tune_").mean(axis=1).max() if "tune_wt" in hist else float("nan")
        note = f"epoch {done}/{epochs}  ~{_hms(per_epoch * (epochs - done))} left"
        if best == best:
            note += f"  best tune Dice {best:.3f}"
    else:
        note = f"epoch 0/{epochs}  (starting)"
    lines.append(_line(f"Train", done / epochs, f"{run.name}: {note}"))
    tested = (run / "test_dice.csv").exists()
    lines.append(_line("Test", float(tested), "done" if tested else "waits for training"))
    return "\n".join(lines)


if __name__ == "__main__":
    data = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "data"
    runs = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).parent / "runs"
    try:
        while True:
            print("\033[2J\033[H" + f"Brain Tumour MRI progress\n\n" + render(data, runs), flush=True)
            time.sleep(5)
    except KeyboardInterrupt:
        pass
