"""Device-agnostic (cuda / mps / cpu) training entry point for MLPTrajectoryScorer.

TODO: Load cached data/processed/*.npz, normalize features, optimize listwise CrossEntropyLoss,
      track Val Top-1 & ADE, and save best weights + normalization stats to checkpoints/.
"""

import torch


def select_device(pref: str = "auto") -> torch.device:
    if pref != "auto":
        return torch.device(pref)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


if __name__ == "__main__":
    print(f"Selected device: {select_device()}")
    print("Ready to wire dataset loading in the next iteration.")
