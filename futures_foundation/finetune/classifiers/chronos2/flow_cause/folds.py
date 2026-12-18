"""Walk-forward folds with purge and an SSL-validation tail (torch-free).

Every fit block starts 2021-05-03. A fold's test sessions drop the first
``purge`` trading days after the fit block; the fit block's validation tail is
its last ``val_fraction`` of sessions, and the training part ends ``purge``
trading days before the tail. Trading days are counted on the full store
calendar (masked sessions still count as days).
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class FoldSplit:
    fold: str
    train: tuple[str, ...]
    validation: tuple[str, ...]
    test: tuple[str, ...]
    purged: tuple[str, ...] = field(default_factory=tuple)
    test_halves_split: str | None = None

    def block_of(self, day: str) -> str | None:
        for name in ("train", "validation", "test"):
            if day in getattr(self, name):
                return name
        return None

    def assert_disjoint(self) -> None:
        sets = [set(self.train), set(self.validation), set(self.test)]
        if sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2]:
            raise RuntimeError(f"fold {self.fold}: overlapping split blocks")
        if self.train and self.validation and max(self.train) >= min(self.validation):
            raise RuntimeError(f"fold {self.fold}: train does not precede validation")
        if self.validation and self.test and max(self.validation) >= min(self.test):
            raise RuntimeError(f"fold {self.fold}: validation does not precede test")


def make_fold(fold: dict, calendar: list[str], usable: set[str], *,
              purge: int, val_fraction: float) -> FoldSplit:
    """Build one fold from the contract's fold record.

    ``calendar`` is every trading day (sorted); ``usable`` the unmasked ones.
    """
    calendar = sorted(calendar)
    fit_days = [d for d in calendar if fold["fit_start"] <= d <= fold["fit_end"]]
    test_days = [d for d in calendar if fold.get("test_start") and fold["test_start"] <= d <= fold["test_end"]]
    purged = list(test_days[:purge])
    test_days = test_days[purge:]
    n_val = max(1, int(round(len(fit_days) * val_fraction)))
    val_days = fit_days[-n_val:]
    train_days = fit_days[:-n_val]
    if purge > 0:
        purged += train_days[-purge:]
        train_days = train_days[:-purge]
    split = FoldSplit(
        fold=str(fold["id"]),
        train=tuple(d for d in train_days if d in usable),
        validation=tuple(d for d in val_days if d in usable),
        test=tuple(d for d in test_days if d in usable),
        purged=tuple(sorted(purged)),
        test_halves_split=fold.get("report_split"),
    )
    split.assert_disjoint()
    return split
