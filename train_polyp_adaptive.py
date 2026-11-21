"""Train EMCAD-B0 on Kvasir-SEG with the Adaptive RxT curriculum."""

from math import exp, isfinite

from utils.val100_data import EQUAL_PROBABILITIES, GROUPS
from utils.val100_training import main

WINDOW_EPOCHS = 5
TEMPERATURE = 0.05
MIN_PROBABILITY = 0.10


class AdaptiveSampler:
    config = {
        "window_epochs": WINDOW_EPOCHS,
        "temperature": TEMPERATURE,
        "minimum_probability": MIN_PROBABILITY,
    }

    def __init__(self):
        self.probabilities = EQUAL_PROBABILITIES
        self.history = []

    def update(self, epoch_losses):
        """Use two consecutive windows of per-condition training loss means."""
        self.history.append(dict(epoch_losses))
        if len(self.history) < 2 * WINDOW_EPOCHS:
            return None

        old_window = self.history[-2 * WINDOW_EPOCHS:-WINDOW_EPOCHS]
        new_window = self.history[-WINDOW_EPOCHS:]
        if any(
            not isfinite(epoch.get(group, float("nan")))
            for epoch in old_window + new_window for group in GROUPS
        ):
            return None

        feedback = {}
        for group in GROUPS:
            older = sum(epoch[group] for epoch in old_window) / WINDOW_EPOCHS
            recent = sum(epoch[group] for epoch in new_window) / WINDOW_EPOCHS
            progress = max(0.0, (older - recent) / max(older, 1e-8))
            feedback[group] = (older, recent, progress)

        rewards = [feedback[group][2] for group in GROUPS]
        weights = [exp((value - max(rewards)) / TEMPERATURE) for value in rewards]
        free_probability = 1 - len(GROUPS) * MIN_PROBABILITY
        self.probabilities = tuple(
            MIN_PROBABILITY + free_probability * weight / sum(weights)
            for weight in weights
        )
        return feedback


if __name__ == "__main__":
    main("adaptive_rxt", "EMCAD-B0-Adaptive-RxT-Val100", __doc__, sampler_type=AdaptiveSampler)
