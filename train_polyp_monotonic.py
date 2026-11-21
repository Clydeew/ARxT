"""Train EMCAD-B0 on Kvasir-SEG with the Monotonic RxT curriculum."""

from utils.val100_training import main


def monotonic_probabilities(epoch, epochs):
    """Increase corruption exposure while matching a one-third mean per condition."""
    remaining = epochs - epoch
    clean = remaining * (remaining - 1) / ((epochs - 1) * (epochs - 2))
    corrupted = (1 - clean) / 2
    return clean, corrupted, corrupted


if __name__ == "__main__":
    main("monotonic_rxt", "EMCAD-B0-Monotonic-RxT-Val100", __doc__, schedule=monotonic_probabilities)
