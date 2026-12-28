import matplotlib.pyplot as plt
import numpy as np


def bar_with_interval(rec, labels, title):
    """Recovery in percent with 95% bootstrap intervals."""
    value, low, high = (100 * np.asarray(t) for t in (rec.value, rec.low, rec.high))
    fig, ax = plt.subplots(figsize=(max(4, 1.2 * len(labels) + 2), 4))
    errors = np.clip(np.stack([value - low, high - value]), 0, None)
    ax.bar(labels, value, yerr=errors, capsize=4, color="steelblue")
    ax.axhline(0, color="gray", linewidth=0.8)
    ax.set_ylabel("Recovery (%)")
    ax.set_title(title)
    return fig
