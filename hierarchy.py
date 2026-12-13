"""WISTA label decisions used by inference and evaluation."""


def add_roots(selected, labels):
    """Keep direct root predictions and add the parent of every selected leaf."""
    chosen = set(selected)
    chosen.update(label.split("::", 1)[0] for label in selected if "::" in label)
    return [label for label in labels if label in chosen]


def classify(scores, thresholds, labels):
    selected = [label for label in labels if scores[label] >= thresholds[label]]
    return add_roots(selected, labels)
