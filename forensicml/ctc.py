"""Character vocabulary, CTC greedy and prefix beam decoding."""

from collections import defaultdict
from itertools import groupby

import numpy as np

SYMBOLS = ("<blank>", *" abcdefghijklmnopqrstuvwxyz0123456789")
INDEX = {character: index for index, character in enumerate(SYMBOLS[1:], 1)}
NEGATIVE_INFINITY = float("-inf")


def encode(text):
    return [INDEX[char] for char in text.strip().lower()]


def minimum_frames(target):
    return len(target) + sum(a == b for a, b in zip(target, target[1:]))


def prefix_beam(log_probs, width, progress=None, diagnostics=None):
    if width < 1:
        raise ValueError("Beam width must be positive")
    beams = {(): (0.0, NEGATIVE_INFINITY)}
    for count, frame in enumerate(log_probs, 1):
        next_beams = defaultdict(lambda: [NEGATIVE_INFINITY, NEGATIVE_INFINITY])
        for prefix, (blank, nonblank) in beams.items():
            total = np.logaddexp(blank, nonblank)
            same = next_beams[prefix]
            same[0] = np.logaddexp(same[0], total + frame[0])
            for token, probability in enumerate(frame[1:], start=1):
                if prefix and token == prefix[-1]:
                    same[1] = np.logaddexp(same[1], nonblank + probability)
                    extension = blank + probability
                else:
                    extension = total + probability
                extended = next_beams[prefix + (token,)]
                extended[1] = np.logaddexp(extended[1], extension)
        beams = dict(sorted(next_beams.items(), key=lambda item: -np.logaddexp(*item[1]))[:width])
        if diagnostics is not None:
            diagnostics(len(next(iter(beams))))
        if progress and (count % 10 == 0 or count == len(log_probs)):
            progress(count, len(log_probs))
    return next(iter(beams))


def sequence_score(log_probs, sequence):
    """Geometric mean per-frame posterior mass of all paths yielding sequence."""
    states = np.zeros(len(sequence) * 2 + 1, dtype=int)
    states[1::2] = sequence
    scores = np.full(len(states), NEGATIVE_INFINITY)
    scores[0] = 0
    skip = np.zeros(len(states), dtype=bool)
    skip[2:] = (states[2:] != 0) & (states[2:] != states[:-2])
    for frame in log_probs:
        previous = np.full(len(states), NEGATIVE_INFINITY)
        previous[1:] = scores[:-1]
        skip_previous = np.full(len(states), NEGATIVE_INFINITY)
        skip_previous[2:] = scores[:-2]
        scores = frame[states] + np.logaddexp(np.logaddexp(scores, previous), np.where(skip, skip_previous, NEGATIVE_INFINITY))
    return float(np.clip(np.exp(np.logaddexp.reduce(scores[-2:]) / len(log_probs)), 0, 1))


def decode(log_probs, method="greedy", width=8, *, progress=None, diagnostics=None):
    if method == "greedy":
        sequence = tuple(int(token) for token, _ in groupby(log_probs.argmax(axis=1)) if token != 0)
    elif method == "beam":
        sequence = prefix_beam(log_probs, width, progress, diagnostics)
    else:
        raise ValueError(f"Unknown decoder: {method}")
    return "".join(SYMBOLS[token] for token in sequence).strip(), sequence_score(log_probs, sequence)
