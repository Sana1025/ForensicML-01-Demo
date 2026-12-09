"""Visual-only inference primitives shared by offline evaluation and the public app."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .ctc import decode
from .metrics import assess
from .model import MODEL_OPTIONS, Recognizer


def digest(path, algorithm):
    with path.open("rb") as file:
        return hashlib.file_digest(file, algorithm).hexdigest()


def frames_tensor(frames):
    return torch.from_numpy(np.ascontiguousarray(frames)).float().div_(127.5).sub_(1).unsqueeze(1)


def load_model(path, device):
    state = torch.load(path, map_location="cpu", weights_only=True)
    model = Recognizer(**{key: state["config"][key] for key in MODEL_OPTIONS})
    model.load_state_dict(state["model"])
    return model.to(device).eval(), state


@torch.inference_mode()
def model_log_probabilities(model, frames, device):
    sequence = frames_tensor(frames).unsqueeze(0).to(device)
    lengths = torch.tensor([sequence.shape[1]])
    return model(sequence, lengths)[0].float().log_softmax(-1).cpu().numpy()


def recognize(model, frames, device, decoder, width):
    return decode(model_log_probabilities(model, frames, device), decoder, width)


def load_calibration(checkpoint, calibration_file):
    calibration = json.loads(Path(calibration_file).read_text(encoding="utf-8"))
    if calibration["checkpoint_sha256"] != digest(checkpoint, "sha256"):
        raise ValueError("Calibration does not match this checkpoint")
    return calibration


def prediction_decision(sentence, score, quality, calibration):
    confidence, abstained = assess(sentence, score, quality, calibration)
    reason = "Landmark coverage or validation confidence did not meet the acceptance rule"
    return {"sentence": None if abstained else sentence, "confidence": confidence,
            "abstained": abstained, "reason": reason if abstained else None}
