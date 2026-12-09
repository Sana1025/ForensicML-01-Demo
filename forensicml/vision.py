"""Decode video frames and extract normalized single-face mouth crops."""

import math
from dataclasses import dataclass

import cv2
import numpy as np

HEIGHT, WIDTH = 32, 64
FPS = 25
DEGRADATIONS = ("clean", "resolution", "blur", "noise", "illumination", "compression", "fps", "occlusion")


class VisualEvidenceError(ValueError):
    """The visual input is unsuitable for the configured recognizer."""


def crop_mouth(frame, left, right):
    left, right = sorted((np.asarray(left), np.asarray(right)), key=lambda point: point[0])
    delta = right - left
    distance = float(np.linalg.norm(delta))
    if distance < 3:
        raise VisualEvidenceError("Mouth corner landmarks are too close")
    center = (left + right) / 2
    angle = math.degrees(math.atan2(delta[1], delta[0]))
    transform = cv2.getRotationMatrix2D(tuple(center.tolist()), angle, WIDTH / (2.3 * distance))
    transform[:, 2] += np.array([WIDTH / 2, HEIGHT / 2]) - center
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.warpAffine(gray, transform, (WIDTH, HEIGHT), borderMode=cv2.BORDER_REPLICATE)


def degrade(frame, condition, rng):
    height, width = frame.shape[:2]
    if condition == "resolution":
        small = cv2.resize(frame, (max(1, width // 4), max(1, height // 4)), interpolation=cv2.INTER_AREA)
        return cv2.resize(small, (width, height))
    if condition == "blur":
        kernel = np.zeros((13, 13), dtype=np.float32)
        kernel[6] = 1 / 13
        return cv2.filter2D(frame, -1, kernel)
    if condition == "noise":
        return np.clip(frame.astype(np.float32) + rng.normal(0, 20, frame.shape), 0, 255).astype(np.uint8)
    if condition == "illumination":
        return (frame * 0.32).astype(np.uint8)
    if condition == "compression":
        ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 10])
        if not ok:
            raise VisualEvidenceError("Compression simulation failed")
        return cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    return frame


def decode_video(path):
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise VisualEvidenceError("Cannot open video")
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or not 1 <= fps <= 240:
            raise VisualEvidenceError("Invalid video frame rate")
        frames = []
        for _ in range(math.ceil(fps * 12) + 1):
            ok, frame = capture.read()
            if not ok:
                break
            if frame.shape[0] * frame.shape[1] > 1920 * 1080:
                scale = math.sqrt(1920 * 1080 / (frame.shape[0] * frame.shape[1]))
                frame = cv2.resize(frame, None, fx=scale, fy=scale)
            if max(frame.shape[:2]) > 720:
                scale = 720 / max(frame.shape[:2])
                frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            frames.append(frame)
        else:
            raise VisualEvidenceError("Clip exceeds 12 seconds")
    finally:
        capture.release()
    if not frames:
        raise VisualEvidenceError("Video has no readable frames")
    indices = np.rint(np.arange(0, len(frames) / fps, 1 / FPS) * fps).astype(int)
    return [frames[min(index, len(frames) - 1)] for index in indices]

@dataclass(frozen=True)
class MouthTrace:
    crops: np.ndarray
    positions: np.ndarray
    detected_frames: frozenset[int]
    quality: float


class MouthExtractor:
    def __init__(self, model_path, stride=5):
        self.detector = cv2.FaceDetectorYN.create(str(model_path), "", (320, 320), 0.72, 0.3)
        self.stride = stride

    def corners(self, frame):
        height, width = frame.shape[:2]
        resized = cv2.resize(frame, (320, 320))
        _, faces = self.detector.detect(resized)
        if faces is None:
            return None
        if len(faces) != 1:
            raise VisualEvidenceError("Multiple faces in a sampled frame")
        return faces[0, 10:14].reshape(2, 2) * [width / 320, height / 320]

    def video(self, path, condition="clean", seed=0, *, trace=False, progress=None):
        """Process a clip and optionally retain evidence for frame inspection."""
        if condition not in DEGRADATIONS:
            raise ValueError(f"Unknown degradation: {condition}")
        rng = np.random.default_rng(seed)
        if progress:
            progress('frames', 0, None)
        frames = decode_video(path)
        if progress:
            progress('frames', len(frames), len(frames))
        if condition == "fps":
            # Simulate a 12.5 Hz source presented on the model's 25 Hz clock.
            frames = [frames[index - index % 2] for index in range(len(frames))]
        elif condition not in {"clean", "occlusion"}:
            frames = [degrade(frame, condition, rng) for frame in frames]
        if len(frames) < 12:
            raise VisualEvidenceError("Clip has fewer than 12 frames after resampling")
        sample = sorted(set(range(0, len(frames), self.stride)) | {len(frames) - 1})
        valid = []
        if progress:
            progress('landmarks', 0, len(sample))
        for count, index in enumerate(sample, 1):
            corners = self.corners(frames[index])
            if corners is not None:
                valid.append((index, corners))
            if progress:
                progress('landmarks', count, len(sample))
        quality = len(valid) / len(sample)
        if quality < 0.65:
            raise VisualEvidenceError(f"Landmarks available in only {quality:.0%} of sampled frames")
        times, corners = zip(*valid)
        if max(np.diff((0, *times, len(frames) - 1)), default=0) > FPS // 2:
            raise VisualEvidenceError("Landmark detection gap exceeds half a second")
        coordinates = np.asarray(corners).reshape(-1, 4)
        positions = np.column_stack([
            np.interp(np.arange(len(frames)), times, column) for column in coordinates.T
        ])
        crops = []
        if progress:
            progress('crops', 0, len(frames))
        for count, (frame, points) in enumerate(zip(frames, positions), 1):
            crops.append(crop_mouth(frame, points[:2], points[2:]))
            if progress and (count % 10 == 0 or count == len(frames)):
                progress('crops', count, len(frames))
        crops = np.stack(crops)
        if condition == "occlusion":
            crops[:, HEIGHT // 3: 2 * HEIGHT // 3, WIDTH // 6: 5 * WIDTH // 6] = 127
        if trace:
            return MouthTrace(crops, positions, frozenset(times), quality)
        return crops, quality
