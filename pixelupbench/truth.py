"""What a model made up: whether text still reads the same, faces are the same person, and detail is real.

All three compare with the original, so they only work on clips that have one. See METHOD.md.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

TEXT_EVERY, FACE_EVERY, DETAIL_EVERY = 24, 12, 8  # frames
MODELS = Path("/opt/faces")  # YuNet finds faces, SFace compares them, both from OpenCV's model zoo
SAME_PERSON = 0.363  # SFace's own threshold on cosine similarity


def edits(a: str, b: str) -> int:
    """Levenshtein distance."""
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        before, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            before, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, before + (x != y))
    return row[-1]


def plain(text: str) -> str:
    return "".join(text.lower().split())


class TextReader:
    """Finds text in the original and reads the same places in a result."""

    def __init__(self, gpu: bool = True):
        import easyocr

        self.reader = easyocr.Reader(["en"], gpu=gpu, verbose=False)

    def find(self, original: np.ndarray) -> list[tuple[list[int], str]]:
        places = []
        height, width = original.shape[:2]
        for corners, _, _ in self.reader.readtext(original):
            xs, ys = zip(*corners, strict=True)
            places.append([max(0, int(min(xs))), min(width, int(max(xs)) + 1), max(0, int(min(ys))), min(height, int(max(ys)) + 1)])
        # Read them again the way results are read, so that both go through exactly the same steps.
        read = self.read(original, places, with_confidence=True)
        return [(box, text) for box, (text, sure) in zip(places, read, strict=True) if sure > 0.6 and len(plain(text)) >= 3]

    def read(self, picture: np.ndarray, places: list[list[int]], with_confidence: bool = False) -> list:
        import cv2

        grey = cv2.cvtColor(picture, cv2.COLOR_RGB2GRAY)
        found = []
        for box in places:
            answer = self.reader.recognize(grey, horizontal_list=[box], free_list=[], detail=1)
            text, sure = (" ".join(a[1] for a in answer), min(a[2] for a in answer)) if answer else ("", 0.0)
            found.append((text, sure) if with_confidence else text)
        return found


def text_kept(expected: list[str], found: list[str]) -> tuple[int, int]:
    """Characters that still read as in the original, and all characters."""
    right = total = 0
    for a, b in zip(map(plain, expected), map(plain, found), strict=True):
        total += len(a)
        right += len(a) - min(len(a), edits(a, b))
    return right, total


class Faces:
    """Finds faces in the original and compares the same places in a result."""

    def __init__(self, folder: Path = MODELS):
        import cv2

        self.finder = cv2.FaceDetectorYN.create(str(folder / "yunet.onnx"), "", (320, 320), 0.85, 0.3, 50)
        self.matcher = cv2.FaceRecognizerSF.create(str(folder / "sface.onnx"), "")

    def find(self, original: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
        height, width = original.shape[:2]
        self.finder.setInputSize((width, height))
        _, faces = self.finder.detect(original[..., ::-1].copy())
        return [(face, self.describe(original, face)) for face in (faces if faces is not None else []) if min(face[2:4]) >= 48]

    def describe(self, picture: np.ndarray, face: np.ndarray) -> np.ndarray:
        """Cut out with the original's eyes, nose and mouth, so that only the picture differs."""
        return self.matcher.feature(self.matcher.alignCrop(picture[..., ::-1].copy(), face)).copy()

    def likeness(self, a: np.ndarray, b: np.ndarray) -> float:
        a, b = a.ravel(), b.ravel()
        return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


class Detail:
    """Detail finer than the input could hold: how much there is, and how much of it is really in the original.

    Both pictures are reduced to the frequencies above the input's limit. The share that is real is the squared
    correlation between the two: 1 for the original itself, about 0 for texture that has nothing to do with it.
    """

    def __init__(self, scale: float):
        self.scale, self.masks = scale, {}
        self.result = self.original = self.both = 0.0

    def add(self, result, original) -> None:
        import torch

        shape = result.shape[-2:]
        if shape not in self.masks:
            fy = torch.fft.fftfreq(shape[0], device=result.device).abs()[:, None] * 2
            fx = torch.fft.rfftfreq(shape[1], device=result.device).abs()[None] * 2
            weight = torch.full_like(fx, 2.0)  # rfft keeps one of each pair of mirrored frequencies
            weight[0, 0] = 1
            if shape[1] % 2 == 0:
                weight[0, -1] = 1
            self.masks[shape] = ((torch.maximum(fy.expand(-1, fx.shape[1]), fx.expand(fy.shape[0], -1)) > 1 / self.scale) * weight)
        a, b = torch.fft.rfft2(result), torch.fft.rfft2(original)
        mask = self.masks[shape]
        self.result += float((a.abs().square() * mask).sum())
        self.original += float((b.abs().square() * mask).sum())
        self.both += float(((a * b.conj()).real * mask).sum())

    def scores(self) -> dict[str, float]:
        if not self.result or not self.original:
            return {}
        real = max(0.0, self.both) ** 2 / (self.result * self.original)
        return {"detail_amount": round(self.result / self.original, 4), "detail_real": round(real, 4)}
