"""Mono 16-bit PCM audio."""

from __future__ import annotations

import os
import wave
from array import array
from dataclasses import dataclass, field

from .errors import ObeyVoiceError

#: The sample rate the engine listens at.
INPUT_RATE = 16000


@dataclass(frozen=True)
class Audio:
    """Mono, 16-bit little-endian PCM samples."""

    pcm: bytes = field(repr=False)
    sample_rate: int

    @property
    def seconds(self) -> float:
        return len(self.pcm) / 2 / self.sample_rate if self.sample_rate else 0.0

    @classmethod
    def from_wav(cls, path: str | os.PathLike[str]) -> Audio:
        """Read a mono 16-bit WAV file. Other formats are refused, not converted."""
        try:
            with wave.open(os.fspath(path), "rb") as file:
                if file.getnchannels() != 1 or file.getsampwidth() != 2:
                    raise ObeyVoiceError(f"{path} is not mono 16-bit PCM")
                return cls(file.readframes(file.getnframes()), file.getframerate())
        except (wave.Error, EOFError) as error:
            raise ObeyVoiceError(f"{path} is not a PCM WAV file: {error}") from error

    def save_wav(self, path: str | os.PathLike[str]) -> None:
        with wave.open(os.fspath(path), "wb") as file:
            file.setnchannels(1)
            file.setsampwidth(2)
            file.setframerate(self.sample_rate)
            file.writeframes(self.pcm)


def join(chunks: list[Audio]) -> Audio | None:
    """One recording. A chunk at another rate, as a fallback voice sends, is converted."""
    if not chunks:
        return None
    rate = chunks[0].sample_rate
    return Audio(b"".join(_at_rate(chunk, rate) for chunk in chunks), rate)


def _at_rate(chunk: Audio, rate: int) -> bytes:
    if chunk.sample_rate == rate or not chunk.pcm:
        return chunk.pcm
    samples = array("h", chunk.pcm)
    last, step = len(samples) - 1, chunk.sample_rate / rate
    out = array("h")
    for index in range(int(len(samples) / step)):
        position = index * step
        left = int(position)
        right = min(left + 1, last)
        out.append(round(samples[left] + (samples[right] - samples[left]) * (position - left)))
    return out.tobytes()
