"""Small PCM helpers for the Feishu-to-Doubao audio path."""

from __future__ import annotations

import sys
from array import array
from collections.abc import Iterator

try:
    import audioop
except ImportError:  # Python 3.13 removed audioop.
    audioop = None


def resample_24k_to_16k(pcm_s16le_24k: bytes) -> bytes:
    """Convert mono 24 kHz signed 16-bit little-endian PCM to mono 16 kHz."""

    if len(pcm_s16le_24k) % 2 != 0:
        raise ValueError("PCM int16 audio must contain an even number of bytes")
    if not pcm_s16le_24k:
        return b""

    if audioop is not None:
        converted, _ = audioop.ratecv(pcm_s16le_24k, 2, 1, 24000, 16000, None)
        return converted

    samples = array("h")
    samples.frombytes(pcm_s16le_24k)
    if sys.byteorder != "little":
        samples.byteswap()

    output_count = (len(samples) * 2) // 3
    output = array("h")
    for out_index in range(output_count):
        source_num = out_index * 3
        source_index = source_num // 2
        if source_num % 2 == 0 or source_index + 1 >= len(samples):
            sample = samples[source_index]
        else:
            sample = (samples[source_index] + samples[source_index + 1]) // 2
        output.append(sample)

    if sys.byteorder != "little":
        output.byteswap()
    return output.tobytes()


def chunk_pcm(
    pcm: bytes,
    *,
    sample_rate: int = 16000,
    channels: int = 1,
    sample_width: int = 2,
    chunk_ms: int = 20,
    frame_ms: int | None = None,
) -> Iterator[bytes]:
    """Yield PCM chunks, defaulting to 20 ms 16 kHz mono int16 frames."""

    if frame_ms is not None:
        chunk_ms = frame_ms

    if sample_rate <= 0 or channels <= 0 or sample_width <= 0 or chunk_ms <= 0:
        raise ValueError("sample_rate, channels, sample_width, and chunk_ms must be > 0")

    samples_num = sample_rate * chunk_ms
    if samples_num % 1000 != 0:
        raise ValueError("chunk_ms must produce a whole number of samples")

    chunk_size = (samples_num // 1000) * channels * sample_width
    for offset in range(0, len(pcm), chunk_size):
        yield pcm[offset : offset + chunk_size]
