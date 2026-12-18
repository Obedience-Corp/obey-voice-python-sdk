import base64
import json
import struct
from array import array

import pytest

from obey_voice import Audio, AudioChunk, ObeyVoiceError, ProtocolError, ToolFinished, UnknownEvent
from obey_voice.audio import join
from obey_voice.events import decode


def test_audio_frames_and_json_chunks_decode_alike() -> None:
    pcm = b"\x01\x00\x02\x00"
    frame = b"OVA1" + struct.pack("<IQ", 24000, 7) + pcm
    chunk = {"type": "audio_chunk", "data": base64.b64encode(pcm).decode(), "sample_rate": 24000}
    for message in (frame, json.dumps(chunk)):
        event = decode(message)
        assert isinstance(event, AudioChunk)
        assert (event.pcm, event.sample_rate) == (pcm, 24000)


@pytest.mark.parametrize(
    "message",
    [
        b"",
        b"OVA1\x00",
        b"OVA9" + bytes(16),
        b"OVA1" + bytes(12) + b"\x00\x00",
        b"OVA1" + struct.pack("<IQ", 24000, 7) + b"\x01",
        "not json",
        "[]",
        '{"text":"no type"}',
        '{"type":"audio_chunk","data":"!!","sample_rate":24000}',
    ],
)
def test_unreadable_messages_are_protocol_errors(message: str | bytes) -> None:
    with pytest.raises(ProtocolError):
        decode(message)


def test_new_events_keep_their_payload() -> None:
    event = decode('{"type":"from_the_future","value":1}')
    assert isinstance(event, UnknownEvent)
    assert (event.type, event.raw["value"]) == ("from_the_future", 1)


def test_tool_names_are_the_functions_own() -> None:
    event = decode('{"type":"tool_call_finished","name":"agent__stock","status":"failed"}')
    assert isinstance(event, ToolFinished)
    assert (event.name, event.ok) == ("stock", False)


def test_wav_round_trip_and_refusals(tmp_path) -> None:  # type: ignore[no-untyped-def]
    audio = Audio(bytes(3200), 16000)
    audio.save_wav(tmp_path / "a.wav")
    assert Audio.from_wav(tmp_path / "a.wav") == audio
    assert audio.seconds == 0.1
    (tmp_path / "b.wav").write_text("hello")
    with pytest.raises(ObeyVoiceError, match="not a PCM WAV"):
        Audio.from_wav(tmp_path / "b.wav")


def test_joining_converts_a_fallback_voices_rate() -> None:
    ramp = Audio(array("h", range(0, 480, 2)).tobytes(), 48000)
    joined = join([Audio(bytes(240), 24000), ramp])
    assert joined is not None
    assert (joined.sample_rate, joined.seconds) == (24000, 0.01)
    assert join([]) is None
