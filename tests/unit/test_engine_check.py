import asyncio
from pathlib import Path

import pytest

from obey_voice import Agent, UnsupportedEngine


def test_an_engine_that_cannot_hide_its_own_tools_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    program = tmp_path / "obey-voice"
    program.write_text('#!/bin/sh\necho \'{"keys":[{"key":"vad_threshold"}]}\'\n')
    program.chmod(0o755)
    homes = tmp_path / "homes"
    homes.mkdir()
    monkeypatch.setattr("tempfile.tempdir", str(homes))

    async def run() -> None:
        async with Agent("Ada", "Help.", model="m", engine=program).session():
            pass

    with pytest.raises(UnsupportedEngine, match="custom_agent"):
        asyncio.run(run())
    assert list(homes.iterdir()) == []
