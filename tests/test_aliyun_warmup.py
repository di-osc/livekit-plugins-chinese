import asyncio
from unittest.mock import AsyncMock, Mock

import pytest

from livekit.plugins import aliyun


@pytest.mark.asyncio
async def test_local_voice_cancels_candidate_without_closing_active(monkeypatch):
    monkeypatch.setattr(aliyun.RealtimeSession, "_main_task", AsyncMock())
    model = aliyun.WarmupModel(aliyun.QwenAudioRealtime(api_key="test"))
    session = model.session()
    active = session._active
    candidate = Mock()
    candidate.aclose = AsyncMock()
    started = asyncio.Event()

    async def wait_for_instructions(_instructions):
        started.set()
        await asyncio.Event().wait()

    candidate.update_instructions = wait_for_instructions
    monkeypatch.setattr(model.native, "_new_session", lambda options: candidate)
    try:
        await session.update_instructions("hello")
        session.start(warmup=True)
        await asyncio.wait_for(started.wait(), 1)
        session.notify_local_voice()
        await asyncio.gather(session._task, return_exceptions=True)
        candidate.aclose.assert_awaited_once()
        assert session._active is active and not active._closing
    finally:
        await session.aclose()
        await model.aclose()
