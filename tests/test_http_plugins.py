import asyncio
import json

import aiohttp
import pytest
from aiohttp import web

from livekit.agents import APIConnectOptions, APIStatusError, llm
from livekit.plugins import dify, flashtts


async def _serve(app: web.Application) -> tuple[web.AppRunner, str]:
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    return runner, f"http://127.0.0.1:{runner.addresses[0][1]}"


@pytest.mark.asyncio
async def test_dify_retries_post_reports_stream_errors_and_closes() -> None:
    requests = []

    async def available(_request):
        return web.json_response({})

    async def chat(request):
        payload = await request.json()
        query = payload["query"]
        requests.append((query, payload["conversation_id"]))
        if len(requests) == 1:
            return web.Response(status=503)
        if query == "fail":
            events = [{"event": "error", "message": "provider stream failed"}]
        else:
            events = [
                {"event": "message", "answer": "ok", "message_id": "message"},
                {"event": "message_end", "conversation_id": "conversation"},
            ]
        return web.Response(
            content_type="text/event-stream",
            text="".join(f"data: {json.dumps(event)}\n\n" for event in events),
        )

    app = web.Application()
    app.router.add_get("/conversations", available)
    app.router.add_get("/parameters", available)
    app.router.add_post("/chat-messages", chat)
    runner, url = await _serve(app)
    model = dify.LLM(api_key="test", api_base=url)
    session = model._get_session()
    options = APIConnectOptions(max_retry=1, retry_interval=0, timeout=1)

    async def complete(query: str) -> str:
        ctx = llm.ChatContext.empty()
        ctx.add_message(role="user", content=query)
        async with model.chat(chat_ctx=ctx, conn_options=options) as stream:
            return "".join(
                [chunk.delta.content or "" async for chunk in stream if chunk.delta]
            )

    try:
        assert await complete("first") == "ok"
        assert await complete("next") == "ok"
        with pytest.raises(APIStatusError, match="provider stream failed"):
            await complete("fail")
        assert requests == [
            ("first", ""),
            ("first", ""),
            ("next", "conversation"),
            ("fail", "conversation"),
        ]
    finally:
        await model.aclose()
        await runner.cleanup()
    assert session.closed


@pytest.mark.asyncio
async def test_flash_tts_yields_pcm_before_http_eof() -> None:
    release = asyncio.Event()
    # PCM with no newline. Split at an odd byte to cover arbitrary HTTP chunk boundaries.
    audio = b"\x01\x00" * 6400
    split = 6401

    async def synthesize(request):
        await request.read()
        response = web.StreamResponse(
            headers={"Content-Type": "application/octet-stream"}
        )
        await response.prepare(request)
        await response.write(audio[:split])
        await release.wait()
        await response.write(audio[split:])
        await response.write_eof()
        return response

    app = web.Application()
    app.router.add_post("/speak", synthesize)
    runner, url = await _serve(app)
    try:
        async with aiohttp.ClientSession() as session:
            model = flashtts.TTS(base_url=url, http_session=session)
            try:
                async with model.stream() as stream:
                    try:
                        stream.push_text("这是流式合成测试。")
                        stream.end_input()
                        first = await asyncio.wait_for(anext(stream), timeout=2)
                    finally:
                        release.set()
                    frames = [first.frame.data.tobytes()]
                    frames.extend(
                        [chunk.frame.data.tobytes() async for chunk in stream]
                    )
                    assert b"".join(frames) == audio
            finally:
                await model.aclose()
    finally:
        await runner.cleanup()
