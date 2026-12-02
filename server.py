"""
FastAPI + WebSocket server for the lakeside pixel-grid animation.

Run with:
    .venv/bin/python server.py
or:
    .venv/bin/uvicorn server:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import asyncio
import io
import json
import os
import struct
import time
from pathlib import Path

from fastapi import FastAPI, Query, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, Response
from PIL import Image

from lakeside import HEIGHT, SEASONS, WIDTH, LakesideScene

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

app = FastAPI(title="Lakeside Pixel-Grid Server")


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
async def health() -> dict[str, object]:
    return {"status": "ok", "width": WIDTH, "height": HEIGHT, "seasons": list(SEASONS.keys())}


@app.get("/source")
async def source() -> dict[str, object]:
    lines = (BASE_DIR / "lakeside.py").read_text(encoding="utf-8").splitlines()
    return {"filename": "lakeside.py", "lines": lines}


@app.get("/frame.png")
async def snapshot(
    t: float = Query(18.2, description="Simulation timestamp in seconds"),
    season: str = Query("winter", description="Season palette: winter, autumn, or summer"),
) -> Response:
    scene = LakesideScene(season=season)
    frame, _ = scene.render_frame(t)
    img = Image.fromarray(frame, mode="RGB").resize((WIDTH * 4, HEIGHT * 4), Image.NEAREST)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return Response(content=buf.getvalue(), media_type="image/png")


@app.websocket("/ws")
async def stream_frames(websocket: WebSocket) -> None:
    await websocket.accept()
    scene = LakesideScene(season="christmas")
    paused = True
    target_fps = 30
    sim_time = 0.0
    last_tick = time.perf_counter()

    async def receive_controls() -> None:
        nonlocal paused, target_fps, sim_time, last_tick
        try:
            while True:
                raw = await websocket.receive_text()
                msg = json.loads(raw)
                if "season" in msg:
                    scene.set_season(str(msg["season"]))
                if msg.get("restart"):
                    sim_time = 0.0
                    last_tick = time.perf_counter()
                    paused = False
                if "paused" in msg:
                    paused = bool(msg["paused"])
                if "fps" in msg:
                    target_fps = max(5, min(60, int(msg["fps"])))
        except (WebSocketDisconnect, Exception):
            pass

    recv_task = asyncio.create_task(receive_controls())
    try:
        while True:
            now = time.perf_counter()
            dt = now - last_tick
            last_tick = now
            if not paused:
                sim_time += dt

            frame, meta = scene.render_frame(sim_time)
            meta["width"] = WIDTH
            meta["height"] = HEIGHT
            meta["fps"] = target_fps
            meta["paused"] = paused

            header = json.dumps(meta).encode("utf-8")
            packet = struct.pack("<I", len(header)) + header + frame.tobytes()
            await websocket.send_bytes(packet)

            elapsed = time.perf_counter() - now
            sleep_for = max(0.001, (1.0 / target_fps) - elapsed)
            await asyncio.sleep(sleep_for)
    except WebSocketDisconnect:
        pass
    finally:
        recv_task.cancel()


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("PORT", "8000"))
    uvicorn.run("server:app", host="0.0.0.0", port=port, reload=False)
