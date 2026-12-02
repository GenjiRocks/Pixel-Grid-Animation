# Pixel-Grid-Animation

A procedural `144×144` pixel-grid / dot-matrix lakeside animation powered by **NumPy**, **FastAPI**, and **WebSockets**, paired with a live-executing code viewer and four seasonal themes.

## Features

- **Procedural `144×144` Pixel Engine (`lakeside.py`)**
  - Progressive fade-in from a pure black screen (`t = 0.00s`) when you press **`start`**
  - Gently rocking two-rope swing (`th = 0.065 * sin(TAU * t / SWING_PERIOD)`) with a shifting shore shadow
  - Animated lake ripples, tree reflection, 16 twinkling water sparkles, atmospheric light beams, and swaying hanging moss
  - 72 seasonal particles (snowflakes, autumn leaves, or summer fireflies)
- **Four Seasonal Themes**
  - `christmas` (default) — twilight winter sky with a snow-dusted pine tree, golden star, and 20 twinkling lights
  - `winter` — crisp snowy shore and falling snowflakes
  - `autumn` — warm amber sky, golden shore, and falling leaves
  - `summer` — sunlit lake and glowing fireflies
- **Live Code & Dot-Matrix Viewer (`static/index.html`)**
  - Side-by-side live `lakeside.py` code panel with real-time variable telemetry (`t`, `season`, `th`, `swing`, `sparkles`, `particles`, `lights`)
  - Lossless 30 FPS binary RGB WebSocket stream rendered on an HTML5 `<canvas>` with a toggleable dot-matrix grid overlay
  - `start` (launch/replay from black), `pause` / `resume`, `dot-matrix` toggle, and `full file` / `render_frame` code view toggle

## Project Structure

```text
Pixel-Grid-Animation/
├── lakeside.py        # Procedural 144x144 NumPy animation engine
├── server.py          # FastAPI + WebSocket frame server & HTTP endpoints
├── requirements.txt   # Python dependencies
└── static/
    └── index.html     # Two-column live code & dot-matrix canvas viewer
```

## Setup & Run

1. **Clone the repository**

   ```bash
   git clone https://github.com/GenjiRocks/Pixel-Grid-Animation.git
   cd Pixel-Grid-Animation
   ```

2. **Create and activate a virtual environment**

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

   *(On Windows PowerShell: `.venv\Scripts\Activate.ps1`)*

3. **Install dependencies**

   ```bash
   pip install -r requirements.txt
   ```

4. **Start the server**

   ```bash
   python server.py
   ```

   To use a custom port:

   ```bash
   PORT=8080 python server.py
   ```

5. **Open in your browser**

   Visit [http://localhost:8000](http://localhost:8000) and click **`start`** to launch the animation from a black screen.

## API Endpoints

| Endpoint | Description |
| --- | --- |
| `GET /` | Web UI (live code panel + dot-matrix animation canvas) |
| `WS /ws` | 30 FPS binary RGB frame stream + JSON control messages (`season`, `paused`, `restart`, `fps`) |
| `GET /source` | Returns `lakeside.py` source lines as JSON for the live code panel |
| `GET /frame.png?t=18.2&season=christmas` | Renders a single upscaled PNG snapshot at timestamp `t` |
| `GET /health` | Server status, grid dimensions, and available seasons |

## Deployment Note

Because this app streams frames at 30 FPS over a persistent **WebSocket (`/ws`)**, it is best hosted on platforms that support long-running Python/Uvicorn processes (e.g., **Render**, **Railway**, **Fly.io**, or a VPS) rather than stateless serverless platforms like Vercel.

## Tech Stack

- [Python](https://www.python.org/) & [NumPy](https://numpy.org/)
- [FastAPI](https://fastapi.tiangolo.com/) & [Uvicorn](https://www.uvicorn.org/)
- [WebSockets](https://websockets.readthedocs.io/)
- [Pillow](https://python-pillow.org/)
