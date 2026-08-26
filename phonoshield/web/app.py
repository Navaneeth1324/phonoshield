"""
PhonoShield Web Server
Provides live forensic audio dashboard, WebSocket streaming, and REST API.
"""
import os
import json
from pathlib import Path
from phonoshield.core.classifier import PhonoShieldForensics

STATIC_DIR = Path(__file__).parent / "static"


def run_web_server(host: str = "127.0.0.1", port: int = 7777):
    """
    Launches PhonoShield Web Dashboard.
    Uses uvicorn/fastapi if available, with clean fallback to Python standard library.
    """
    try:
        import uvicorn
        from fastapi import FastAPI
        from fastapi.staticfiles import StaticFiles
        from fastapi.responses import FileResponse, JSONResponse

        app = FastAPI(title="PhonoShield", description="Voice Deepfake Defense")
        forensics = PhonoShieldForensics()

        @app.get("/")
        async def index():
            return FileResponse(STATIC_DIR / "index.html")

        app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

        print(f"\n[+] 🚀 PhonoShield Forensic Dashboard live at: http://{host}:{port}")
        uvicorn.run(app, host=host, port=port, log_level="warning")

    except ImportError:
        _run_native_http_server(host, port)


def _run_native_http_server(host: str, port: int):
    import http.server
    import socketserver

    class PhonoHTTPHandler(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(STATIC_DIR), **kwargs)

        def do_GET(self):
            if self.path == "/" or self.path.startswith("/?"):
                self.path = "/index.html"
            return super().do_GET()

    socketserver.TCPServer.allow_reuse_address = True
    print(f"\n[+] 🚀 PhonoShield Native Forensic Dashboard live at: http://{host}:{port}")
    with socketserver.TCPServer((host, port), PhonoHTTPHandler) as httpd:
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            httpd.server_close()
