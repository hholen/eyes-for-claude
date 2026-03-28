#!/usr/bin/env python3
"""Gemini Eyes — Give Claude real-time visual awareness via Gemini Live API."""

import argparse
import asyncio
import os
import signal
import socket as socket_mod
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from google import genai
from google.genai import types


RUNTIME_DIR = Path("/tmp/gemini-eyes")
PID_FILE = RUNTIME_DIR / "pid"
STATUS_FILE = RUNTIME_DIR / "status"
SOCKET_PATH = RUNTIME_DIR / "gemini-eyes.sock"

DEFAULT_SYSTEM = (
    "You are a visual assistant observing a live camera feed. "
    "When asked, describe what you see accurately and concisely."
)


def resize_frame(frame: np.ndarray, max_dim: int = 384) -> bytes:
    """Resize frame to fit within max_dim and encode as JPEG."""
    h, w = frame.shape[:2]
    if max(h, w) > max_dim:
        scale = max_dim / max(h, w)
        frame = cv2.resize(frame, (int(w * scale), int(h * scale)))
    _, jpeg = cv2.imencode(".jpg", frame)
    return jpeg.tobytes()


def get_api_key() -> str:
    """Get Google API key from env var or macOS keychain."""
    key = os.environ.get("GOOGLE_API_KEY")
    if key:
        return key
    try:
        result = subprocess.run(
            ["security", "find-generic-password", "-s", "GOOGLE_API_KEY", "-w"],
            capture_output=True,
            text=True,
            check=True,
        )
        return result.stdout.strip()
    except subprocess.CalledProcessError:
        print("Error: No API key found.", file=sys.stderr)
        print(
            "Set GOOGLE_API_KEY env var or add to macOS Keychain "
            "with service name 'GOOGLE_API_KEY'",
            file=sys.stderr,
        )
        sys.exit(1)


def write_status(status: str) -> None:
    """Write current session status to the status file."""
    STATUS_FILE.write_text(status)


def cleanup_runtime() -> None:
    """Remove all runtime files."""
    import shutil
    if RUNTIME_DIR.exists():
        shutil.rmtree(RUNTIME_DIR, ignore_errors=True)


class FFmpegCapture:
    """Capture frames using ffmpeg + AVFoundation (for Continuity Camera etc.)."""

    def __init__(self, device: str, resolution: int) -> None:
        self.device = device
        self.resolution = resolution
        self.frame_path = RUNTIME_DIR / "frame.jpg"
        self.proc = None

    def open(self) -> bool:
        """Start ffmpeg capturing frames to a file."""
        RUNTIME_DIR.mkdir(exist_ok=True)
        self.proc = subprocess.Popen(
            [
                "ffmpeg", "-y",
                "-f", "avfoundation",
                "-video_size", "1920x1080",
                "-pixel_format", "uyvy422",
                "-framerate", "2",
                "-i", self.device,
                "-vf", f"scale={self.resolution}:-1",
                "-q:v", "2",
                "-update", "1",
                str(self.frame_path),
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        # Wait for first frame
        for _ in range(30):
            time.sleep(0.5)
            if self.frame_path.exists() and self.frame_path.stat().st_size > 0:
                return True
            if self.proc.poll() is not None:
                err = self.proc.stderr.read().decode() if self.proc.stderr else ""
                print(f"ffmpeg exited: {err[-500:]}", file=sys.stderr)
                return False
        return False

    def read(self) -> tuple[bool, bytes | None]:
        """Read the latest JPEG frame."""
        if self.proc and self.proc.poll() is not None:
            return False, None
        try:
            if self.frame_path.exists():
                return True, self.frame_path.read_bytes()
        except OSError:
            pass
        return False, None

    def release(self) -> None:
        """Stop ffmpeg."""
        if self.proc:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()


class GeminiEyesServer:
    """Background server: streams webcam to Gemini, serves queries via Unix socket."""

    def __init__(self, system: str, camera: str, timeout: int, resolution: int = 1024, preview: bool = False) -> None:
        self.system = system
        self.camera = camera
        self.timeout = timeout
        self.resolution = resolution
        self.preview = preview
        self.session = None
        self.cap = None
        self.ffmpeg_cap = None
        self.use_ffmpeg = False
        self.last_query_time = time.time()
        self.running = False

    async def start(self) -> None:
        """Main entry point — sets up everything and runs the event loop."""
        RUNTIME_DIR.mkdir(exist_ok=True)
        PID_FILE.write_text(str(os.getpid()))
        write_status("starting")

        # Open camera — try OpenCV first, fall back to ffmpeg
        if self.camera.isdigit():
            idx = int(self.camera)
            self.cap = cv2.VideoCapture(idx)
            if self.cap.isOpened():
                ret, _ = self.cap.read()
                if ret:
                    print(f"Using OpenCV camera {idx}", flush=True)
                else:
                    self.cap.release()
                    self.cap = None

        if self.cap is None:
            # Use ffmpeg (handles Continuity Camera, named devices, etc.)
            print(f"Using ffmpeg for camera '{self.camera}'...", flush=True)
            self.ffmpeg_cap = FFmpegCapture(self.camera, self.resolution)
            self.use_ffmpeg = True
            if not self.ffmpeg_cap.open():
                write_status("error")
                print(
                    "Error: Could not open camera.\n"
                    "Grant permission in System Settings > Privacy & Security > Camera",
                    file=sys.stderr,
                )
                sys.exit(1)

        # Preview: save frames to file + serve via HTTP so user opens localhost
        self._preview_frame_path = RUNTIME_DIR / "preview.jpg"
        if self.preview:
            await self._start_preview_server()

        # Connect to Gemini
        api_key = get_api_key()
        client = genai.Client(api_key=api_key)

        config = types.LiveConnectConfig(
            responseModalities=["AUDIO"],
            outputAudioTranscription=types.AudioTranscriptionConfig(),
            systemInstruction=self.system,
        )

        async with client.aio.live.connect(
            model="gemini-3.1-flash-live-preview",
            config=config,
        ) as session:
            self.session = session
            self.running = True
            self.paused = False
            self.last_query_time = time.time()
            write_status("streaming")
            print(
                "\n"
                "WARNING: Webcam frames are being streamed to Google's Gemini API.\n"
                "Ensure no sensitive information (cards, passwords, documents) is visible.\n"
                "Use 'pause' command to temporarily stop streaming.\n"
                "\n"
                "Gemini Eyes started. Streaming webcam...",
                flush=True,
            )

            try:
                await asyncio.gather(
                    self._stream_frames(),
                    self._serve_queries(),
                    self._check_idle(),
                )
            except asyncio.CancelledError:
                pass

    async def _start_preview_server(self) -> None:
        """Start a tiny HTTP server that serves the latest frame as an auto-refreshing page."""
        from http.server import HTTPServer, BaseHTTPRequestHandler
        import threading

        preview_path = self._preview_frame_path
        html = b"""<!DOCTYPE html><html><head><title>Gemini Eyes Preview</title>
<style>body{margin:0;background:#000;display:flex;justify-content:center;align-items:center;height:100vh}
img{max-width:100vw;max-height:100vh}</style></head>
<body><img id="f" src="/frame.jpg"><script>
setInterval(()=>{document.getElementById('f').src='/frame.jpg?t='+Date.now()},500);
</script></body></html>"""

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path.startswith("/frame.jpg"):
                    try:
                        data = preview_path.read_bytes()
                        self.send_response(200)
                        self.send_header("Content-Type", "image/jpeg")
                        self.send_header("Cache-Control", "no-cache")
                        self.end_headers()
                        self.wfile.write(data)
                    except (FileNotFoundError, OSError):
                        self.send_response(404)
                        self.end_headers()
                else:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html")
                    self.end_headers()
                    self.wfile.write(html)

            def log_message(self, format, *args):
                pass  # Suppress request logs

        server = HTTPServer(("127.0.0.1", 7777), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        print("Preview: http://localhost:7777", flush=True)

    async def _stream_frames(self) -> None:
        """Capture and send webcam frames to Gemini at ~1 FPS."""
        while self.running:
            if self.paused:
                await asyncio.sleep(0.5)
                continue
            if self.use_ffmpeg:
                ret, jpeg_bytes = await asyncio.to_thread(self.ffmpeg_cap.read)
                if not ret or not jpeg_bytes:
                    await asyncio.sleep(1.0)
                    continue
            else:
                ret, frame = await asyncio.to_thread(self.cap.read)
                if not ret:
                    await asyncio.sleep(1.0)
                    continue
                jpeg_bytes = await asyncio.to_thread(resize_frame, frame, self.resolution)
            # Save frame for preview
            if self.preview:
                try:
                    self._preview_frame_path.write_bytes(jpeg_bytes)
                except OSError:
                    pass
            try:
                await self.session.send_realtime_input(
                    video=types.Blob(data=jpeg_bytes, mime_type="image/jpeg")
                )
            except Exception as e:
                print(f"Error sending frame: {e}", file=sys.stderr)
                write_status("error")
                self.running = False
                break
            await asyncio.sleep(1.0)


    async def _serve_queries(self) -> None:
        """Listen for queries on a Unix domain socket."""
        if SOCKET_PATH.exists():
            SOCKET_PATH.unlink()

        server = await asyncio.start_unix_server(
            self._handle_query, path=str(SOCKET_PATH)
        )
        async with server:
            while self.running:
                await asyncio.sleep(0.1)

    async def _handle_query(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        """Handle a single query from a client."""
        try:
            data = await reader.read(4096)
            query = data.decode("utf-8").strip()
            if not query:
                writer.close()
                await writer.wait_closed()
                return

            # Handle control commands
            if query == "__PAUSE__":
                self.paused = True
                write_status("paused")
                writer.write(b"Streaming paused.")
                await writer.drain()
                writer.close()
                await writer.wait_closed()
                return
            if query == "__RESUME__":
                self.paused = False
                write_status("streaming")
                writer.write(b"Streaming resumed.")
                await writer.drain()
                writer.close()
                await writer.wait_closed()
                return

            self.last_query_time = time.time()

            # Send text to Gemini within the live session
            await self.session.send_realtime_input(text=query)

            # Collect transcription text until turn is complete
            response_text = ""
            async for response in self.session.receive():
                if response.server_content:
                    sc = response.server_content
                    if sc.output_transcription and sc.output_transcription.text:
                        response_text += sc.output_transcription.text
                    if sc.turn_complete:
                        break

            writer.write(response_text.encode("utf-8"))
            await writer.drain()
        except Exception as e:
            error_msg = f"Error handling query: {e}"
            print(error_msg, file=sys.stderr)
            writer.write(error_msg.encode("utf-8"))
            await writer.drain()
        finally:
            writer.close()
            await writer.wait_closed()

    async def _check_idle(self) -> None:
        """Shut down if no queries received within the timeout period."""
        while self.running:
            await asyncio.sleep(10)
            elapsed = time.time() - self.last_query_time
            if elapsed > self.timeout:
                print(
                    f"Idle timeout ({self.timeout}s). Shutting down.",
                    flush=True,
                )
                write_status("idle-timeout")
                self.running = False
                for task in asyncio.all_tasks():
                    if task is not asyncio.current_task():
                        task.cancel()
                break

    def cleanup(self) -> None:
        """Release webcam and remove runtime files."""
        if self.cap:
            self.cap.release()
        if self.ffmpeg_cap:
            self.ffmpeg_cap.release()
        cleanup_runtime()


def cmd_start(args: argparse.Namespace) -> None:
    """Start the background webcam + Gemini streaming server."""
    server = GeminiEyesServer(
        system=args.system,
        camera=args.camera,
        timeout=args.timeout,
        resolution=args.resolution,
        preview=args.preview,
    )

    def handle_signal(sig, frame):
        server.running = False
        server.cleanup()
        sys.exit(0)

    signal.signal(signal.SIGTERM, handle_signal)
    signal.signal(signal.SIGINT, handle_signal)

    try:
        asyncio.run(server.start())
    except KeyboardInterrupt:
        pass
    finally:
        server.cleanup()


def cmd_query(args: argparse.Namespace) -> None:
    """Send a text query to the running Gemini Eyes session."""
    if not SOCKET_PATH.exists():
        print("Error: No active session. Run 'start' first.", file=sys.stderr)
        sys.exit(1)

    sock = socket_mod.socket(socket_mod.AF_UNIX, socket_mod.SOCK_STREAM)
    try:
        sock.connect(str(SOCKET_PATH))
        sock.sendall(args.text.encode("utf-8"))
        sock.shutdown(socket_mod.SHUT_WR)

        response = b""
        while True:
            chunk = sock.recv(4096)
            if not chunk:
                break
            response += chunk
        print(response.decode("utf-8"))
    except ConnectionRefusedError:
        print(
            "Error: Session socket exists but connection refused. "
            "The session may have crashed. Run 'stop' then 'start'.",
            file=sys.stderr,
        )
        sys.exit(1)
    finally:
        sock.close()


def _send_control(message: str) -> str:
    """Send a control message to the running session and return the response."""
    if not SOCKET_PATH.exists():
        print("Error: No active session. Run 'start' first.", file=sys.stderr)
        sys.exit(1)
    sock = socket_mod.socket(socket_mod.AF_UNIX, socket_mod.SOCK_STREAM)
    try:
        sock.connect(str(SOCKET_PATH))
        sock.sendall(message.encode("utf-8"))
        sock.shutdown(socket_mod.SHUT_WR)
        response = b""
        while True:
            chunk = sock.recv(4096)
            if not chunk:
                break
            response += chunk
        return response.decode("utf-8")
    finally:
        sock.close()


def cmd_pause(args: argparse.Namespace) -> None:
    """Pause frame streaming (session stays alive)."""
    print(_send_control("__PAUSE__"))


def cmd_resume(args: argparse.Namespace) -> None:
    """Resume frame streaming."""
    print(_send_control("__RESUME__"))


def cmd_status(args: argparse.Namespace) -> None:
    """Print the current session status."""
    if not STATUS_FILE.exists():
        print("No active session.")
        return
    status = STATUS_FILE.read_text().strip()
    print(status)
    if status == "streaming" and PID_FILE.exists():
        pid = PID_FILE.read_text().strip()
        print(f"PID: {pid}")


def cmd_stop(args: argparse.Namespace) -> None:
    """Stop the running session."""
    if not PID_FILE.exists():
        print("No active session.")
        return
    pid = int(PID_FILE.read_text().strip())
    try:
        os.kill(pid, signal.SIGTERM)
        print("Session stopped.")
    except ProcessLookupError:
        print("Process not found. Cleaning up stale files.")
        cleanup_runtime()


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Gemini Eyes — real-time visual awareness via Gemini Live API"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    start_p = subparsers.add_parser("start", help="Start webcam stream + Gemini session")
    start_p.add_argument(
        "--system",
        default=DEFAULT_SYSTEM,
        help="System instruction for Gemini",
    )
    start_p.add_argument(
        "--camera",
        default="0",
        help="Camera device index or ffmpeg device name (default: 0)",
    )
    start_p.add_argument(
        "--timeout",
        type=int,
        default=120,
        help="Idle timeout in seconds (default: 120)",
    )
    start_p.add_argument(
        "--resolution",
        type=int,
        default=1024,
        help="Max frame dimension in pixels (default: 1024)",
    )
    start_p.add_argument(
        "--preview",
        action="store_true",
        help="Show a live preview window of the webcam feed",
    )

    query_p = subparsers.add_parser("query", help="Ask Gemini about what it sees")
    query_p.add_argument("text", help="Question to ask Gemini")

    subparsers.add_parser("pause", help="Pause frame streaming")
    subparsers.add_parser("resume", help="Resume frame streaming")
    subparsers.add_parser("status", help="Check session status")
    subparsers.add_parser("stop", help="Stop the session")

    args = parser.parse_args()

    commands = {
        "start": cmd_start,
        "query": cmd_query,
        "pause": cmd_pause,
        "resume": cmd_resume,
        "status": cmd_status,
        "stop": cmd_stop,
    }
    commands[args.command](args)


if __name__ == "__main__":
    main()
