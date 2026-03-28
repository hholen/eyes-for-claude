# Eyes for Claude

Claude can read your code, write your tests, and refactor your codebase. But it can't see the thing sitting on your desk.

This gives it eyes. Point a webcam at whatever you're working on — a circuit board, a whiteboard sketch, a document — and Claude can describe, read, and answer questions about what's in front of the camera.

Under the hood, it streams your webcam to Google's [Gemini Live API](https://ai.google.dev/gemini-api/docs/live-api) at 1 frame per second. [Claude Code](https://docs.anthropic.com/en/docs/claude-code) queries it via Bash. Gemini watches silently and builds visual context over time, so it can answer questions about things that happened minutes ago, not just what's on screen right now.

## Why I built this

I was working on a hardware project with Claude Code and kept taking screenshots to show it what was on my desk. That's fine once, but when you're iterating on a physical thing — reading PCB labels, checking wiring, comparing a schematic to reality — the screenshot loop gets old fast.

This keeps a camera pointed at the workspace and lets Claude ask questions about it whenever it needs to. It works standalone too — you don't need Claude Code to use it.

## How it works

```
┌──────────┐   JPEG @ 1fps   ┌─────────────────┐
│  Webcam  │ ───────────────> │  Gemini Live API │
└──────────┘                  │  (WebSocket)     │
                              └────────┬────────┘
┌──────────┐   text query             │
│  Client  │ ──────────────> Unix     │
│  (query) │ <────────────── socket   │
└──────────┘   text response          │
                              ┌───────┴────────┐
                              │  Gemini builds  │
                              │  visual context │
                              │  over time      │
                              └────────────────┘
```

1. `start` opens the webcam and connects to Gemini Live API
2. Frames stream at ~1 FPS (JPEG, 1024px max) over WebSocket
3. Gemini watches silently, building visual context over time
4. `query` sends a text question — Gemini answers based on what it has seen
5. Session auto-stops after idle timeout (default 120s)

## Quick start

```bash
git clone https://github.com/hholen/eyes-for-claude.git
cd eyes-for-claude
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Set your [Google AI API key](https://aistudio.google.com/apikey):

```bash
export GOOGLE_API_KEY="your-key-here"
```

Or store it in the macOS Keychain:

```bash
security add-generic-password -s "GOOGLE_API_KEY" -a "$USER" -w "your-key-here"
```

## Usage

```bash
# Start streaming from default webcam
python gemini_eyes.py start

# Ask what Gemini sees
python gemini_eyes.py query "What do you see?"

# Check session status
python gemini_eyes.py status

# Pause/resume frame streaming (session stays alive)
python gemini_eyes.py pause
python gemini_eyes.py resume

# Stop the session
python gemini_eyes.py stop
```

### Options

```bash
python gemini_eyes.py start \
  --camera 0 \                    # Camera index or device name (default: 0)
  --system "You are watching..." \  # Custom system instruction
  --timeout 120 \                   # Idle timeout in seconds
  --resolution 1024 \               # Max frame dimension in pixels
  --preview                         # Live preview at http://localhost:7777
```

### Using an iPhone (Continuity Camera)

Built-in webcams often can't focus close enough for small text. If your iPhone is on the same Apple ID and nearby, it appears as a camera device with much better optics.

List available cameras:

```bash
ffmpeg -f avfoundation -list_devices true -i "" 2>&1 | grep video
```

Then start with the device index or name:

```bash
python gemini_eyes.py start --camera 1
```

The tool tries OpenCV first. If that fails (common with Continuity Camera), it falls back to `ffmpeg` with explicit AVFoundation settings for a stable connection.

### Live preview

Pass `--preview` to start an HTTP server at `http://localhost:7777` showing the live camera feed. Useful for checking focus and framing.

## Using with Claude Code

From a Claude Code session, start the camera and query it:

```bash
python gemini_eyes.py start --camera 1 --preview &
sleep 8
python gemini_eyes.py query "Describe the circuit board in front of the camera"
```

Add permission rules to `.claude/settings.local.json` so Claude doesn't prompt for each command:

```json
{
  "permissions": {
    "allow": [
      "Bash(python3 gemini_eyes.py:*)"
    ]
  }
}
```

## Requirements

- Python 3.10+
- macOS (uses AVFoundation for camera access)
- A [Google AI API key](https://aistudio.google.com/apikey) with Gemini access
- `ffmpeg` (optional, for iPhone/Continuity Camera support)

## Privacy

Webcam frames are streamed to Google's Gemini API for processing. When using the API with an API key, Google's terms generally state that inputs are not used for model training, but may be logged temporarily for abuse monitoring.

- A warning is displayed on every `start`
- Use `pause` to stop streaming without killing the session
- Ensure no sensitive information (cards, passwords, documents) is in frame

## Limitations

- macOS only (AVFoundation camera access)
- The Gemini Live API model (`gemini-3.1-flash-live-preview`) requires AUDIO response modality — text responses come via output transcription
- Built-in webcams often can't focus close enough for small text — use an iPhone via Continuity Camera for better results
- Continuity Camera can be flaky; the ffmpeg fallback helps but isn't perfect

## License

MIT

---

Built by [Henrik Holen](https://holenventures.substack.com). More tools and writing about building with AI at [Holen Ventures](https://holenventures.substack.com).
