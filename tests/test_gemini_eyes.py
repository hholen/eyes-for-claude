"""Tests for Gemini Eyes."""

import os
import numpy as np
import pytest


def test_get_api_key_from_env(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "test-key-123")
    from gemini_eyes import get_api_key
    assert get_api_key() == "test-key-123"


def test_get_api_key_missing_exits(monkeypatch):
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    # Mock subprocess to also fail (no keychain entry)
    import subprocess
    original_run = subprocess.run

    def mock_run(*args, **kwargs):
        raise subprocess.CalledProcessError(1, "security")

    monkeypatch.setattr(subprocess, "run", mock_run)
    from gemini_eyes import get_api_key
    with pytest.raises(SystemExit):
        get_api_key()


def test_resize_frame_large_image():
    """A 1920x1080 frame should be resized to fit within 384px."""
    from gemini_eyes import resize_frame
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    jpeg_bytes = resize_frame(frame, max_dim=384)
    assert isinstance(jpeg_bytes, bytes)
    assert len(jpeg_bytes) > 0
    # Decode to verify dimensions
    import cv2
    arr = np.frombuffer(jpeg_bytes, dtype=np.uint8)
    decoded = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    h, w = decoded.shape[:2]
    assert max(h, w) <= 384


def test_resize_frame_small_image():
    """A 320x240 frame should not be resized."""
    from gemini_eyes import resize_frame
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    jpeg_bytes = resize_frame(frame, max_dim=384)
    import cv2
    arr = np.frombuffer(jpeg_bytes, dtype=np.uint8)
    decoded = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    h, w = decoded.shape[:2]
    assert h == 240
    assert w == 320
