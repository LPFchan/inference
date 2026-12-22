"""Smoke tests against a live Grimoire gateway: image input on the served multimodal model.

They need a running gateway and are skipped when it is unreachable.

    python -m pytest tests/test_e2e_smoke.py -v
    SKIP_E2E=1 python -m pytest tests/          # skip them
    GRIMOIRE_VISION_SMOKE_MODEL=...             # try another model
"""

import base64
import json
import os
import re
import struct
import time
import unittest
import zlib

import httpx

SKIP_E2E = os.environ.get("SKIP_E2E", "0") == "1"
BASE_URL = os.environ.get("GRIMOIRE_SMOKE_URL", "http://localhost:9001")
API_KEY = os.environ.get("GRIMOIRE_API_KEY", "")
VISION_SMOKE_MODEL = os.environ.get(
    "GRIMOIRE_VISION_SMOKE_MODEL", "DeepSeek-V4.1-Flash-1214"
)


class E2ESmokeTestCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if SKIP_E2E:
            raise unittest.SkipTest("SKIP_E2E is set")
        try:
            r = httpx.get(f"{BASE_URL}/health", timeout=5.0)
            if r.status_code != 200:
                raise unittest.SkipTest(f"Gateway not healthy at {BASE_URL}")
        except Exception as e:
            raise unittest.SkipTest(f"Gateway unreachable at {BASE_URL}: {e}")

    @classmethod
    def _headers(cls):
        return {"Authorization": f"Bearer {API_KEY}"} if API_KEY else {}

    @classmethod
    def _chat(
        cls,
        model: str,
        messages: list[dict],
        conversation_id: str | None = None,
        max_tokens: int = 16,
        temperature: float | None = None,
        chat_template_kwargs: dict | None = None,
    ):
        """Send a chat completion request and return the parsed response + timings."""
        payload = {
            "model": model,
            "messages": messages,
            "stream": True,
            "stream_options": {"include_usage": True},
            "max_tokens": max_tokens,
        }
        if conversation_id:
            payload["conversation_id"] = conversation_id
        if temperature is not None:
            payload["temperature"] = temperature
        if chat_template_kwargs is not None:
            payload["chat_template_kwargs"] = chat_template_kwargs

        headers = cls._headers()

        t0 = time.monotonic()
        first_byte_at = None
        last_chunk_at = None
        chunks = []
        error_message = None

        with httpx.stream(
            "POST",
            f"{BASE_URL}/v1/chat/completions",
            json=payload,
            headers=headers,
            timeout=120.0,
        ) as response:
            if response.status_code == 409:
                # The gateway declined to place the model (a preset lock or full
                # GPUs), so this machine cannot run the smoke right now.
                response.read()
                raise unittest.SkipTest(f"Gateway refused to load {model}: {response.text}")
            response.raise_for_status()
            for line in response.iter_lines():
                if not line or not line.startswith("data: "):
                    continue
                data = line[6:]
                if data == "[DONE]":
                    break
                if first_byte_at is None:
                    first_byte_at = time.monotonic()
                try:
                    frame = json.loads(data)
                except json.JSONDecodeError:
                    continue
                error = frame.get("error") if isinstance(frame, dict) else None
                if isinstance(error, dict) and isinstance(error.get("message"), str) and error["message"]:
                    error_message = error["message"]
                chunks.append(frame)
                last_chunk_at = time.monotonic()

        total_time = last_chunk_at - t0 if last_chunk_at else time.monotonic() - t0
        ttft = first_byte_at - t0 if first_byte_at else total_time
        decode_time = total_time - ttft

        # Extract assistant text and usage
        text_parts = []
        reasoning_parts = []
        usage = {"completion_tokens": 0}
        for frame in chunks:
            if isinstance(frame, dict):
                choices = frame.get("choices") or [{}]
                delta = choices[0].get("delta", {})
                if delta.get("content"):
                    text_parts.append(delta["content"])
                if delta.get("reasoning_content"):
                    reasoning_parts.append(delta["reasoning_content"])
                if frame.get("usage"):
                    usage = frame["usage"]

        assistant_text = "".join(text_parts) or "".join(reasoning_parts)
        completion_tokens = usage.get("completion_tokens", 0)
        decode_tps = completion_tokens / decode_time if decode_time > 0 else 0

        return {
            "text": assistant_text,
            "completion_tokens": completion_tokens,
            "ttft_ms": ttft * 1000,
            "decode_time_ms": decode_time * 1000,
            "total_time_ms": total_time * 1000,
            "decode_tps": decode_tps,
            "status_code": response.status_code,
            "error": error_message,
        }

class VisionSmokeTests(E2ESmokeTestCase):
    """Image-input smoke for the served multimodal model."""

    @classmethod
    def setUpClass(cls):
        if SKIP_E2E:
            raise unittest.SkipTest("SKIP_E2E is set")
        try:
            response = httpx.get(f"{BASE_URL}/health", timeout=5.0)
            if response.status_code != 200:
                raise unittest.SkipTest(f"Gateway not healthy at {BASE_URL}")
        except Exception as exc:
            raise unittest.SkipTest(f"Gateway unreachable at {BASE_URL}: {exc}")

    @classmethod
    def _swatch_png_data_url(cls, red: int, green: int, blue: int) -> str:
        # Use a bordered 448x448 swatch instead of an edge-to-edge solid 32x32
        # fill: DeepSeek-V4.1-Flash-1214 deterministically misidentifies
        # uniform zero-contrast solid-color images without a contrasting frame
        # (unlike 1017), while identifying bordered swatches and split-color
        # images reliably.
        width = height = 448
        border = width // 8
        white = b"\xff" * (border * 3)
        middle = b"\0" + white + bytes((red, green, blue)) * (width - 2 * border) + white
        margin = (b"\0" + b"\xff" * (width * 3)) * border
        rows = margin + middle * (height - 2 * border) + margin
        return cls._png_data_url(width, height, rows)

    @staticmethod
    def _png_data_url(width: int, height: int, rows: bytes) -> str:
        def chunk(kind: bytes, data: bytes) -> bytes:
            body = kind + data
            return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body))

        png = (
            b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(rows))
            + chunk(b"IEND", b"")
        )
        return "data:image/png;base64," + base64.b64encode(png).decode()

    def _assert_image_colors(self, colors: list[tuple[int, int, int, str]]):
        content = [
            {
                "type": "image_url",
                "image_url": {"url": self._swatch_png_data_url(red, green, blue)},
            }
            for red, green, blue, _ in colors
        ]
        content.append({
            "type": "text",
            "text": "Give the color at the center of each image in upload order. Use one English color name per image.",
        })
        result = self._chat(
            VISION_SMOKE_MODEL,
            [{"role": "user", "content": content}],
            max_tokens=128,
            temperature=0,
            chat_template_kwargs={"enable_thinking": False},
        )

        self.assertEqual(result["status_code"], 200)
        answer = result["text"].lower()
        self.assertEqual(re.findall(r"[a-z]+", answer), [c[3] for c in colors], answer)

    def test_image_chat_completion(self):
        models = httpx.get(
            f"{BASE_URL}/v1/models",
            headers=self._headers(),
            timeout=30.0,
        )
        models.raise_for_status()
        metadata = next(
            (entry for entry in models.json()["data"] if entry["id"] == VISION_SMOKE_MODEL),
            None,
        )
        self.assertIsNotNone(metadata, f"{VISION_SMOKE_MODEL} is not advertised")
        self.assertEqual(metadata["input_modalities"], ["text", "image"])

        self._assert_image_colors([(255, 0, 0, "red")])

    def test_different_images_after_the_same_text_prefix(self):
        # Keep the same prompt IDs and image dimensions. Only the pixels change.
        prefix = (
            "Ignore the archive contents. Focus on the image after the archive.\n"
            + "".join(f"Line {i:04d} was archived.\n" for i in range(760))
            + "End archive.\n"
        )
        blue, yellow = bytes((0, 0, 255)), bytes((255, 255, 0))
        for left, right, expected in [(blue, yellow, ["blue", "yellow"]), (yellow, blue, ["yellow", "blue"])]:
            rows = (b"\0" + left * 224 + right * 224) * 448
            content = [
                {"type": "text", "text": prefix},
                {"type": "image_url", "image_url": {"url": self._png_data_url(448, 448, rows)}},
                {"type": "text", "text": "Name the two colors from left to right. Give just two English color names separated by one space."},
            ]
            result = self._chat(
                VISION_SMOKE_MODEL,
                [{"role": "user", "content": content}],
                max_tokens=100,
                temperature=0,
                chat_template_kwargs={"enable_thinking": False},
            )
            self.assertEqual(result["status_code"], 200)
            self.assertEqual(re.findall(r"[a-z]+", result["text"].lower()), expected, result["text"])

    def test_more_than_four_images(self):
        self._assert_image_colors(
            [
                (255, 0, 0, "red"),
                (0, 255, 0, "green"),
                (0, 0, 255, "blue"),
                (255, 255, 0, "yellow"),
                (255, 0, 255, "magenta"),
            ]
        )


if __name__ == "__main__":
    unittest.main()
