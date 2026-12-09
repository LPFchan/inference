import asyncio
import base64
import io

import pytest
from PIL import Image

from grimoire import image_server as srv


def _png(width=30, height=20):
    buf = io.BytesIO()
    Image.new("RGB", (width, height), "red").save(buf, "PNG")
    return buf.getvalue()


def _data_url(raw):
    return "data:image/png;base64," + base64.b64encode(raw).decode()


def test_single_request_is_passed_verbatim_with_attachments_numbered():
    a, b = _png(), _png(40, 40)
    pictures, instruction = srv.read_conversation([
        {"role": "system", "content": "ignored"},
        {"role": "user", "content": [
            {"type": "text", "text": "Put the cat from the second picture  into the first."},
            {"type": "image_url", "image_url": {"url": _data_url(a)}},
            {"type": "image_url", "image_url": {"url": _data_url(b)}},
        ]},
    ])
    assert pictures == [a, b]
    assert instruction == "Put the cat from the second picture into the first."


def test_follow_up_turn_sees_earlier_output_as_a_picture():
    ref, out = _png(), _png(64, 36)
    pictures, instruction = srv.read_conversation([
        {"role": "user", "content": [{"type": "text", "text": "a red room"},
                                     {"type": "image_url", "image_url": {"url": _data_url(ref)}}]},
        {"role": "assistant", "content": f"![MiniMax-H3-Image]({_data_url(out)})"},
        {"role": "user", "content": "make it darker"},
    ])
    assert pictures == [ref, out]
    assert "User: a red room [attached <Picture 1>]" in instruction
    assert "Assistant: generated <Picture 2>" in instruction
    assert instruction.endswith("Current request: make it darker")


def test_only_the_newest_sixteen_pictures_are_kept_and_renumbered(monkeypatch):
    monkeypatch.setattr(srv, "MAX_PICTURES", 2)
    imgs = [_png(10 + i, 10) for i in range(3)]
    pictures, instruction = srv.read_conversation([
        {"role": "user", "content": [{"type": "text", "text": "one"},
                                     {"type": "image_url", "image_url": {"url": _data_url(imgs[0])}}]},
        {"role": "assistant", "content": f"![x]({_data_url(imgs[1])})"},
        {"role": "user", "content": [{"type": "text", "text": "two"},
                                     {"type": "image_url", "image_url": {"url": _data_url(imgs[2])}}]},
    ])
    assert pictures == imgs[1:]
    assert "User: one\n" in instruction
    assert "generated <Picture 1>" in instruction
    assert "two [attached <Picture 2>]" in instruction


def test_image_links_are_rejected_instead_of_dropped():
    with pytest.raises(srv.GenerationError, match="uploaded"):
        srv.read_conversation([{"role": "user", "content": [
            {"type": "text", "text": "make this darker"},
            {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}]}])


def test_parse_writer_answer_accepts_both_ratio_keys_and_stray_text():
    assert srv.parse_writer_answer('ok {"expanded_caption": " A. ", "aspect_ratio": "16:9"}') == ("A.", 16 / 9)
    assert srv.parse_writer_answer('{"expanded_caption": "B", "target_aspect_ratio": "3:2"}') == ("B", 1.5)
    with pytest.raises(srv.GenerationError):
        srv.parse_writer_answer("no json here")


def test_only_named_pictures_reach_h3_renumbered():
    caption, named = srv.select_pictures("Edit <Picture 3> in the style of <Picture 1>, not <Picture 9>. <Picture 3>.", 4)
    assert named == [3, 1]
    assert caption == "Edit <Picture 1> in the style of <Picture 2>, not <Picture 9>. <Picture 1>."


def test_raw_model_uses_the_caption_and_main_reference_shape(monkeypatch):
    seen = {}

    async def fake_upload(client, raw):
        return f"pic{len(raw)}"

    async def fake_render(client, workflow):
        seen["workflow"] = workflow
        return b"jpeg"

    async def no_writer(*args):
        raise AssertionError("the raw model must not call the writer")

    monkeypatch.setattr(srv, "upload_picture", fake_upload)
    monkeypatch.setattr(srv, "render", fake_render)
    monkeypatch.setattr(srv, "stream_writer", no_writer)

    async def emit(text):
        pass

    tall = _png(20, 40)
    messages = [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": _data_url(tall)}},
        {"type": "text", "text": "a fox in snow"},
    ]}]
    content = asyncio.run(srv.generate(srv.RAW_MODEL, messages, None, emit))
    assert content.startswith("![MiniMax-H3-Image](data:image/jpeg;base64,")
    cond = seen["workflow"]["4"]["inputs"]
    assert cond["prompt"] == "a fox in snow"
    assert (cond["width"], cond["height"]) == srv.output_size(0.5)
    assert cond["images.image_1"] == ["103", 0]
    assert seen["workflow"]["101"]["inputs"]["image"] == f"pic{len(tall)}"
