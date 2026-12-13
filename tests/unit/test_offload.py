"""Blocking image, video and history work runs in worker threads.

Each saved image is encoded once with its metadata, inputs are sent as their
original bytes with the MIME type of the detected format, returned videos are
decoded and written atomically, and history writes are serialised.
"""

import asyncio
import base64
import io
import json
import os
import stat
import threading
from pathlib import Path
from typing import Any, Dict, List
from unittest.mock import AsyncMock, Mock, patch

import pytest
from google.genai import types
from PIL import Image

from pixelforge_mcp.utils import api_client as api_client_module
from pixelforge_mcp.utils.api_client import (
    BACKEND_GEMINI_API,
    JPEG_QUALITY,
    ImagenAPIClient,
    detected_image_mime_type,
    write_atomically,
)
from pixelforge_mcp.utils.history import GenerationHistory


def _encoded(fmt: str, size: tuple[int, int] = (16, 12), color: str = "red") -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color=color).save(buf, format=fmt)
    return buf.getvalue()


def _image_response(img_bytes: bytes) -> Mock:
    part = Mock()
    part.inline_data = Mock(data=img_bytes)
    candidate = Mock()
    candidate.content.parts = [part]
    candidate.finish_reason = types.FinishReason.STOP
    response = Mock(candidates=[candidate])
    response.prompt_feedback = None
    return response


def _client_returning(response: Any) -> tuple[ImagenAPIClient, Mock]:
    sdk = Mock()
    sdk.aio.models.generate_content = AsyncMock(return_value=response)
    client = ImagenAPIClient(api_key="test-key")
    client._genai_client = sdk
    return client, sdk


class _SaveSpy:
    """Records every Image.save call and the thread it ran on."""

    def __init__(self) -> None:
        self.calls: List[Dict[str, Any]] = []
        self._original = Image.Image.save

    def __call__(self, image: Image.Image, fp: Any, *args: Any, **kwargs: Any) -> Any:
        self.calls.append({"thread": threading.get_ident(), "kwargs": kwargs})
        return self._original(image, fp, *args, **kwargs)


@pytest.fixture
def save_spy() -> Any:
    spy = _SaveSpy()
    with patch.object(Image.Image, "save", autospec=True, side_effect=spy):
        yield spy


# ------------------------------------------------------------------
# Saving: one encode with metadata, atomic, quality 95
# ------------------------------------------------------------------


class TestSaveWithMetadata:
    META = {
        "prompt": "a red fox",
        "model": "gemini-nano-banana-2.1",
        "aspect_ratio": "1:1",
        "temperature": None,
    }

    def test_png_metadata_in_text_chunks(self, tmp_path: Path, save_spy: Any) -> None:
        out = tmp_path / "a.png"
        img = Image.new("RGB", (8, 8), "blue")
        ImagenAPIClient._save_image(img, out, "png", self.META)

        assert len(save_spy.calls) == 1
        with Image.open(out) as saved:
            assert saved.format == "PNG"
            text = dict(saved.info)
        assert text["pixelforge:prompt"] == "a red fox"
        assert text["pixelforge:model"] == "gemini-nano-banana-2.1"
        assert text["pixelforge:aspect_ratio"] == "1:1"
        assert "pixelforge:temperature" not in text

    @pytest.mark.parametrize("fmt,pil", [("jpeg", "JPEG"), ("webp", "WEBP")])
    def test_jpeg_and_webp_carry_exif(
        self, tmp_path: Path, save_spy: Any, fmt: str, pil: str
    ) -> None:
        out = tmp_path / f"a.{fmt}"
        ImagenAPIClient._save_image(Image.new("RGB", (8, 8)), out, fmt, self.META)

        assert len(save_spy.calls) == 1
        with Image.open(out) as saved:
            assert saved.format == pil
            exif = saved.getexif()
        assert exif[270] == "a red fox"
        assert exif[305] == "PixelForge MCP (gemini-nano-banana-2.1)"

    def test_jpeg_keeps_quality_95(self, tmp_path: Path, save_spy: Any) -> None:
        out = tmp_path / "a.jpg"
        ImagenAPIClient._save_image(Image.new("RGB", (8, 8)), out, "jpeg", self.META)
        assert JPEG_QUALITY == 95
        assert save_spy.calls[0]["kwargs"]["quality"] == 95

    def test_no_metadata_without_metadata(self, tmp_path: Path) -> None:
        out = tmp_path / "a.png"
        ImagenAPIClient._save_image(Image.new("RGB", (8, 8)), out, "png")
        with Image.open(out) as saved:
            assert not any(k.startswith("pixelforge:") for k in saved.info)

    def test_palette_image_saves_as_jpeg(self, tmp_path: Path) -> None:
        out = tmp_path / "p.jpg"
        img = Image.new("RGB", (8, 8), "red").convert("P")
        ImagenAPIClient._save_image(img, out, "jpeg")
        with Image.open(out) as saved:
            assert saved.format == "JPEG"

    def test_failed_save_leaves_no_file(self, tmp_path: Path) -> None:
        out = tmp_path / "broken.png"
        img = Mock(spec=Image.Image)
        img.mode = "RGB"
        img.save.side_effect = OSError("disk full")
        with pytest.raises(OSError):
            ImagenAPIClient._save_image(img, out, "png")
        assert list(tmp_path.iterdir()) == []

    def test_write_atomically_replaces_existing_file(self, tmp_path: Path) -> None:
        out = tmp_path / "x.bin"
        out.write_bytes(b"old")
        write_atomically(out, lambda fh: fh.write(b"new"))
        assert out.read_bytes() == b"new"
        assert [p.name for p in tmp_path.iterdir()] == ["x.bin"]

    def test_saved_file_mode_matches_plain_write(self, tmp_path: Path) -> None:
        old_umask = os.umask(0o022)
        try:
            plain = tmp_path / "plain.png"
            plain.write_bytes(b"x")
            image_out = tmp_path / "a.png"
            ImagenAPIClient._save_image(Image.new("RGB", (4, 4)), image_out, "png")
            video_out = tmp_path / "v.mp4"
            write_atomically(video_out, lambda fh: fh.write(b"video"))
        finally:
            os.umask(old_umask)
        plain_mode = stat.S_IMODE(plain.stat().st_mode)
        assert stat.S_IMODE(image_out.stat().st_mode) == plain_mode
        assert stat.S_IMODE(video_out.stat().st_mode) == plain_mode

    def test_overwrite_keeps_existing_file_mode(self, tmp_path: Path) -> None:
        out = tmp_path / "x.bin"
        out.write_bytes(b"old")
        os.chmod(out, 0o640)
        write_atomically(out, lambda fh: fh.write(b"new"))
        assert stat.S_IMODE(out.stat().st_mode) == 0o640

    def test_long_output_name_saves(self, tmp_path: Path) -> None:
        """A temporary name does not grow with the output name."""
        out = tmp_path / ("a" * 246 + ".png")
        ImagenAPIClient._save_image(Image.new("RGB", (4, 4)), out, "png")
        assert [p.name for p in tmp_path.iterdir()] == [out.name]


@pytest.mark.asyncio
async def test_generate_encodes_once_off_the_loop(
    tmp_path: Path, save_spy: Any
) -> None:
    """generate saves one file with its metadata in a worker thread."""
    client, _ = _client_returning(_image_response(_encoded("PNG")))
    out = tmp_path / "gen.jpg"
    loop_thread = threading.get_ident()
    save_spy.calls.clear()

    result = await client.generate(
        prompt="a lighthouse", output_path=out, output_format="jpeg"
    )

    assert result.success is True
    assert len(save_spy.calls) == 1
    assert save_spy.calls[0]["thread"] != loop_thread
    assert save_spy.calls[0]["kwargs"]["quality"] == 95
    with Image.open(out) as saved:
        assert saved.format == "JPEG"
        assert saved.getexif()[270] == "a lighthouse"


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["edit", "upscale", "advanced_edit"])
async def test_image_tools_save_off_the_loop(
    tmp_path: Path, save_spy: Any, method: str
) -> None:
    src = tmp_path / "src.png"
    src.write_bytes(_encoded("PNG", size=(512, 512)))
    client, _ = _client_returning(_image_response(_encoded("PNG")))
    out = tmp_path / "out.png"
    loop_thread = threading.get_ident()
    save_spy.calls.clear()

    if method == "edit":
        result = await client.edit("brighter", src, out)
    elif method == "upscale":
        result = await client.upscale(src, out)
    else:
        result = await client.advanced_edit(src, "a hat", "inpaint_insertion", out)

    assert result.success is True, result.error
    assert len(save_spy.calls) == 1
    assert save_spy.calls[0]["thread"] != loop_thread


# ------------------------------------------------------------------
# Inputs: original bytes, MIME type from the detected format
# ------------------------------------------------------------------


class TestInputParts:
    def test_detected_mime_type_ignores_the_suffix(self) -> None:
        assert detected_image_mime_type(_encoded("JPEG"))[0] == "image/jpeg"
        assert detected_image_mime_type(_encoded("WEBP"))[0] == "image/webp"
        assert detected_image_mime_type(_encoded("PNG"))[0] == "image/png"
        assert detected_image_mime_type(_encoded("PNG", size=(7, 3)))[1] == (7, 3)

    def test_load_image_part_sends_original_bytes(self, tmp_path: Path) -> None:
        path = tmp_path / "really_a_jpeg.png"
        data = _encoded("JPEG", size=(20, 10))
        path.write_bytes(data)

        part, size = ImagenAPIClient._load_image_part(path)

        assert isinstance(part, types.Part)
        assert part.inline_data is not None
        assert part.inline_data.mime_type == "image/jpeg"
        assert part.inline_data.data == data
        assert size == (20, 10)

    @pytest.mark.asyncio
    async def test_reference_images_are_parts_with_detected_mime(
        self, tmp_path: Path
    ) -> None:
        ref = tmp_path / "ref.png"
        ref.write_bytes(_encoded("WEBP"))
        client, sdk = _client_returning(_image_response(_encoded("PNG")))

        await client.generate(
            prompt="same style",
            output_path=tmp_path / "out.png",
            reference_images=[str(ref)],
        )

        contents = sdk.aio.models.generate_content.call_args.kwargs["contents"]
        assert isinstance(contents[0], types.Part)
        assert contents[0].inline_data.mime_type == "image/webp"
        assert contents[-1] == "same style"

    @pytest.mark.asyncio
    async def test_analysis_images_are_parts(self, tmp_path: Path) -> None:
        img = tmp_path / "photo.webp"
        img.write_bytes(_encoded("JPEG"))
        sdk = Mock()
        part = Mock(text="a photo")
        candidate = Mock()
        candidate.content.parts = [part]
        response = Mock(candidates=[candidate], prompt_feedback=None)
        sdk.aio.models.generate_content = AsyncMock(return_value=response)
        client = ImagenAPIClient(api_key="test-key")
        client._genai_client = sdk

        result = await client.analyze(img)

        assert result.success is True
        contents = sdk.aio.models.generate_content.call_args.kwargs["contents"]
        assert contents[0].inline_data.mime_type == "image/jpeg"

    def test_image_content_block_uses_detected_mime(self, tmp_path: Path) -> None:
        path = tmp_path / "frame.jpg"
        data = _encoded("PNG")
        path.write_bytes(data)

        block = ImagenAPIClient._image_content_block(path)

        assert block["mime_type"] == "image/png"
        assert base64.b64decode(block["data"]) == data

    @pytest.mark.asyncio
    async def test_evaluate_image_encodes_off_the_loop(self, tmp_path: Path) -> None:
        img = tmp_path / "shot.png"
        img.write_bytes(_encoded("JPEG"))
        threads: List[int] = []
        original = ImagenAPIClient._image_content_block

        def spy(path: Path) -> Dict[str, Any]:
            threads.append(threading.get_ident())
            return original(path)

        sdk = Mock()
        sdk.aio.decisions.create = AsyncMock(
            return_value=Mock(prompt_feedback=None, answers={})
        )
        client = ImagenAPIClient(api_key="test-key", backend=BACKEND_GEMINI_API)
        client._genai_client = sdk

        with patch.object(ImagenAPIClient, "_image_content_block", staticmethod(spy)):
            result = await client.evaluate_image(
                image_paths=[img], questions={"q": {"type": "noul"}}
            )

        assert result.success is True
        assert threads and threading.get_ident() not in threads
        block = sdk.aio.decisions.create.call_args.kwargs["input"][0]
        assert block["mime_type"] == "image/jpeg"


# ------------------------------------------------------------------
# Videos: decoded and written in a worker thread, atomically
# ------------------------------------------------------------------


def _video_interaction(mp4: bytes) -> Mock:
    vid = Mock()
    vid.type = "video"
    vid.data = base64.b64encode(mp4).decode("ascii")
    vid.uri = None
    interaction = Mock(status="completed", errors=None, steps=None)
    interaction.output_video = vid
    return interaction


def _video_client(interaction: Any) -> ImagenAPIClient:
    sdk = Mock()
    sdk.aio.interactions.create = AsyncMock(return_value=interaction)
    client = ImagenAPIClient(api_key="test-key", backend=BACKEND_GEMINI_API)
    client._video_client = sdk
    return client


class TestVideoWrite:
    MP4 = b"\x00\x00\x00\x18ftypmp42" + b"\x01" * 256

    @pytest.mark.asyncio
    async def test_video_is_decoded_and_written_in_a_thread(
        self, tmp_path: Path
    ) -> None:
        threads: List[int] = []
        original = ImagenAPIClient._extract_interaction_video

        def spy(interaction: Any) -> Any:
            threads.append(threading.get_ident())
            return original(interaction)

        client = _video_client(_video_interaction(self.MP4))
        out = tmp_path / "clip.mp4"
        with patch.object(
            ImagenAPIClient, "_extract_interaction_video", staticmethod(spy)
        ):
            result = await client.generate_video(prompt="waves", output_path=out)

        assert result.success is True
        assert out.read_bytes() == self.MP4
        assert result.data["size_bytes"] == len(self.MP4)
        assert threads and threading.get_ident() not in threads
        assert [p.name for p in tmp_path.iterdir()] == ["clip.mp4"]

    @pytest.mark.asyncio
    async def test_failed_write_leaves_no_partial_file(self, tmp_path: Path) -> None:
        client = _video_client(_video_interaction(self.MP4))
        out = tmp_path / "clip.mp4"

        with patch.object(
            api_client_module.os, "replace", side_effect=OSError("disk full")
        ):
            result = await client.generate_video(prompt="waves", output_path=out)

        assert result.success is False
        assert list(tmp_path.iterdir()) == []

    @pytest.mark.asyncio
    async def test_edit_video_reads_source_in_a_thread(self, tmp_path: Path) -> None:
        src = tmp_path / "in.mp4"
        src.write_bytes(self.MP4)
        threads: List[int] = []
        original = ImagenAPIClient._video_content_block

        def spy(path: Path) -> Dict[str, Any]:
            threads.append(threading.get_ident())
            return original(path)

        client = _video_client(_video_interaction(self.MP4))
        out = tmp_path / "edited.mp4"
        with patch.object(ImagenAPIClient, "_video_content_block", staticmethod(spy)):
            result = await client.edit_video(
                video_path=src, prompt="slow down", output_path=out
            )

        assert result.success is True
        assert out.read_bytes() == self.MP4
        assert threads and threading.get_ident() not in threads


# ------------------------------------------------------------------
# History: concurrent writers
# ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_concurrent_history_writes_keep_every_entry(tmp_path: Path) -> None:
    history = GenerationHistory(tmp_path)

    await asyncio.gather(
        *(
            asyncio.to_thread(
                history.log, tool="generate_image", params={"i": i}, success=True
            )
            for i in range(20)
        )
    )

    assert history.count() == 20
    on_disk = json.loads((tmp_path / ".pixelforge_history.json").read_text())
    assert sorted(e["params"]["i"] for e in on_disk) == list(range(20))


@pytest.mark.asyncio
async def test_hard_mask_pixel_check_runs_off_the_event_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """advanced_edit(mask_mode='hard') runs pixel validation in a worker thread."""
    from pixelforge_mcp import server as server_module
    from pixelforge_mcp.utils.validation import validate_hard_mask_pair

    base = tmp_path / "base.png"
    mask = tmp_path / "mask.png"
    Image.new("RGB", (600, 600), (100, 100, 100)).save(base, "PNG")
    Image.new("L", (600, 600), 0).save(mask, "PNG")  # all black -> rejected

    threads: List[int] = []

    def spy(base_path: str, mask_path: str) -> None:
        threads.append(threading.get_ident())
        validate_hard_mask_pair(base_path, mask_path)

    monkeypatch.setattr(server_module, "validate_hard_mask_pair", spy)
    mock_client = Mock()
    mock_client.advanced_edit = AsyncMock(side_effect=AssertionError("billed"))
    monkeypatch.setattr(server_module, "get_api_client", lambda: mock_client)

    result = await server_module.advanced_edit(
        image_path=str(base),
        prompt="swap mug",
        edit_mode="inpaint_insertion",
        mask_path=str(mask),
        mask_mode="hard",
    )

    assert threads and threading.get_ident() not in threads
    assert getattr(result, "is_error", False) is True
    assert "editable white pixels" in (result.structured_content or {}).get(
        "message", ""
    )
    mock_client.advanced_edit.assert_not_called()


@pytest.mark.asyncio
async def test_hard_mask_claims_output_path_before_decoding_pixels(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An existing output_filename fails before validate_hard_mask_pair decodes."""
    from pixelforge_mcp import config as config_module
    from pixelforge_mcp import server as server_module
    from pixelforge_mcp.config import Config, StorageConfig

    out_dir = tmp_path / "out"
    out_dir.mkdir()
    (out_dir / "taken.png").write_bytes(b"original")
    monkeypatch.setattr(
        config_module,
        "_config",
        Config(storage=StorageConfig(output_dir=out_dir)),
    )

    base = tmp_path / "base.png"
    mask = tmp_path / "mask.png"
    Image.new("RGB", (600, 600), (100, 100, 100)).save(base, "PNG")
    Image.new("L", (600, 600), 255).save(mask, "PNG")

    decode_spy = Mock(side_effect=AssertionError("decoded before path claim"))
    monkeypatch.setattr(server_module, "validate_hard_mask_pair", decode_spy)

    result = await server_module.advanced_edit(
        image_path=str(base),
        prompt="swap mug",
        edit_mode="inpaint_insertion",
        mask_path=str(mask),
        mask_mode="hard",
        output_filename="taken.png",
    )

    assert getattr(result, "is_error", False) is True
    assert "already exists" in (result.structured_content or {}).get("message", "")
    decode_spy.assert_not_called()


@pytest.mark.asyncio
async def test_save_multi_images_runs_off_the_event_loop(tmp_path: Path) -> None:
    """_save_multi_images runs path collision checks and PNG encoding off-loop."""
    threads: List[int] = []
    original = ImagenAPIClient._save_multi_images_sync

    def spy(*args: Any, **kwargs: Any) -> List[str]:
        threads.append(threading.get_ident())
        return original(*args, **kwargs)

    # Pre-existing extra path forces fallback unique-name collision handling.
    (tmp_path / "scene_layer_1.png").write_bytes(b"existing")
    imgs = [
        Image.new("RGB", (8, 8), "red"),
        Image.new("RGBA", (8, 8), (0, 255, 0, 128)),
    ]

    with patch.object(
        ImagenAPIClient,
        "_save_multi_images_sync",
        classmethod(lambda cls, *a, **kw: spy(*a, **kw)),
    ):
        saved = await ImagenAPIClient._save_multi_images(
            imgs,
            [tmp_path / "scene_layer_0.png"],
            suffix_prefix="_layer_",
            model="gemini-nano-banana-3",
            index_key="layer",
        )

    assert threads and threading.get_ident() not in threads
    assert len(saved) == 2
    assert Path(saved[0]).name == "scene_layer_0.png"
    assert Path(saved[1]).name != "scene_layer_1.png"
    assert (tmp_path / "scene_layer_1.png").read_bytes() == b"existing"
