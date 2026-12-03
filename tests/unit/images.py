"""Small real image files for tests that pass input paths to validation.

Input images are checked by content, so an empty file with a .png name is
rejected. These helpers write a tiny valid image instead.
"""

from pathlib import Path

from PIL import Image


def write_image(path: Path | str, fmt: str = "PNG", size: int = 4) -> Path:
    """Write a tiny solid-colour image in ``fmt`` to ``path`` and return it."""
    target = Path(path)
    Image.new("RGB", (size, size), (200, 40, 40)).save(target, format=fmt)
    return target
