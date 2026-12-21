import numpy as np
import pytest
from PIL import Image

from edgewatch.crops import context_crop, full_frame, tile
from edgewatch.schemas import Box


def _frame():
    f = np.full((480, 640, 3), 100, np.uint8)
    f[200:260, 300:360] = (0, 0, 255)  # BGR red
    return f


def test_crop_size_and_centre():
    img = context_crop(_frame(), Box(x=300, y=200, w=60, h=60), 1.5, 512)
    assert img.size == (512, 512) and img.mode == "RGB"
    assert img.getpixel((256, 256)) == (255, 0, 0)  # BGR -> RGB


def test_crop_at_frame_edge_pads():
    img = context_crop(_frame(), Box(x=0, y=0, w=40, h=40), 1.5, 512)
    assert img.size == (512, 512)
    assert img.getpixel((5, 5)) == (0, 0, 0)  # overhang is black
    assert img.getpixel((400, 400)) == (100, 100, 100)  # frame content


def test_full_frame_longest_side():
    img = full_frame(_frame(), 320)
    assert img.size == (320, 240) and img.mode == "RGB"


def test_tile_counts():
    one = Image.new("RGB", (512, 512), (9, 9, 9))
    assert tile([one], 512) is one
    imgs = [Image.new("RGB", (512, 512), (200, 200, 200)) for _ in range(3)]
    out = tile(imgs, 512)
    assert out.size == (512, 512)
    assert out.getpixel((500, 500)) == (0, 0, 0)  # 4th cell black
    assert out.getpixel((500, 10)) == (200, 200, 200)  # 2nd cell content


def test_tile_rejects_five():
    with pytest.raises(ValueError):
        tile([Image.new("RGB", (8, 8))] * 5, 512)
