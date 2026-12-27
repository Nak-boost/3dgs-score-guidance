"""Font lookup for figures with Simplified Chinese captions."""

import os
from functools import lru_cache
from pathlib import Path

from PIL import ImageFont


@lru_cache(None)
def font(size, bold=False):
    candidates = [
        os.environ.get("CJK_FONT"),
        "C:/Windows/Fonts/msyh" + ("bd" if bold else "") + ".ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-"
        + ("Bold" if bold else "Regular")
        + ".ttc",
        "/System/Library/Fonts/PingFang.ttc",
    ]
    for path in candidates:
        if path and Path(path).is_file():
            return ImageFont.truetype(path, size)
    raise FileNotFoundError("Set CJK_FONT to a Chinese TrueType or OpenType font file.")
