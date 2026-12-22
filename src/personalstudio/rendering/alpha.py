"""Bounded transparent PNG sequence. Validate each decoded image before archiving."""

import hashlib
import json
import zipfile
from pathlib import Path

from PIL import Image

from .compiler import Display, check


def main():
    p = Display.model_validate_json(Path("display.json").read_bytes())
    rows = []
    for i in range(len(p.frames)):
        path = Path(f"frames/{i}.png")
        with Image.open(path, formats=["PNG"]) as im:
            check(im.size == (p.resolution.width, p.resolution.height), "PNG size")
            rgba = im.convert("RGBA")
            alpha = rgba.getchannel("A")
            hist = alpha.histogram()
            rows.append(
                dict(
                    sha256=hashlib.sha256(rgba.tobytes()).hexdigest(),
                    clear=hist[0],
                    mixed=sum(hist[1:255]),
                    bounds=alpha.getbbox(),
                )
            )
    if p.mode == "overlay":
        check(any(r["clear"] and r["bounds"] for r in rows), "No visible transparency")
        with zipfile.ZipFile("overlay.zip", "x") as arc:
            for i in range(len(rows)):
                arc.write(f"frames/{i}.png", f"{p.span.start + i:06}.png")
    Path("quality.json").write_text(json.dumps(dict(frames=rows)))


if __name__ == "__main__":
    main()
