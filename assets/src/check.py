"""Check README media, palette, scale and section links before publishing."""

import re
import xml.etree.ElementTree as ET
from pathlib import Path

from PIL import Image

root = Path(__file__).resolve().parents[2]
md = (root / "README.md").read_text(encoding="utf8")
refs = re.findall(r"!\[([^\]]*)\]\(([^)]+)\)", md)
for tag in re.findall(r"<img\b[^>]*>", md):
    attr = dict(re.findall(r'(\w+)="([^"]*)"', tag))
    refs.append((attr["alt"], attr["src"]))
for src in re.findall(r'srcset="([^"]+)"', md):
    refs.append(("Alternative theme", src))
for alt, src in refs:
    assert alt.strip() and (root / src).is_file(), src
    assert (root / src).stat().st_size < 300000, src
    if src.endswith(".svg"):
        assert ET.parse(root / src).getroot().get("shape-rendering") == "crispEdges"
anchors = set(re.findall(r'<a id="([^"]+)"', md))
assert len(anchors) == 8
assert set(re.findall(r'href="#([^"]+)"', md)) == anchors | {"level-select"}
palette = {"5C94FC", "C84C0C", "8B5A2B", "FCBC3C", "00A800", "101018", "FFFFFF"}
for name in ("blocks", "mascot", "enemies", "icons", "day", "night", "social", "continue"):
    base, large = [root / f"assets/gpt/{name}-{n}x.png" for n in (1, 4)]
    for file in (base, large):
        assert file.stat().st_size < 300000
    small = Image.open(base).convert("RGBA")
    colors = small.getcolors(32)
    assert colors
    pixels = set()
    for _, rgba in colors:
        assert isinstance(rgba, tuple) and len(rgba) == 4
        pixels.add(bytes(rgba))
    assert {pixel[3] for pixel in pixels} == {0, 255}
    assert {pixel[:3].hex().upper() for pixel in pixels if pixel[3]} <= palette
    scaled = Image.open(large).convert("RGBA")
    assert scaled.size == (small.width * 4, small.height * 4)
    assert small.resize(scaled.size, Image.Resampling.NEAREST).tobytes() == scaled.tobytes()
assert Image.open(root / "assets/ui/social.png").size == (1280, 640)
print(f"{len(refs)} image references, 8 anchors and 8 scale pairs verified")
