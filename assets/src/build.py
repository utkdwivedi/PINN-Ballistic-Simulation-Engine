"""Run with Python 3.10+ and Pillow. No network access required."""

import argparse
import ast
import datetime
import json
from collections import defaultdict
from html import escape
from itertools import groupby
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

SRC = Path(__file__).resolve().parent
ROOT = SRC.parents[1]
OUT = SRC.parent / "ui"
OUT.mkdir(exist_ok=True)
FONT = ImageFont.truetype(str(SRC / "PressStart2P-Regular.ttf"), 8)
INK, GOLD, GREEN, SKY, RED, WHITE = "#101018", "#FCBC3C", "#00A800", "#5C94FC", "#C84C0C", "#FFFFFF"


def paths(im, color=None):
    """Merge identical horizontal runs vertically, then group rectangles by fill."""
    active: dict[tuple[int, int, str], int] = {}
    groups = defaultdict(list)
    for y in range(im.height + 1):
        row = {}
        x = 0
        if y < im.height:
            for pixel, run in groupby(im.getpixel((i, y)) for i in range(im.width)):
                width = sum(1 for _ in run)
                if pixel and (color or pixel[3]):
                    key = (x, width, color or "#" + bytes(pixel[:3]).hex().upper())
                    row[key] = active.pop(key, y)
                x += width
        for (left, width, fill), top in active.items():
            groups[fill].append(f"M{left} {top}h{width}v{y - top}h-{width}Z")
        active = row
    return "".join(f'<path fill="{c}" d="{"".join(d)}"/>' for c, d in groups.items())


def place(body, x, y, scale=1):
    return f'<g transform="translate({x} {y}) scale({scale})">{body}</g>'


def label(text, x, y, color=WHITE, scale=1):
    im = Image.new("1", (8 * len(text), 8))
    ImageDraw.Draw(im).text((0, 0), text, font=FONT, fill=1)
    return place(paths(im, color), x, y, scale)


def rect(x, y, w, h, c):
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}"/>'


def save(name, w, h, title, body, width=960):
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{width * h / w:g}" '
        f'viewBox="0 0 {w} {h}" role="img" shape-rendering="crispEdges">'
        f"<title>{title}</title>{body}</svg>\n"
    )
    (OUT / (name + ".svg")).write_text(svg, encoding="utf8")


def art(name, step=1):
    im = Image.open(SRC.parent / "gpt" / (name + "-1x.png")).convert("RGBA")
    return im.resize((im.width // step, im.height // step), Image.Resampling.NEAREST)


def tile(name, n, size=16):
    im = art(name)
    x, y = n * size % im.width, n * size // im.width * size
    return paths(im.crop((x, y, x + size, y + size)))


def hero(mode):
    im = art(mode, 4)
    night = mode == "night"
    body = rect(0, 0, 400, 100, INK if night else SKY)
    body += """<style>
    @keyframes drift{to{transform:translateX(400px)}}
    @keyframes hop{50%{transform:translateY(-4px)}}
    @keyframes spin{0%,24.99%{opacity:1}25%,100%{opacity:0}}
    @media(prefers-reduced-motion:no-preference){
    .far{animation:drift 64s linear infinite}.near{animation:drift 32s linear infinite}
    .block{animation:hop 1.6s steps(4) infinite}.coin{animation:spin .8s linear infinite}}
    </style>"""
    boxes = [(17, 8, 68, 20), (51, 28, 78, 36)] if night else [(6, 3, 62, 20), (61, 21, 93, 33)]
    for box, speed in zip(boxes, ["far", "near"]):
        cloud = paths(im.crop(box))
        im.paste((0, 0, 0, 0), box)
        body += (
            f'<g class="{speed}">'
            + "".join(place(cloud, box[0] + i, box[1]) for i in (-400, 0))
            + "</g>"
        )
    body += paths(im)
    body += rect(89, 21, 222, 49, INK) + rect(91, 23, 218, 45, GOLD) + rect(93, 25, 214, 41, INK)
    body += label("PINN BALLISTIC", 116, 32, GOLD, 1.5) + label(
        "SIMULATION ENGINE", 115, 50, WHITE, 1.25
    )
    body += place(tile("mascot", 6, 32), 261, 69, 0.5)
    body += '<g class="block">' + place(tile("blocks", 8), 318, 60) + "</g>"
    for i in range(4):
        body += (
            f'<g class="coin" opacity="{int(i == 0)}" style="animation-delay:{-i * 0.2:g}s">'
            + place(tile("blocks", i), 318, 37)
            + "</g>"
        )
    save("hero-" + mode, 400, 100, "PINN Ballistic Simulation Engine", body)


def hud(stars):
    tests = sum(
        isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name.startswith("test_")
        for file in (ROOT / "tests").rglob("test_*.py")
        for n in ast.walk(ast.parse(file.read_bytes()))
    )
    materials = sum(
        not key.startswith("_") for key in json.loads((ROOT / "materials_config.json").read_text())
    )
    date = datetime.datetime.now(datetime.timezone.utc).date().isoformat()
    cells = [
        ("SCORE", f"{tests} TESTS"),
        ("COINS", f"{stars} STARS" if stars != 1 else "1 STAR"),
        ("WORLD", f"{materials} MATERIALS"),
        ("TIME", date),
    ]
    body = rect(0, 0, 400, 32, INK)
    for i, (name, value) in enumerate(cells):
        x = i * 100 + 50
        body += label(name, x - 4 * len(name), 5, GOLD) + label(value, x - 4 * len(value), 18)
    save("hud", 400, 32, " / ".join(v for _, v in cells), body)


def build():
    social = rect(0, 0, 320, 160, SKY) + paths(art("social", 4))
    social += rect(8, 39, 136, 80, INK) + rect(10, 41, 132, 76, GOLD) + rect(12, 43, 128, 72, INK)
    for i, text in enumerate(["PINN", "BALLISTIC", "SIMULATION", "ENGINE"]):
        social += label(text, 76 - 6 * len(text), 49 + 16 * i, GOLD if i == 0 else WHITE, 1.5)
    save("social", 320, 160, "PINN Ballistic Simulation Engine", social, 1280)
    for mode in ("day", "night"):
        hero(mode)
    strip = place(tile("blocks", 6), 0, -8) + place(
        paths(art("day", 4).crop((0, 86, 16, 100))), 0, 8
    )
    save(
        "divider",
        400,
        16,
        "Brick and ground",
        '<defs><pattern id="p" width="16" height="16" patternUnits="userSpaceOnUse">'
        + strip
        + "</pattern></defs>"
        + rect(0, 0, 400, 16, "url(#p)"),
    )
    levels = [
        "Overview",
        "Quick start",
        "Usage",
        "Architecture",
        "Physics",
        "Testing",
        "Evidence status",
        "Contribute",
    ]
    for num, name, icon in zip(
        ["11", "12", "13", "21", "22", "31", "32", "41"], levels, [6, 0, 9, 2, 1, 4, 11, 7]
    ):
        key = "-".join(num)
        boss = num == "32"
        title = "WORLD " + key + " · " + name.upper()
        sprite = tile("icons", icon, 32)
        save("icon-" + key, 32, 32, name, sprite, 64)
        body = rect(0, 0, 400, 28, INK) + rect(0, 25, 400, 3, RED if boss else SKY)
        body += place(sprite, 5, 2, 0.625) + label(title, 32, 8, GOLD, 1.25)
        if boss:
            body += rect(340, 4, 52, 17, GOLD) + label("BOSS", 350, 9, INK)
        else:
            body += place(tile("blocks", 0), 376, 4)
        save("level-" + key, 400, 28, title, body)
    for name, text in zip(
        ["python", "torch", "license", "tests", "ruff", "mypy"],
        ["PYTHON 3.10+", "PYTORCH 2+", "MIT", "CI TESTS", "RUFF", "MYPY"],
    ):
        w = len(text) * 8 + 16
        save(
            name,
            w,
            18,
            text,
            rect(0, 0, w, 18, INK) + rect(0, 15, w, 3, SKY) + label(text, 8, 4, GOLD),
            w * 1.25,
        )
    for i in range(4):
        body = rect(0, 0, 152, 22, INK) + place(tile("enemies", i, 24), 1, 1, 0.8)
        body += label("OPEN", 24, 7, GOLD)
        body += "".join(rect(63 + 8 * j, 6, 6, 10, RED) for j in range(10))
        save(f"hp-{i + 1}", 152, 22, "Open limitation", body, 228)
    body = rect(0, 0, 400, 84, SKY) + place(paths(art("continue", 4)), 2, 9)
    body += label("GAME OVER", 211, 22, INK, 2) + place(tile("blocks", 4), 210, 45, 1.5)
    body += label("STAR THE REPO", 239, 52, INK, 1.25)
    save("footer", 400, 84, "Game over · Continue? Star the repo", body)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--grid", type=Path, help="Export a single transparent pixel grid PNG to assets/ui"
    )
    parser.add_argument("--stars", type=int, help="Refresh HUD with a live repository star count")
    parser.add_argument("--hud-only", action="store_true")
    args = parser.parse_args()
    if args.grid:
        grid = Image.open(args.grid).convert("RGBA")
        if any(alpha not in (0, 255) for _, alpha in grid.getchannel("A").getcolors()):
            parser.error("Use a hard-edged grid with binary alpha")
        save(
            args.grid.stem, grid.width, grid.height, escape(args.grid.stem), paths(grid), grid.width
        )
        raise SystemExit
    if args.hud_only and args.stars is None:
        parser.error("--hud-only requires --stars")
    if not args.hud_only:
        build()
    if args.stars is not None:
        hud(args.stars)
