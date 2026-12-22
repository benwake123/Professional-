"""Static graphics and Reel overlays with Pillow (no AI)."""
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

from hh.render.brand import BrandKit

FEED_SIZE = (1080, 1350)   # 4:5 portrait feed image
REEL_SIZE = (1080, 1920)


def _font(kit: BrandKit, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    if kit.font_path:
        try:
            return ImageFont.truetype(str(kit.font_path), size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)  # scalable built-in font (Pillow >= 10.1)


def _wrap(draw: ImageDraw.ImageDraw, text: str, font, max_w: int) -> list[str]:
    lines: list[str] = []
    for para in text.split("\n"):
        cur = ""
        for word in para.split():
            trial = f"{cur} {word}".strip()
            if draw.textlength(trial, font=font) <= max_w or not cur:
                cur = trial
            else:
                lines.append(cur)
                cur = word
        lines.append(cur)
    return lines


def _fit_block(draw, text, kit, start_size, max_w, max_lines, min_size=28):
    size = start_size
    while True:
        f = _font(kit, size)
        lines = _wrap(draw, text, f, max_w)
        if (len(lines) <= max_lines and all(draw.textlength(l, font=f) <= max_w for l in lines)) or size <= min_size:
            return f, lines[:max_lines]
        size -= 4


def _paste_logo(img: Image.Image, kit: BrandKit, box: tuple[int, int, int, int]) -> bool:
    if not kit.logo_path:
        return False
    try:
        logo = Image.open(kit.logo_path).convert("RGBA")
    except OSError:
        return False
    logo.thumbnail((box[2] - box[0], box[3] - box[1]))
    img.alpha_composite(logo, (box[0], box[1]))
    return True


def _gradient(size, top, bottom) -> Image.Image:
    w, h = size
    base = Image.new("RGB", size, top)
    px = ImageDraw.Draw(base)
    for y in range(h):
        k = y / (h - 1)
        px.line([(0, y), (w, y)], fill=tuple(int(top[i] + (bottom[i] - top[i]) * k) for i in range(3)))
    return base


def hex_rgb(h: str) -> tuple[int, int, int]:
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))  # type: ignore[return-value]


def render_card(kit: BrandKit, *, kicker: str, headline: str, subhead: str = "", lines: list[str] | None = None,
                footer: str = "", background: Path | None = None, badge: str = "", out: Path) -> Path:
    """One flexible branded card used by every static template."""
    c = kit.config.colors
    primary, secondary, text, muted = hex_rgb(c.primary), hex_rgb(c.secondary), hex_rgb(c.text), hex_rgb(c.muted)
    W, H = FEED_SIZE
    if background:
        img = ImageOps.fit(Image.open(background).convert("RGB"), FEED_SIZE)
        shade = Image.new("RGBA", FEED_SIZE, primary + (0,))
        sd = ImageDraw.Draw(shade)
        for y in range(H):  # darker towards the bottom for legible text
            sd.line([(0, y), (W, y)], fill=primary + (int(60 + 170 * y / H),))
        img = Image.alpha_composite(img.convert("RGBA"), shade).convert("RGB")
    else:
        img = _gradient(FEED_SIZE, primary, tuple(int(v * 0.55) for v in primary))
    img = img.convert("RGBA")
    d = ImageDraw.Draw(img)
    pad = 80
    d.rectangle([0, 0, W, 16], fill=secondary)
    if not _paste_logo(img, kit, (pad, 60, pad + 220, 220)):
        d.text((pad, 80), kit.config.team_name.upper(), font=_font(kit, 40), fill=secondary)
    y = 330
    d.text((pad, y), kicker.upper(), font=_font(kit, 46), fill=secondary)
    y += 90
    f, ls = _fit_block(d, headline.upper(), kit, 120, W - 2 * pad, 4)
    for l in ls:
        d.text((pad, y), l, font=f, fill=text)
        y += int(f.size * 1.12)
    if subhead:
        y += 20
        f2, ls2 = _fit_block(d, subhead, kit, 52, W - 2 * pad, 3)
        for l in ls2:
            d.text((pad, y), l, font=f2, fill=muted)
            y += int(f2.size * 1.25)
    for line in lines or []:
        y += 14
        f3, ls3 = _fit_block(d, line, kit, 44, W - 2 * pad, 2)
        for l in ls3:
            d.text((pad, y), l, font=f3, fill=text)
            y += int(f3.size * 1.25)
    if badge:
        bf = _font(kit, 34)
        tw = d.textlength(badge, font=bf)
        d.rounded_rectangle([W - pad - tw - 40, 70, W - pad, 130], radius=14, fill=secondary)
        d.text((W - pad - tw - 20, 80), badge, font=bf, fill=primary)
    d.rectangle([0, H - 110, W, H], fill=secondary)
    d.text((pad, H - 85), footer or kit.config.handle or kit.config.team_name, font=_font(kit, 38), fill=primary)
    out.parent.mkdir(parents=True, exist_ok=True)
    img.convert("RGB").save(out, "JPEG", quality=92, optimize=True)
    return out


def render_reel_overlay(kit: BrandKit, *, headline: str = "", sponsor_text: str = "", out: Path) -> Path:
    """Transparent 1080x1920 PNG composited over every Reel frame: logo, lower-third, sponsor bug."""
    c = kit.config.colors
    secondary, primary, text = hex_rgb(c.secondary), hex_rgb(c.primary), hex_rgb(c.text)
    img = Image.new("RGBA", REEL_SIZE, (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    if not _paste_logo(img, kit, (50, 70, 290, 230)):
        d.rounded_rectangle([50, 70, 50 + 12 + int(d.textlength(kit.config.team_name.upper(), font=_font(kit, 40))) + 28, 140],
                            radius=12, fill=primary + (200,))
        d.text((76, 84), kit.config.team_name.upper(), font=_font(kit, 40), fill=secondary)
    if headline:
        # Keep clear of Instagram UI zones (bottom ~20% is covered by caption/buttons)
        y0 = 1920 - 560
        d.rectangle([0, y0, 1080, y0 + 150], fill=primary + (215,))
        d.rectangle([0, y0, 14, y0 + 150], fill=secondary)
        f, ls = _fit_block(d, headline.upper(), kit, 64, 960, 2, 34)
        ty = y0 + (150 - int(f.size * 1.1) * len(ls)) // 2
        for l in ls:
            d.text((50, ty), l, font=f, fill=text)
            ty += int(f.size * 1.1)
    if sponsor_text:
        sf = _font(kit, 32)
        tw = d.textlength(sponsor_text, font=sf)
        d.rounded_rectangle([1030 - tw - 40, 270, 1030, 330], radius=12, fill=(0, 0, 0, 170))
        d.text((1030 - tw - 20, 280), sponsor_text, font=sf, fill=text)
    out.parent.mkdir(parents=True, exist_ok=True)
    img.save(out, "PNG")
    return out
