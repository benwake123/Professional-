"""Brand configuration (config/brand.yaml) and brand assets (logo, font)."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from hh.config import BRAND_FILE, PROJECT_ROOT, Settings
from hh.models import BrandAsset
from hh.storage import Storage


class Colors(BaseModel):
    primary: str = "#0B1F3A"
    secondary: str = "#F2B705"
    text: str = "#FFFFFF"
    muted: str = "#B8C2D0"


class Jerseys(BaseModel):
    ours: list[str] = []          # hex colours of OUR jerseys, e.g. ["#102247"]
    opponent: list[str] = []      # hex colours of opponents (add each opponent's shirt colour)
    tolerance: float = 60.0       # max RGB distance for a pixel to count
    min_visible: float = 0.4      # fraction of sampled frames that must show our jersey


class BrandConfig(BaseModel):
    team_name: str = "Houston Hammers"
    handle: str = ""
    sport: str = ""
    tone: str = "energetic, proud, fan-friendly"
    colors: Colors = Colors()
    jerseys: Jerseys = Jerseys()
    logo_file: str = ""
    font_file: str = ""
    default_hashtags: list[str] = ["#HoustonHammers"]
    template_hashtags: dict[str, list[str]] = Field(default_factory=dict)
    caption_templates: dict[str, str] = Field(default_factory=dict)


def load_brand(path: Path | None = None) -> BrandConfig:
    path = path or BRAND_FILE
    if path.exists():
        return BrandConfig.model_validate(yaml.safe_load(path.read_text()) or {})
    return BrandConfig()


@dataclass
class BrandKit:
    config: BrandConfig
    font_path: Path | None = None
    logo_path: Path | None = None
    cache: dict = field(default_factory=dict)


def _fetch(s: Session, storage: Storage, kind: str, wanted: str, cache_dir: Path, exts: tuple[str, ...]) -> Path | None:
    rows = list(s.scalars(select(BrandAsset).where(BrandAsset.kind == kind)))
    rows = [r for r in rows if r.name.lower().endswith(exts)]
    if wanted:
        rows = [r for r in rows if r.name == wanted]
    if not rows:
        return None
    row = rows[0]
    dest = cache_dir / f"{row.drive_file_id}_{row.revision[:8]}{Path(row.name).suffix.lower()}"
    if not dest.exists():
        storage.fetch(row.storage_key, dest)
    return dest


def load_kit(s: Session, storage: Storage, st: Settings, config: BrandConfig | None = None) -> BrandKit:
    config = config or load_brand()
    data = Path(st.data_dir)
    cache = (data if data.is_absolute() else PROJECT_ROOT / data) / "cache" / "brand"
    return BrandKit(
        config=config,
        font_path=_fetch(s, storage, "Fonts", config.font_file, cache, (".ttf", ".otf")),
        logo_path=_fetch(s, storage, "Logos", config.logo_file, cache, (".png", ".jpg", ".jpeg", ".webp")),
    )
