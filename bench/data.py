"""Comics, panels and the per-comic shuffle."""
from __future__ import annotations

import base64
import json
import os
import random
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "xkcd"
PANEL_URLS = ROOT / "data" / "panel_urls.json"

# Bump only together with a note in README: every model must see the same shuffle.
SHUFFLE_SEED = "comics-v2"


@dataclass(frozen=True)
class Comic:
    comic_id: str          # folder name, e.g. "736-Cemetery.jpg"
    number: int            # xkcd number
    panels: tuple[Path, ...]  # panel files in the true (reading) order

    @property
    def n(self) -> int:
        return len(self.panels)


def load_comics(data_dir: Path = DATA_DIR) -> list[Comic]:
    comics = []
    for name in sorted(os.listdir(data_dir), key=lambda s: int(s.split("-", 1)[0])):
        folder = data_dir / name
        files = [f for f in os.listdir(folder) if f.startswith("panel_")]
        files.sort(key=lambda f: int(f.split(".")[0].removeprefix("panel_")))
        comics.append(Comic(name, int(name.split("-", 1)[0]), tuple(folder / f for f in files)))
    return comics


def shown_order(comic_id: str, n: int, seed: str = SHUFFLE_SEED) -> list[int]:
    """Uniformly random permutation, fixed per comic.

    shown[i] is the true index of the panel shown at position i. The old code
    reseeded the global RNG with 42 before every comic, so all comics with the
    same panel count got the same permutation (every 2-panel comic was shown
    reversed), which rewarded or punished position bias instead of understanding.
    """
    order = list(range(n))
    random.Random(f"{seed}:{comic_id}").shuffle(order)
    return order


def image_data_uri(path: Path) -> str:
    return "data:image/jpeg;base64," + base64.b64encode(path.read_bytes()).decode()


def load_panel_urls() -> dict[str, list[str]]:
    """comic_id -> public URLs of its panels in true order (for batch mode)."""
    if not PANEL_URLS.exists():
        raise FileNotFoundError(
            f"{PANEL_URLS} is missing: batch mode needs public image URLs, run publish_panels.py"
        )
    return json.loads(PANEL_URLS.read_text(encoding="utf-8"))
