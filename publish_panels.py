#!/usr/bin/env python
"""Stage the panels for public hosting (Batch API needs public image URLs).

Every panel is copied as p/<sha256 prefix>.jpg: the name says nothing about the comic or
the panel position, so a URL cannot leak the answer. data/panel_urls.json maps each comic to
its panel URLs in the true order; it never reaches the model.

The staged folder is pushed as the orphan branch `panels` of this repository, so the images
are served from raw.githubusercontent.com and the main branch history stays small:

  python publish_panels.py --out ../panels-staging
  cd ../panels-staging && git init -b panels && git add -A && git commit -m "panels v1"
  git push https://github.com/KindYAK/vllm-comics-benchmark.git panels
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

from bench.data import PANEL_URLS, load_comics

BASE = "https://raw.githubusercontent.com/KindYAK/vllm-comics-benchmark/panels/p"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="staging folder for the panels branch")
    ap.add_argument("--base-url", default=BASE)
    args = ap.parse_args()

    out = Path(args.out) / "p"
    out.mkdir(parents=True, exist_ok=True)
    urls, dup_comics, files = {}, [], 0
    for comic in load_comics():
        names = []
        for path in comic.panels:
            data = path.read_bytes()
            name = hashlib.sha256(data).hexdigest()[:20] + ".jpg"
            dest = out / name
            if not dest.exists():
                shutil.copyfile(path, dest)
                files += 1
            names.append(name)
        if len(set(names)) < len(names):
            dup_comics.append(comic.comic_id)
        urls[comic.comic_id] = [f"{args.base_url}/{n}" for n in names]
    (Path(args.out) / "README.md").write_text(
        "Panels of the LLM Comics Benchmark (xkcd by Randall Munroe, CC BY-NC 2.5, https://xkcd.com/license.html).\n"
        "Names are content hashes; see data/panel_urls.json on the main branch.\n", encoding="utf-8")
    PANEL_URLS.write_text(json.dumps(urls, indent=0), encoding="utf-8")
    print(f"{files} files staged in {out}; {len(urls)} comics in {PANEL_URLS}")
    if dup_comics:
        print(f"{len(dup_comics)} comics contain identical panels (their order is ambiguous): {dup_comics[:10]}")


if __name__ == "__main__":
    main()
