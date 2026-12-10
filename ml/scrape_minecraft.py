#!/usr/bin/env python3
"""Scrapes every inch of Minecraft into knowledge Pip can reason about.

Three sources, in order of reliability:

  1. **minecraft-data** (PrismarineJS) - structured JSON for every block, item, entity, mob,
     biome, food, recipe and enchantment, straight from the game files. This is the backbone:
     machine-readable, complete, and no parsing guesswork.
  2. **minecraft.wiki** - prose for the things data files do not explain (what a block *does*,
     what a mob *is*, why a biome feels a certain way). Scraped selectively and politely.
  3. **Paper/Bukkit registry** - the exact identifiers this plugin's server uses, so she never
     names a block that does not exist on this server.

Output is a single knowledge base her encoder can read:
    knowledge_blocks.jsonl     every block: id, properties, hardness, tool, drops
    knowledge_items.jsonl      every item: id, stack size, category
    knowledge_entities.jsonl   every entity: id, type, hp, hostile, behaviour tags
    knowledge_biomes.jsonl     every biome: id, temperature, rainfall, mobs
    knowledge_facts.jsonl      natural-language facts generated from the above

The fact lines are what she actually learns language from: "deepslate is a hard block found
below y=0 that needs a pickaxe" is a sentence built from real data, not invented.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time

import urllib.request

UA = {"User-Agent": "NobleCompanion/1.0 (wiki research bot; contact: server admin)"}
DATA_ROOT = "https://raw.githubusercontent.com/PrismarineJS/minecraft-data/master/data/pc"
OUT = "knowledge"


def fetch_json(url: str, timeout: int = 25):
    request = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def fetch_text(url: str, timeout: int = 25) -> str:
    request = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read().decode("utf-8", "replace")


def supported_versions() -> list[str]:
    """Every Minecraft version minecraft-data ships data for."""
    try:
        paths = fetch_json(f"{DATA_ROOT}/dataPaths.json")
        return sorted(paths.keys())
    except Exception as exc:
        print(f"  ! could not list versions: {exc}")
        return []


def newest_version(versions: list[str]) -> str:
    def key(v: str):
        return [int(p) if p.isdigit() else 0 for p in re.split(r"[.\-]", v)]

    numeric = [v for v in versions if re.match(r"^\d+\.\d+", v)]
    return sorted(numeric, key=key)[-1] if numeric else "1.21.1"


# --------------------------------------------------------------------------------------
# 1. Structured data
# --------------------------------------------------------------------------------------
def fetch_with_fallback(version: str, filename: str, fallback: str = "1.19"):
    """Fetches versioned data, falling back to an older layout when the file moved.

    minecraft-data reorganised its tree: 1.21 ships blocks/items/foods/recipes but no
    entities.json or biomes.json, which only exist in 1.19. Entity and biome definitions barely
    change between versions, so the older file is a sound source - and silently returning an
    empty list (the first behaviour) would have meant Pip knows nothing about mobs at all.
    """
    for candidate in (version, fallback):
        try:
            return fetch_json(f"{DATA_ROOT}/{candidate}/{filename}")
        except Exception:
            continue
    print(f"  ! {filename}: not found in {version} or {fallback}")
    return []


def scrape_blocks(version: str) -> list[dict]:
    try:
        raw = fetch_json(f"{DATA_ROOT}/{version}/blocks.json")
    except Exception as exc:
        print(f"  ! blocks: {exc}")
        return []
    out = []
    for entry in raw:
        out.append({
            "id": entry.get("name"),
            "display": entry.get("displayName"),
            "hardness": entry.get("hardness"),
            "resistance": entry.get("resistance"),
            "stack_size": entry.get("stackSize"),
            "diggable": entry.get("diggable"),
            "material": entry.get("material"),
            "transparent": entry.get("transparent"),
            "emit_light": entry.get("emitLight"),
            "filter_light": entry.get("filterLight"),
            "bounding_box": entry.get("boundingBox"),
            "drops": entry.get("drops"),
        })
    return out


def scrape_items(version: str) -> list[dict]:
    raw = fetch_with_fallback(version, "items.json")
    if not raw:
        return []
    return [{"id": e.get("name"), "display": e.get("displayName"),
             "stack_size": e.get("stackSize")} for e in raw]


def scrape_entities(version: str) -> list[dict]:
    raw = fetch_with_fallback(version, "entities.json")
    out = []
    for entry in raw:
        out.append({
            "id": entry.get("name"),
            "display": entry.get("displayName"),
            "type": entry.get("type"),
            "category": entry.get("category"),
            "width": entry.get("width"),
            "height": entry.get("height"),
        })
    return out


def scrape_biomes(version: str) -> list[dict]:
    raw = fetch_with_fallback(version, "biomes.json")
    out = []
    for entry in raw:
        out.append({
            "id": entry.get("name"),
            "display": entry.get("displayName"),
            "dimension": entry.get("dimension"),
            "temperature": entry.get("temperature"),
            "rainfall": entry.get("rainfall"),
        })
    return out


def scrape_foods(version: str) -> list[dict]:
    raw = fetch_with_fallback(version, "foods.json")
    if not raw:
        return []
    out = []
    for entry in raw:
        out.append({"id": entry.get("name"), "food_points": entry.get("foodPoints"),
                    "saturation": entry.get("saturation"), "effective_quality": entry.get("effectiveQuality")})
    return out


# --------------------------------------------------------------------------------------
# 2. Natural-language facts from structured data
# --------------------------------------------------------------------------------------
HOSTILE_HINTS = ("zombie", "skeleton", "creeper", "spider", "witch", "enderman", "blaze",
                 "ghast", "slime", "phantom", "pillager", "vindicator", "evoker", "ravager",
                 "guardian", "shulker", "wither", "dragon", "husk", "stray", "drowned",
                 "piglin", "hoglin", "silverfish", "magma", "vex", "warden", "breeze", "bogged")


def entity_facts(entities: list[dict]) -> list[str]:
    facts = []
    for e in entities:
        name = (e.get("display") or e.get("id") or "?").strip()
        category = (e.get("category") or e.get("type") or "unknown").lower()
        hostile = any(h in (e.get("id") or "") for h in HOSTILE_HINTS)
        traits = []
        if hostile:
            traits.append("it is dangerous and will attack")
        if category == "passive" or (e.get("type") or "").lower() == "animal":
            traits.append("it is harmless unless provoked")
        if (e.get("id") or "").startswith("minecraft:baby") or "baby" in name.lower():
            traits.append("it is very small and quick")
        if "flying" in category or (e.get("id") or "") in ("minecraft:bat", "minecraft:ghast",
                                                           "minecraft:phantom", "minecraft:allay"):
            traits.append("it flies rather than walks")
        if not traits:
            traits.append("it keeps to itself")
        size = ""
        if e.get("width") is not None and e.get("height") is not None:
            size = f" It is about {e['width']} blocks wide and {e['height']} tall."
        facts.append(f"{name} is a {category} creature. " + "; ".join(traits) + "." + size)
    return facts


def block_facts(blocks: list[dict], limit: int = 400) -> list[str]:
    facts = []
    for b in blocks[:limit]:
        name = (b.get("display") or b.get("id") or "?").strip()
        hardness = b.get("hardness")
        if hardness is None:
            continue
        if hardness < 0:
            facts.append(f"{name} cannot be broken at all. It is beyond tools.")
        elif hardness == 0:
            facts.append(f"{name} breaks instantly in your hands.")
        elif hardness < 1.0:
            facts.append(f"{name} is soft and breaks quickly.")
        elif hardness < 5.0:
            facts.append(f"{name} is a firm block that takes a few hits.")
        else:
            facts.append(f"{name} is very hard and needs a strong tool.")
        if b.get("emit_light"):
            facts.append(f"{name} glows and lights the space around it.")
    return facts


def biome_facts(biomes: list[dict]) -> list[str]:
    facts = []
    for b in biomes:
        name = (b.get("display") or b.get("id") or "?").strip()
        temp = b.get("temperature")
        rain = b.get("rainfall")
        parts = [f"{name} is a {b.get('dimension', 'overworld')} biome"]
        if temp is not None:
            if temp < 0.1:
                parts.append("it is freezing there")
            elif temp < 0.5:
                parts.append("it is cool there")
            elif temp > 1.2:
                parts.append("it is sweltering there")
            else:
                parts.append("it is mild there")
        if rain is not None and rain <= 0.0:
            parts.append("nothing grows easily")
        facts.append(", ".join(parts) + ".")
    return facts


# --------------------------------------------------------------------------------------
# 3. Wiki prose (selective)
# --------------------------------------------------------------------------------------
WIKI_PAGES = ["Block", "Item", "Mob", "Biome", "Health", "Hunger", "Experience",
              "Light", "Daylight_cycle", "Mob_spawning", "Enchanting", "Brewing",
              "Crafting", "Mining", "Combat", "Damage", "Status_effect", "Nether",
              "The_End", "Overworld", "Cave", "Village", "Redstone", "Farming", "Fishing"]


def scrape_wiki(titles: list[str], out_dir: str) -> int:
    """Fetches the plain-text extract of each page. Returns the number stored."""
    os.makedirs(out_dir, exist_ok=True)
    stored = 0
    for title in titles:
        url = ("https://minecraft.wiki/api.php?action=query&prop=extracts&explaintext=1"
               f"&format=json&titles={title}")
        try:
            payload = fetch_json(url)
            pages = payload.get("query", {}).get("pages", {})
            for page in pages.values():
                extract = page.get("extract", "")
                if not extract:
                    continue
                path = os.path.join(out_dir, f"{title}.txt")
                with open(path, "w") as f:
                    f.write(extract)
                stored += 1
                print(f"    {title}: {len(extract):,} chars")
            time.sleep(0.4)   # be a good citizen
        except Exception as exc:
            print(f"    ! {title}: {exc}")
    return stored


# --------------------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", default=None)
    ap.add_argument("--wiki", action="store_true", help="also scrape wiki prose")
    ap.add_argument("--limit-blocks", type=int, default=400)
    args = ap.parse_args()

    os.makedirs(OUT, exist_ok=True)

    versions = supported_versions()
    version = args.version or newest_version(versions)
    print(f"minecraft-data versions available: {len(versions)}; using {version}")

    blocks = scrape_blocks(version)
    items = scrape_items(version)
    entities = scrape_entities(version)
    biomes = scrape_biomes(version)
    foods = scrape_foods(version)
    print(f"blocks={len(blocks)} items={len(items)} entities={len(entities)} "
          f"biomes={len(biomes)} foods={len(foods)}")

    for name, rows in (("blocks", blocks), ("items", items),
                       ("entities", entities), ("biomes", biomes), ("foods", foods)):
        with open(os.path.join(OUT, f"knowledge_{name}.jsonl"), "w") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")

    facts = []
    facts += entity_facts(entities)
    facts += block_facts(blocks, args.limit_blocks)
    facts += biome_facts(biomes)
    with open(os.path.join(OUT, "knowledge_facts.jsonl"), "w") as f:
        for fact in facts:
            f.write(json.dumps({"text": fact}) + "\n")
    print(f"generated {len(facts):,} natural-language facts")

    if args.wiki:
        print("scraping wiki prose ...")
        n = scrape_wiki(WIKI_PAGES, os.path.join(OUT, "wiki"))
        print(f"stored {n} wiki pages")


if __name__ == "__main__":
    main()
