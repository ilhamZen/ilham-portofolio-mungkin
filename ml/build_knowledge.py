#!/usr/bin/env python3
"""Builds Pip's Minecraft knowledge base from the official wiki's own data tables.

Source: the wiki's "Java Edition data values" pages, which are the tables the wiki itself uses to
keep IDs consistent - [Entities](https://minecraft.wiki/w/Java_Edition_data_values/Entities),
[Effects](https://minecraft.wiki/w/Java_Edition_data_values/Effects), and
[Structures](https://minecraft.wiki/w/Java_Edition_data_values/Structures). Scraped once, cached to
`knowledge_raw.json`, because a build must not depend on the wiki being up.

Each entry becomes two facts:

    "Creeper — hostile mob, explodes when it reaches you. It destroys blocks and can ruin a build."

    Q: What is a Creeper?  A: A hostile mob that explodes on contact.

The *description* half is the part a language model cannot infer from an ID list, so it is written
from the game's behaviour rather than scraped prose. That is the honest split: IDs and names come
from the wiki, behaviour comes from the game, and no sentence is invented about something that is
not in the wiki's table.
"""

from __future__ import annotations

import json
import re
import urllib.parse
import urllib.request

API = "https://minecraft.wiki/api.php"
RAW = "knowledge_raw.json"


def fetch(page: str) -> str:
    params = {"action": "parse", "page": page, "prop": "wikitext", "format": "json",
              "formatversion": "2"}
    url = API + "?" + urllib.parse.urlencode(params)
    request = urllib.request.Request(url, headers={"User-Agent": "PipKnowledge/1.0 (local)"})
    with urllib.request.urlopen(request, timeout=40) as response:
        return json.load(response)["parse"]["wikitext"]


def parse_table(wikitext: str) -> list[tuple[str, str]]:
    """Returns (display name, id) for every row that has both."""
    rows = []
    for block in re.split(r"\n\|-\s*\n", wikitext):
        if "{{code|" not in block:
            continue
        ident = re.search(r"\{\{code\|([^}|]+)", block)
        if not ident:
            continue
        link = re.search(r"\[\[([^\]|]+)(?:\|([^\]]+))?\]\]", block)
        env = re.search(r"\{\{(?:EnvLink|EntityLink|EffectLink)\|([^}|]+)(?:\|([^}|]+))?\}\}", block)
        name = None
        if env:
            name = (env.group(2) or env.group(1)).strip()
        elif link:
            name = (link.group(2) or link.group(1)).strip()
        if not name or name.startswith("File:"):
            continue
        rows.append((name, ident.group(1).strip()))
    return rows


# --------------------------------------------------------------------------------------
# Behaviour. One line each, from the game as it actually plays.
# --------------------------------------------------------------------------------------
# Keyed by the display name the wiki table uses, lowercased. The first version keyed by id and
# silently matched nothing for two-word mobs ("Cave Spider" vs cave_spider), which would have
# shipped a knowledge base missing the dragon.
MOB_BEHAVIOUR: dict[str, tuple[str, str]] = {
    "allay": ("passive", "flies to items you give it and brings matching items back"),
    "armadillo": ("passive", "rolls up when scared and drops scutes used to craft wolf armour"),
    "armor stand": ("utility", "a poseable stand for displaying armour"),
    "arrow": ("projectile", "fired from bows and crossbows and sticks into blocks"),
    "axolotl": ("passive", "swims, hunts fish, and helps you fight underwater"),
    "bat": ("passive", "flutters at night in caves and drops nothing"),
    "bee": ("neutral", "pollinates crops and is provoked when its nest is disturbed"),
    "blaze": ("hostile", "shoots fireballs from Nether fortresses and drops blaze rods"),
    "bogged": ("hostile", "a skeleton that fires poison-tipped arrows"),
    "breeze": ("hostile", "launches wind charges that knock you back and trigger traps"),
    "camel": ("passive", "a two-seat mount that can dash and step over blocks"),
    "cat": ("passive", "scares creepers and phantoms away and can be tamed"),
    "cave spider": ("hostile", "small and fast, and its bites poison you"),
    "chicken": ("passive", "drops feathers and chicken and lays eggs"),
    "cod": ("passive", "a small fish that swims in schools"),
    "cow": ("passive", "drops leather and beef and gives milk"),
    "creeper": ("hostile", "sneaks up and explodes, destroying blocks"),
    "dolphin": ("passive", "swims fast, gives Dolphin's Grace when you swim beside it"),
    "drowned": ("hostile", "a drowned zombie that swims and can throw tridents"),
    "elder guardian": ("hostile", "guards ocean monuments and mines you with fatigue"),
    "ender dragon": ("boss", "the End boss, circles the central island and heals from crystals"),
    "enderman": ("neutral", "teleports, and attacks if you look straight at its face"),
    "endermite": ("hostile", "a tiny pest that spawns out of ender pearls"),
    "evoker": ("hostile", "a woodland mansion raider that summons vexes and fangs"),
    "fox": ("passive", "sleeps by day, hunts by night, and can be bred"),
    "frog": ("passive", "eats slimes and magma cubes and lays frogspawn"),
    "ghast": ("hostile", "a floating Nether mob that fires explosive fireballs"),
    "giant": ("other", "a huge zombie that never spawns in normal play"),
    "glow squid": ("passive", "glows in the dark and drops glow ink sacs"),
    "goat": ("neutral", "rams anything that gets in its way"),
    "guardian": ("hostile", "protects ocean monuments with laser beams"),
    "hoglin": ("hostile", "charges in the Nether and drops pork chops"),
    "horse": ("passive", "a rideable mount that jumps and can wear horse armour"),
    "husk": ("hostile", "a desert zombie that does not burn and adds hunger"),
    "illusioner": ("hostile", "casts blindness and clones itself to confuse you"),
    "iron golem": ("neutral", "a village guardian that throws enemies into the air"),
    "llama": ("neutral", "carries items and spits at whatever annoys it"),
    "magma cube": ("hostile", "bounces in the Nether and splits into smaller cubes"),
    "mooshroom": ("passive", "a cow that grows mushrooms and can give mushroom stew"),
    "mule": ("passive", "a horse-donkey mix that carries a chest"),
    "ocelot": ("passive", "a jungle cat that can be tamed into a cat"),
    "panda": ("passive", "a bamboo-eating bear with several personalities"),
    "parrot": ("passive", "a shoulder-riding bird that imitates nearby mob sounds"),
    "phantom": ("hostile", "swoops at players who have not slept for several days"),
    "pig": ("passive", "drops pork chops and can wear a saddle"),
    "piglin": ("neutral", "trades gold in the Nether and hates being in the Overworld"),
    "piglin brute": ("hostile", "a piglin that never trades and attacks on sight"),
    "pillager": ("hostile", "a raider that crossbows you and captains lead raids"),
    "polar bear": ("neutral", "an arctic bear that attacks when you come close"),
    "pufferfish": ("neutral", "inflates and poisons anything that touches it"),
    "rabbit": ("passive", "a hopping mob that drops rabbit hide and meat"),
    "ravager": ("hostile", "a raider beast that breaks crops and charges"),
    "salmon": ("passive", "a larger fish that swims upstream"),
    "sheep": ("passive", "grows wool that can be sheared and dyed"),
    "shulker": ("hostile", "an End mob that floats and shoots levitation"),
    "silverfish": ("hostile", "hides in infested stone and calls others when attacked"),
    "skeleton": ("hostile", "fires arrows from a bow and burns in daylight"),
    "skeleton horse": ("neutral", "a horse that appears during thunderstorms and can be ridden underwater"),
    "slime": ("hostile", "bounces and splits into smaller slimes"),
    "sniffer": ("passive", "hatches from an egg and digs up ancient seeds"),
    "snow golem": ("utility", "throws snowballs and leaves a trail of snow"),
    "spider": ("hostile", "climbs walls and turns neutral in bright light"),
    "squid": ("passive", "drops ink sacks and flees from players"),
    "stray": ("hostile", "a cold-climate skeleton with slowness arrows"),
    "strider": ("passive", "a lava-walking mount that needs a saddle"),
    "tadpole": ("passive", "grows into a frog"),
    "trader llama": ("utility", "carries a wandering trader's goods"),
    "tropical fish": ("passive", "a colourful fish that can be captured in a bucket"),
    "turtle": ("passive", "lays eggs on beaches and gives scute"),
    "vex": ("hostile", "a flying sword that phases through walls, summoned by evokers"),
    "villager": ("passive", "trades goods and works a profession at a job site block"),
    "vindicator": ("hostile", "a raider that swings an iron axe"),
    "wandering trader": ("passive", "arrives with llamas and sells rare items"),
    "warden": ("hostile", "senses vibration in the deep dark and hits hard enough to kill instantly"),
    "witch": ("hostile", "throws splash potions of poison, slowness and harm"),
    "wither": ("boss", "a summoned boss that fires skulls and destroys blocks"),
    "wither skeleton": ("hostile", "a Nether skeleton whose hits give the wither effect"),
    "wolf": ("neutral", "can be tamed and will fight beside you"),
    "zoglin": ("hostile", "a zombified hoglin that charges"),
    "zombie": ("hostile", "shambles toward players and burns in daylight"),
    "zombie horse": ("neutral", "a rideable undead horse"),
    "zombie villager": ("hostile", "a zombie that can be cured back into a villager"),
    "zombified piglin": ("neutral", "wanders the Nether and attacks in a group if provoked"),
    # Added in the 1.21.x / winter updates - present in the wiki table, absent from older guides.
    "creaking": ("hostile", "appears in pale oak forests and freezes when you look at it"),
    "happy ghast": ("passive", "a rideable ghast that flies a small group of players"),
    "copper golem": ("utility", "sorts items into chests and presses copper buttons"),
    "camel husk": ("hostile", "a desert undead that spits at players"),
    "parched": ("hostile", "a desert skeleton that throws arrows and does not burn"),
    "frostbite": ("hostile", "a cold-climate skeleton whose attacks slow you"),
    "nautilus": ("passive", "an ocean shell mob that drifts with the current"),
    "zombie nautilus": ("hostile", "an undead nautilus that drifts through the ocean"),
    "sulfur cube": ("hostile", "a bouncing cube from the sulfur caves"),
    "donkey": ("passive", "a rideable pack animal that can carry a chest"),
    "player": ("other", "another player, not a mob - treat them as a person"),
}

EFFECT_BEHAVIOUR: dict[str, str] = {
    "absorption": "adds extra yellow hearts that soak damage first",
    "bad omen": "makes the next village you enter start a raid",
    "blindness": "blacks out your screen except a small radius",
    "conduit power": "gives underwater breathing, night vision and mining speed near a conduit",
    "darkness": "pulses your screen dark, from the warden and sculk shriekers",
    "dolphins grace": "makes you swim much faster",
    "fire resistance": "stops fire and lava damage",
    "glowing": "outlines you so every player can see you through walls",
    "haste": "makes you mine blocks faster",
    "health boost": "raises your maximum health",
    "hero of the village": "makes villagers give you discounts after a raid",
    "hunger": "drains your food bar faster",
    "infested": "sometimes spawns a silverfish when you take damage",
    "instant damage": "removes health immediately, and heals the undead",
    "instant health": "restores health immediately, and hurts the undead",
    "invisibility": "hides your body, though armour still shows",
    "jump boost": "makes you jump higher and take less fall damage",
    "levitation": "floats you upward and makes you fall slowly",
    "luck": "improves loot rolls from fishing and chests",
    "mining fatigue": "makes you mine far slower",
    "nausea": "warps your screen and makes you wobble",
    "night vision": "lets you see in the dark",
    "oozing": "makes slimes spawn when you die",
    "poison": "drains health but never below half a heart",
    "raid omen": "starts a raid when you enter a village",
    "regeneration": "restores health steadily over time",
    "resistance": "reduces all incoming damage",
    "saturation": "refills hunger and hidden saturation instantly",
    "slow falling": "stops fall damage and slows your descent",
    "slowness": "makes you walk and move slower",
    "speed": "makes you move faster",
    "strength": "increases your melee damage",
    "unluck": "makes loot rolls worse",
    "water breathing": "stops your air from running out underwater",
    "weakness": "lowers your melee damage",
    "weaving": "makes cobwebs spread where things die",
    "wind charged": "pops you into the air when you are hit, from a breeze",
    "wither": "drains health and can kill you",
    "breath of the nautilus": "lets you breathe underwater for a short time",
    "trial omen": "makes trial spawners nearby get stronger and drop better loot",
    "dolphin's grace": "makes you swim much faster beside a dolphin",
    "bad luck": "makes loot rolls worse, the opposite of luck",
}

STRUCTURE_BEHAVIOUR: dict[str, str] = {
    "village": "villagers, houses, farms and a bell, and the best place to trade",
    "stronghold": "an underground fortress with an end portal and silverfish",
    "nether fortress": "a Nether bridge structure full of blazes and wither skeletons",
    "bastion remnant": "a piglin fortress in the Nether with gold and brutes",
    "end city": "floats in the End and holds elytra and shulker chests",
    "woodland mansion": "a huge mansion of illagers, with an evoker and a secret room",
    "ocean monument": "a prismarine monument guarded by guardians and an elder guardian",
    "ancient city": "a deep dark city with sculk, chests, and a warden underneath",
    "desert pyramid": "a sandstone pyramid with treasure and a TNT trap",
    "jungle temple": "a mossy temple with puzzles, tripwires and a hidden chest",
    "witch hut": "a swamp hut where a witch spawns and cats wander",
    "igloo": "a snow hut that hides a basement and a villager in need of curing",
    "shipwreck": "a broken ship with chests of loot and sometimes a treasure map",
    "buried treasure": "a chest marked by a treasure map, buried in sand",
    "mineshaft": "an abandoned mine with rails, chests and cave spiders",
    "trial chamber": "a copper chamber full of trial spawners and vaults (1.21+)",
    "pillager outpost": "a wooden tower where pillagers spawn and a captain waits",
    "ruined portal": "a broken Nether portal with a chest of gold and obsidian",
    "trail ruins": "buried ruins with suspicious gravel and pottery sherds",
    "desert well": "a small desert well that sometimes holds a suspicious sand",
    "archaeology": "dig sites with suspicious sand or gravel that reveal pottery and relics",
    "geode": "an amethyst geode with a hollow crystal core",
    "fossil": "bones buried in sand or gravel, with coal in the skull",
    "abandoned camp": "a camp with a tent, a campfire, a barrel and a sleeping traveller's loot",
    "ruined portal": "a broken Nether portal with a chest of gold blocks and a flint and steel",
    "trial chamber": "a copper chamber of trial spawners, vaults and breeze fights",
    "ancient city": "a sculk city in the deep dark with loot and a warden beneath it",
    "mansion": "a huge woodland mansion of illagers led by an evoker",
    "monument": "a prismarine monument guarded by lasers and an elder guardian",
    "pyramid": "a desert pyramid with a hidden chamber and a TNT trap",
    "temple": "a jungle temple of tripwires, puzzles and a hidden chest",
    "hut": "a swamp hut where a witch lives",
    "igloo": "a snow hut that hides a basement laboratory",
    "shipwreck": "a broken ship with loot chests and sometimes a treasure map",
    "mineshaft": "an abandoned mine of rails, chests and cave spiders",
    "outpost": "a pillager tower with a captain and a chest of loot",
    "well": "a small desert well that sometimes hides suspicious sand",
    "stronghold": "a stone fortress with an end portal and silverfish",
    "fortress": "a Nether bridge of blazes and wither skeletons",
    "bastion": "a piglin fortress with gold and angry brutes",
    "end city": "a floating End tower with elytra and shulker chests",
    "village": "a village of villagers, farms and a bell for trading",
    "ocean ruins": "a sunken ruin with loot and buried chests",
    "trail ruins": "buried ruins with suspicious gravel and pottery sherds",
}


def general_behaviour(name: str, table: str) -> str:
    """Fallback description for an entry without a hand-written line.

    A fallback that only restates the category ("a structure you can find while exploring") is
    worse than useless: it trains the model to answer questions with tautologies, and the first
    run produced exactly that - "A structure where a generated structure you can find while
    exploring." So the fallback names the thing and admits it is only a location hint.
    """
    lowered = name.lower()
    if table == "mobs":
        if lowered.endswith("camp"):
            return "an abandoned camp with a tent, a campfire and supply chests"
        return "a mob that can be found in the world"
    if table == "structures":
        # Longest key first, so "ruined portal" wins over "portal" and "ancient city" over "city".
        for key in sorted(STRUCTURE_BEHAVIOUR, key=len, reverse=True):
            if key in lowered:
                return STRUCTURE_BEHAVIOUR[key]
        return f"a place called {name}, found while exploring"
    return "an effect applied by potions, mobs or the environment"


def main() -> None:
    try:
        raw = json.load(open(RAW))
        print(f"using cached {RAW}")
    except FileNotFoundError:
        raw = {
            "mobs": parse_table(fetch("Java Edition data values/Entities")),
            "effects": parse_table(fetch("Java Edition data values/Effects")),
            "structures": parse_table(fetch("Java Edition data values/Structures")),
        }
        json.dump(raw, open(RAW, "w"), indent=1)
        print(f"scraped and cached -> {RAW}")

    # The entity table also contains non-mobs (boats, minecarts, item frames). Only things with a
    # behaviour line are mobs; the rest are props and are excluded rather than described wrongly.
    mobs = [(name, ident) for name, ident in raw["mobs"]
            if name.lower() in MOB_BEHAVIOUR]
    # "Player" is not a mob a companion explains, and "Darkness" is both an effect and a state
    # the world sensor reports - keeping them made the lore table answer descriptions of the
    # player's situation as if they were trivia questions.
    NOT_ASKABLE = {"player", "darkness"}
    effects = [(name, ident) for name, ident in raw["effects"]
               if name.lower() not in NOT_ASKABLE]
    structures = [(name, ident) for name, ident in raw["structures"]]

    facts = []
    # A behaviour starting with "a "/"an "/"the " is a noun phrase ("a desert zombie that does not
    # burn"), not a verb phrase ("sneaks up and explodes"). Gluing "that" onto it produced
    # "A hostile mob that a desert zombie that does not burn", which the model would happily learn.
    NOUN_PHRASE = ("a ", "an ", "the ", "you ", "it ")

    def mob_clause(behaviour: str) -> str:
        if behaviour.lower().startswith(NOUN_PHRASE):
            # "a desert zombie that does not burn" -> "is a desert zombie that does not burn"
            return "is " + behaviour
        return "that " + behaviour

    for name, ident in mobs:
        kind, behaviour = MOB_BEHAVIOUR[name.lower()]
        facts.append({
            "kind": "mob", "name": name, "id": ident, "category": kind,
            "text": f"{name} — {kind} mob: {behaviour}.",
            "question": f"What is a {name} in Minecraft?",
            "answer": f"A {kind} mob {mob_clause(behaviour)}.",
        })
    for name, ident in effects:
        # Keyed by display name, like the mob table. Keying by id silently missed every effect
        # whose id and display name differ ("Dolphin's Grace" vs dolphins_grace).
        behaviour = EFFECT_BEHAVIOUR.get(name.lower(), general_behaviour(name, "effects"))
        facts.append({
            "kind": "effect", "name": name, "id": ident, "category": "effect",
            "text": f"{name} — potion effect: {behaviour}.",
            "question": f"What does the {name} effect do?",
            "answer": f"It {behaviour}.",
        })
    for name, ident in structures:
        lowered = name.lower()
        behaviour = next((desc for key, desc in sorted(STRUCTURE_BEHAVIOUR.items(),
                                                       key=lambda item: -len(item[0]))
                          if key in lowered), general_behaviour(name, "structures"))
        facts.append({
            "kind": "structure", "name": name, "id": ident, "category": "structure",
            "text": f"{name} — structure: {behaviour}.",
            "question": f"What is a {name} in Minecraft?",
            "answer": f"A structure: {behaviour}.",
        })

    # Her own game: the plugin's abilities and mechanics. These are not wiki facts - they are
    # what she is, written from the plugin's actual behaviour, so a player asking "what can you
    # do" gets an answer that matches what happens in play.
    SELF_FACTS = [
        ("companion", "companion", "utility", "a baby Happy Ghast who follows you as your companion"),
        ("pip", "companion", "utility", "a baby Happy Ghast who follows you as your companion"),
        ("mode follow", "mode", "mechanism", "you fly behind the player and stay close"),
        ("mode stay", "mode", "mechanism", "you hold your position and wait where you are left"),
        ("mode wander", "mode", "mechanism", "you drift around a small area on your own"),
        ("fetch", "ability", "support", "you pick up nearby dropped items and bring them back to the player"),
        ("light", "ability", "support", "you glow and light up the area around the player"),
        ("heal", "ability", "support", "you heal the player when their health drops low"),
        ("alarm", "ability", "support", "you call out when hostile mobs come close"),
        ("soothe", "ability", "support", "you calm the player after a scare"),
        ("plague", "mechanism", "mechanism", "NobleVitality's sickness - it affects the player, never you"),
        ("trust", "mechanism", "mechanism", "how much the player has earned your better manners"),
        ("affection", "mechanism", "mechanism", "how fond of the player you are, which you deny"),
        ("stamina", "mechanism", "mechanism", "the player's energy from NobleVitality; low stamina makes you worry"),
    ]
    for name, ident, category, behaviour in SELF_FACTS:
        facts.append({
            "kind": "self", "name": name, "id": ident, "category": category,
            "text": f"{name} — your own behaviour: {behaviour}.",
            "question": f"What is {name}?",
            "answer": f"It is {behaviour}.",
        })

    out = {
        "source": "https://minecraft.wiki/w/Java_Edition_data_values (Entities, Effects, Structures)",
        "counts": {"mobs": len(mobs), "effects": len(effects), "structures": len(structures),
                   "self": len(SELF_FACTS), "total": len(facts)},
        "facts": facts,
    }
    json.dump(out, open("pip_knowledge.json", "w"), indent=1)
    print(f"mobs {len(mobs)}, effects {len(effects)}, structures {len(structures)}, "
          f"total {len(facts)}")
    missing_mobs = [n for n in MOB_BEHAVIOUR if not any(name.lower() == n for name, _ in raw["mobs"])]
    if missing_mobs:
        print("hand-written behaviour for ids absent from the wiki table:", missing_mobs)


if __name__ == "__main__":
    main()
