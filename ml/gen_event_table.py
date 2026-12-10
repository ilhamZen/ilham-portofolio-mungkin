#!/usr/bin/env python3
"""Generates drive impacts for every Bukkit event in the Paper API.

281 events exist. Hand-writing weights for all of them would be 281 judgement calls that drift
out of sync with the API; instead this classifies each event by its name and category and emits
the impact table, then reports anything it could not place so nothing is silently ignored.

The classifier is deliberately explicit: an event maps to a *pattern* of drive movement
(a category), and a category has weights. New Bukkit events therefore get a sensible default
the moment they appear, and the unmapped list shrinks to zero.

Usage:
    python gen_event_table.py --api <paper-api.jar> --out event_table.json
"""

from __future__ import annotations

import argparse
import json
import re
import zipfile


# --------------------------------------------------------------------------------------
# Categories: a name pattern -> how the drives move
# --------------------------------------------------------------------------------------
# Values are deltas per occurrence. Strength is scaled by the plugin at runtime
# (severity, damage amount, number of mobs), so these are the unit impulse.
CATEGORIES: dict[str, dict] = {
    # --- the owner's body and life ------------------------------------------------
    "owner_damage_player": {"vigilance": +0.30, "protectiveness": +0.22, "irritation": +0.06},
    "owner_damage_mob": {"vigilance": +0.20, "protectiveness": +0.14},
    "owner_damage_other": {"vigilance": +0.22, "protectiveness": +0.12},
    "owner_death": {"attachment": -0.04, "confidence": -0.18, "irritation": +0.12,
                    "protectiveness": +0.10},
    "owner_heal": {"attachment": +0.06, "confidence": +0.04, "vigilance": -0.05},
    "owner_hunger": {"vigilance": +0.04, "irritation": +0.03},
    "owner_air": {"vigilance": +0.18, "protectiveness": +0.10},
    "owner_fire": {"vigilance": +0.22, "protectiveness": +0.14},
    "owner_fall": {"vigilance": +0.24, "protectiveness": +0.10},
    "owner_poison": {"vigilance": +0.14, "fatigue": +0.06},
    "owner_regen": {"vigilance": -0.08, "confidence": +0.03},
    "owner_resurrect": {"attachment": +0.12, "confidence": +0.10, "vigilance": +0.05},
    "owner_xp": {"confidence": +0.03, "curiosity": +0.02},
    # Going to bed is trust: the owner feels safe enough to stop watching their back.
    "owner_rest": {"fatigue": -0.10, "attachment": +0.05, "vigilance": -0.15},

    # --- interaction with Pip ------------------------------------------------------
    "interact_pip": {"attachment": +0.14, "attention_hunger": -0.22, "irritation": -0.02},
    "interact_entity": {"curiosity": +0.03, "attention_hunger": -0.02},
    "owner_pickup": {"attention_hunger": -0.02, "curiosity": +0.02},
    "owner_drop": {"irritation": +0.03},
    "owner_chat": {"attention_hunger": -0.08, "attachment": +0.03},
    "owner_command": {"attention_hunger": -0.06, "trust": 0.0},

    # --- movement and travel --------------------------------------------------------
    "owner_move": {"fatigue": +0.005},
    "owner_teleport": {"vigilance": +0.06, "curiosity": +0.03},
    "owner_world_change": {"vigilance": +0.10, "curiosity": +0.08},
    "owner_flight": {"curiosity": +0.04},
    "owner_sneak": {"vigilance": +0.03},
    "owner_sprint": {"irritation": +0.03, "fatigue": +0.01},
    "owner_swim": {"vigilance": +0.06},
    "owner_vehicle": {"curiosity": +0.05},

    # --- social ---------------------------------------------------------------------
    "social_join": {"attachment": +0.10, "attention_hunger": -0.15},
    "social_quit": {"attachment": -0.05, "attention_hunger": +0.12},
    "social_friend": {"attention_hunger": -0.06, "attachment": +0.02},
    "social_trade": {"attention_hunger": -0.03, "confidence": +0.02},
    "social_villager": {"curiosity": +0.04},
    "social_tame": {"attachment": +0.08, "curiosity": +0.05},
    "social_breed": {"curiosity": +0.05},

    # --- combat ---------------------------------------------------------------------
    "combat_threat": {"vigilance": +0.24, "protectiveness": +0.18},
    "combat_kill": {"confidence": +0.08, "vigilance": -0.10},
    "combat_flee": {"confidence": -0.06, "irritation": +0.05},
    "combat_explosion": {"vigilance": +0.28, "protectiveness": +0.16, "fatigue": +0.05},
    "combat_projectile": {"vigilance": +0.12},
    "combat_raid": {"vigilance": +0.30, "protectiveness": +0.22, "confidence": -0.05},

    # --- world and environment ------------------------------------------------------
    "weather_storm": {"vigilance": +0.06, "fatigue": +0.03},
    "weather_clear": {"vigilance": -0.04},
    "time_night": {"vigilance": +0.14},
    "time_day": {"vigilance": -0.10, "fatigue": -0.04},
    "lightning": {"vigilance": +0.20, "fatigue": +0.04},
    "world_load": {"curiosity": +0.05},
    "world_unload": {"attention_hunger": +0.04},
    "chunk_load": {"curiosity": +0.01},
    "chunk_unload": {},

    # --- blocks and building ---------------------------------------------------------
    "block_place": {"curiosity": +0.03, "confidence": +0.01},
    "block_break": {"curiosity": +0.02, "fatigue": +0.01},
    "block_interact": {"curiosity": +0.03},
    "block_explode": {"vigilance": +0.16, "protectiveness": +0.08},
    "block_burn": {"vigilance": +0.12},
    "block_grow": {"curiosity": +0.02},
    "block_fluid": {"vigilance": +0.04},
    "block_piston": {"curiosity": +0.02},
    "block_redstone": {"curiosity": +0.02},
    "block_sign": {"curiosity": +0.04},
    "block_dispense": {"curiosity": +0.02},

    # --- inventory and items ---------------------------------------------------------
    "inventory_open": {"curiosity": +0.02},
    "inventory_close": {},
    "inventory_click": {"curiosity": +0.01},
    "inventory_full": {"irritation": +0.10},
    "inventory_craft": {"curiosity": +0.05, "confidence": +0.02},
    "inventory_furnace": {"curiosity": +0.03, "fatigue": +0.01},
    "inventory_enchant": {"curiosity": +0.06, "confidence": +0.02},
    "inventory_brew": {"curiosity": +0.05},
    "inventory_item_consume": {"attention_hunger": -0.04},
    "inventory_item_break": {"irritation": +0.06},
    "inventory_item_damage": {"irritation": +0.02},
    "inventory_pickup": {"curiosity": +0.02},
    "item_spawn": {"curiosity": +0.02},
    "item_despawn": {},

    # --- entities --------------------------------------------------------------------
    "entity_spawn": {"vigilance": +0.06},
    "entity_death": {"vigilance": -0.04},
    "entity_target": {"vigilance": +0.18, "protectiveness": +0.10},
    "entity_transform": {"curiosity": +0.04, "vigilance": +0.06},
    "entity_portal": {"curiosity": +0.06, "vigilance": +0.04},
    "entity_breed": {"curiosity": +0.03},
    "entity_tame": {"attachment": +0.06, "curiosity": +0.03},

    # --- server, admin, misc ---------------------------------------------------------
    "server_load": {},
    "server_command": {"attention_hunger": -0.02},
    "server_ping": {},
    "plugin_enable": {},
    "plugin_disable": {},
    "structure": {"curiosity": +0.06},
    "advancement": {"confidence": +0.10, "curiosity": +0.04},
    "statistic": {"confidence": +0.02},
    "recipe": {"curiosity": +0.03},
    "map": {"curiosity": +0.02},
    "service": {},
    "unknown": {},
}


# --------------------------------------------------------------------------------------
# Classification rules: (regex on the event name) -> category, first match wins
# --------------------------------------------------------------------------------------
RULES: list[tuple[str, str]] = [
    # Owner life - specific causes first
    (r"^PlayerDeathEvent$", "owner_death"),
    (r"^PlayerRespawnEvent$", "owner_resurrect"),
    (r"^EntityResurrectEvent$", "owner_resurrect"),
    (r"^Player.*Damage.*Player|^EntityDamageByEntityEvent$", "owner_damage_player"),
    (r"^EntityDamageByEntityEvent$", "owner_damage_mob"),
    (r"^EntityDamageByBlockEvent$", "owner_damage_other"),
    (r"^EntityDamageEvent$", "owner_damage_other"),
    (r"^EntityRegainHealthEvent$", "owner_heal"),
    (r"^FoodLevelChangeEvent$", "owner_hunger"),
    (r"^EntityAirChangeEvent$", "owner_air"),
    (r"^EntityCombust", "owner_fire"),
    (r"^EntityExhaustionEvent$", "owner_hunger"),
    (r"^PlayerExpChangeEvent|^PlayerLevelChangeEvent|^PlayerExpCooldownChangeEvent$", "owner_xp"),
    (r"^EntityPotionEffectEvent$", "owner_poison"),

    # Pip-facing
    (r"^PlayerInteractEntityEvent$|^PlayerInteractAtEntityEvent$", "interact_pip"),
    (r"^PlayerInteractEvent$|^PlayerAnimationEvent$", "block_interact"),
    (r"^PlayerPickupItemEvent$|^PlayerPickupArrowEvent$|^PlayerAttemptPickupItemEvent$", "owner_pickup"),
    (r"^PlayerDropItemEvent$", "owner_drop"),
    (r"Chat", "owner_chat"),
    (r"^PlayerCommand", "owner_command"),

    # Movement
    (r"^PlayerMoveEvent$|^PlayerVelocityEvent$|^PlayerInputEvent$", "owner_move"),
    (r"^PlayerTeleportEvent$|^EntityTeleportEvent$", "owner_teleport"),
    (r"^PlayerChangedWorldEvent$|^PlayerPortalEvent$|^EntityPortal", "owner_world_change"),
    (r"ToggleFlight|ToggleGlide|^PlayerRiptideEvent$", "owner_flight"),
    (r"ToggleSneak", "owner_sneak"),
    (r"ToggleSprint", "owner_sprint"),
    (r"^PlayerFishEvent$|Swim", "owner_swim"),
    (r"^Vehicle|^Player.*Vehicle", "owner_vehicle"),

    # Social
    (r"^PlayerJoinEvent$|^PlayerLoginEvent$|^PlayerPreLoginEvent$|^AsyncPlayerPreLoginEvent$", "social_join"),
    (r"^PlayerQuitEvent$|^PlayerKickEvent$", "social_quit"),
    (r"^TradeSelectEvent$|^PlayerTradeEvent$|InventoryPickupItemEvent$|^Trade", "social_trade"),
    (r"^Villager", "social_villager"),
    (r"^EntityTameEvent$|^PlayerLeashEntityEvent$|^EntityUnleashEvent$", "social_tame"),
    (r"^EntityEnterLoveModeEvent$|^EntityBreedEvent$|^SheepRegrowWoolEvent$", "social_breed"),

    # Combat
    (r"^EntityTarget(?:LivingEntity)?Event$", "combat_threat"),
    (r"^EntityDeathEvent$|^EntityRemoveEvent$|^ItemDespawnEvent$", "combat_kill"),
    (r"^EntityKnockback", "combat_threat"),
    (r"^EntityExplodeEvent$|^ExplosionPrimeEvent$|^TNTPrimeEvent$|^BlockExplodeEvent$", "combat_explosion"),
    (r"^Projectile", "combat_projectile"),
    (r"^Raid", "combat_raid"),
    (r"^EntityShootBowEvent$|^EntitySpellCastEvent$|^EntityPotionEffectEvent$", "combat_projectile"),

    # Weather & time
    (r"^WeatherChangeEvent$|^ThunderChangeEvent$", "weather_storm"),
    (r"^LightningStrikeEvent$", "lightning"),
    (r"^TimeSkipEvent$|^ClockTimeSkipEvent$", "time_day"),

    # World
    (r"^WorldLoadEvent$|^WorldInitEvent$|^WorldSaveEvent$|^WorldUnloadEvent$", "world_load"),
    (r"^ChunkLoadEvent$|^ChunkPopulateEvent$", "chunk_load"),
    (r"^ChunkUnloadEvent$", "chunk_unload"),
    (r"^AsyncStructure|^StructureGrowEvent$|^PortalCreateEvent$|^SpawnChangeEvent$", "structure"),

    # Blocks
    (r"^BlockExplodeEvent$", "block_explode"),
    (r"^BlockBurnEvent$|^BlockIgniteEvent$|^BlockSpreadEvent$|^BlockFadeEvent$|^LeavesDecayEvent$", "block_burn"),
    (r"^BlockPlaceEvent$|^BlockMultiPlaceEvent$|^BlockFormEvent$|^BlockFromToEvent$", "block_place"),
    (r"^BlockBreakEvent$|^BlockDamageEvent$|^BlockDamageAbortEvent$|^BlockDropItemEvent$|^BlockShearEntityEvent$", "block_break"),
    (r"^BlockGrowEvent$|^BlockFertilizeEvent$|^BlockCookEvent$|^BlockExpEvent$|^MoistureChangeEvent$|^BlockShearEntityEvent$", "block_grow"),
    (r"^BlockDispense", "block_dispense"),
    (r"^BlockPiston", "block_piston"),
    (r"^BlockRedstoneEvent$|^NotePlayEvent$|^BellRingEvent$|^BellResonateEvent$", "block_redstone"),
    (r"^SignChangeEvent$|^PlayerSignOpenEvent$", "block_sign"),
    (r"^FluidLevelChangeEvent$|^CauldronLevelChangeEvent$|^SpongeAbsorbEvent$|^EntityEnterBlockEvent$|^BlockReceiveGameEvent$", "block_fluid"),
    (r"^Block", "block_interact"),
    (r"^Brew|^CampfireStartEvent$|^CrafterCraftEvent$", "inventory_brew"),

    # Inventory
    (r"^InventoryCloseEvent$", "inventory_close"),
    (r"^InventoryOpenEvent$|^PrepareInventoryResultEvent$|^PrepareAnvilEvent$|^PrepareSmithingEvent$", "inventory_open"),
    (r"^Inventory(Click|Drag|Creative|Interact|MoveItem|BlockStart)Event$", "inventory_click"),
    (r"^CraftItemEvent$|^PrepareItemCraftEvent$|^FurnaceSmeltEvent$|^FurnaceStartSmeltEvent$|^FurnaceExtractEvent$|^SmithItemEvent$", "inventory_craft"),
    (r"^FurnaceBurnEvent$|^BrewingStandFuelEvent$|^BrewingStartEvent$", "inventory_furnace"),
    (r"^EnchantItemEvent$|^PrepareItemEnchantEvent$", "inventory_enchant"),
    (r"^PlayerItemConsumeEvent$", "inventory_item_consume"),
    (r"^PlayerItemBreakEvent$", "inventory_item_break"),
    (r"^PlayerItemDamageEvent$|^PlayerItemMendEvent$", "inventory_item_damage"),
    (r"^PlayerItemHeldEvent$|^PlayerSwapHandItemsEvent$|^PlayerChangedMainHandEvent$", "inventory_click"),
    (r"^ItemSpawnEvent$|^ItemMergeEvent$", "item_spawn"),
    (r"^Inventory", "inventory_click"),
    (r"^Prepare", "inventory_craft"),

    # Entities
    (r"^CreatureSpawnEvent$|^EntitySpawnEvent$|^SpawnerSpawnEvent$|^TrialSpawnerSpawnEvent$", "entity_spawn"),
    (r"^EntityTransformEvent$|^EntityEnterLoveModeEvent$|^BatToggleSleepEvent$|^SlimeSplitEvent$|^PigZapEvent$", "entity_transform"),
    (r"^EntityPortal", "entity_portal"),
    (r"^EntityTarget", "entity_target"),
    (r"^EntityTameEvent$", "entity_tame"),
    (r"^VehicleCreateEvent$|^VehicleDestroyEvent$|^VehicleDamageEvent$|^VehicleUpdateEvent$|^VehicleCollisionEvent$|^VehicleEnterEvent$|^VehicleExitEvent$|^VehicleMoveEvent$|^VehicleBlockCollisionEvent$|^VehicleEntityCollisionEvent$", "owner_vehicle"),
    (r"^Hanging", "block_place"),
    (r"^Entity", "entity_spawn"),

    # Server / admin
    (r"^ServerLoadEvent$", "server_load"),
    (r"^ServerCommandEvent$|^RemoteServerCommandEvent$|^TabCompleteEvent$|^UnknownCommandEvent$", "server_command"),
    (r"^ServerListPingEvent$", "server_ping"),
    (r"^Plugin", "plugin_enable"),
    (r"^Service", "service"),
    (r"^Advancement|^PlayerAdvancementDoneEvent$", "advancement"),
    (r"^PlayerStatisticIncrementEvent$", "statistic"),
    (r"^PlayerRecipe|^PlayerRegisterChannelEvent$|^PlayerUnregisterChannelEvent$|^PlayerResourcePackEvent$|^PlayerLocaleChangeEvent$|^PlayerLinksSendEvent$", "recipe"),
    (r"^MapInitializeEvent$", "map"),
    (r"^BroadcastMessageEvent$|^PlayerChatTabCompleteEvent$|^AsyncPlayerChat", "owner_chat"),

    # ---- remaining events, each placed deliberately rather than defaulted ----------------
    # Beds: sleep is the clearest signal that the owner is winding down for the night.
    (r"^PlayerBed(Enter|Leave)Event$", "owner_rest"),
    # Water work.
    (r"^PlayerBucket|^PlayerHarvestBlockEvent$", "block_interact"),
    (r"^PlayerFishEvent$", "owner_swim"),
    # Objects the owner manipulates.
    (r"^PlayerArmorStandManipulateEvent$|^PlayerEditBookEvent$|^PlayerTakeLecternBookEvent$", "interact_entity"),
    (r"^PlayerShearEntityEvent$|^SheepDyeWoolEvent$|^PlayerEggThrowEvent$|^PlayerUnleashEntityEvent$", "social_tame"),
    # Visibility: the owner deliberately hides or reveals something.
    (r"^PlayerHideEntityEvent$|^PlayerShowEntityEvent$", "interact_entity"),
    (r"^PlayerResourcePackStatusEvent$|^PlayerChannelEvent$", "service"),
    # Admin actions change the owner's circumstances, not Pip's mood directly.
    (r"^PlayerGameModeChangeEvent$|^PlayerSpawnChangeEvent$", "server_command"),
    # Explosives and magical bursts are dangerous.
    (r"^FireworkExplodeEvent$|^PotionSplashEvent$|^LingeringPotionSplashEvent$|^AreaEffectCloudApplyEvent$", "combat_explosion"),
    (r"^CreeperPowerEvent$|^PigZombieAngerEvent$|^PiglinBarterEvent$|^StriderTemperatureChangeEvent$", "combat_threat"),
    (r"^EnderDragonChangePhaseEvent$|^VaultDisplayItemEvent$|^SculkBloomEvent$", "combat_threat"),
    # Loot and reward.
    (r"^LootGenerateEvent$|^ExpBottleEvent$|^ArrowBodyCountChangeEvent$|^HorseJumpEvent$", "inventory_pickup"),
    (r"^HopperInventorySearchEvent$", "inventory_open"),
    # World bookkeeping.
    (r"^Entities(Load|Unload)Event$|^ChunkEvent$", "chunk_load"),
    (r"^GenericGameEvent$|^WorldEvent$|^ServerEvent$|^PlayerEvent$|^WeatherEvent$", "server_ping"),
]


def classify(event_name: str) -> str | None:
    for pattern, category in RULES:
        if re.search(pattern, event_name):
            return category
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--api", required=True, help="paper-api jar")
    ap.add_argument("--out", default="event_table.json")
    args = ap.parse_args()

    names = []
    with zipfile.ZipFile(args.api) as z:
        for entry in z.namelist():
            match = re.match(r"org/bukkit/event/(?:[a-z]+/)*([A-Za-z]+)Event\.class$", entry)
            if match:
                names.append(match.group(1) + "Event")
    names = sorted(set(names))

    table = {}
    unmapped = []
    for name in names:
        category = classify(name)
        if category is None:
            unmapped.append(name)
            table[name] = {"category": "unknown", "deltas": {}}
        else:
            table[name] = {"category": category, "deltas": CATEGORIES[category]}

    with open(args.out, "w") as f:
        json.dump({"events": table, "categories": CATEGORIES}, f, indent=1)

    mapped = len(names) - len(unmapped)
    print(f"Bukkit events found : {len(names)}")
    print(f"mapped to a drive   : {mapped}")
    print(f"unmapped            : {len(unmapped)}")
    for name in unmapped:
        print(f"  ! {name}")
    cats = {}
    for name in names:
        c = table[name]["category"]
        cats[c] = cats.get(c, 0) + 1
    print(f"distinct categories : {len(cats)}")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
