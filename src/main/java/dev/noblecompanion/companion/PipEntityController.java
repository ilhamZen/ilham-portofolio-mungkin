package dev.noblecompanion.companion;

import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.UUID;

import net.kyori.adventure.text.Component;

import org.bukkit.Bukkit;
import org.bukkit.Location;
import org.bukkit.NamespacedKey;
import org.bukkit.World;
import org.bukkit.entity.Entity;
import org.bukkit.entity.Allay;
import org.bukkit.entity.Player;
import org.bukkit.persistence.PersistentDataType;

import dev.noblecompanion.NobleCompanion;
import dev.noblecompanion.util.Text;

/** Owns the tagged baby Happy Ghast and all entity lifecycle operations. */
public final class PipEntityController {

    private final NobleCompanion plugin;
    private final NamespacedKey ownerKey;
    private final NamespacedKey markerKey;
    private final Map<UUID, UUID> companions = new HashMap<>();

    public PipEntityController(NobleCompanion plugin) {
        this.plugin = plugin;
        this.ownerKey = new NamespacedKey(plugin, "companion_owner");
        this.markerKey = new NamespacedKey(plugin, "companion_pip");
    }

    public Allay spawn(Player player, Location location, String name, boolean blocking) {
        remove(player.getUniqueId());
        World world = player.getWorld();
        try {
            Allay ghast = world.spawn(location, Allay.class, entity -> {
                // Allay, not Happy Ghast. It is small and fairy-like by default, so there is no
                // setBaby(): an allay has no baby state and calling it is meaningless.
                entity.setPersistent(true);
                // AI stays ON. This entity is moved by a velocity controller, not by a pathfinder,
                // but setAI(false) also disables the physics integration that applies
                // setVelocity, so Pip froze in place forever: the flight controller computed a
                // perfect vector every tick and the server threw it away. setAware(false) made it
                // worse - an unaware mob ignores goals entirely, which would also have killed the
                // follow goal.
                entity.setAI(true);
                entity.setAware(true);
                entity.setRemoveWhenFarAway(false);
                entity.setInvulnerable(true);
                entity.setCollidable(blocking);
                entity.setCanPickupItems(false);
                entity.setSilent(true);
                entity.setGravity(false);
                // Vanilla allay behaviour is exactly what must not run: it wanders to note blocks,
                // picks up items, and duplicates an item when given one. Any of those fights the
                // velocity controller, and duplication would let a player farm amethyst from her.
                entity.setCanDuplicate(false);
                entity.setTarget(null);
                entity.customName(displayName(name));
                entity.setCustomNameVisible(true);
                entity.getPersistentDataContainer().set(ownerKey, PersistentDataType.STRING,
                        player.getUniqueId().toString());
                entity.getPersistentDataContainer().set(markerKey, PersistentDataType.BYTE, (byte) 1);
                // The amethyst shard is what makes her read as a spirit rather than a prop: it is
                // purple, glows on the client's item render, and is the one item an allay is
                // already associated with in vanilla.
                entity.getEquipment().setItemInMainHand(
                        new org.bukkit.inventory.ItemStack(org.bukkit.Material.AMETHYST_SHARD));
                entity.getEquipment().setItemInMainHandDropChance(0.0F);
            });
            companions.put(player.getUniqueId(), ghast.getUniqueId());
            return ghast;
        } catch (Throwable throwable) {
            plugin.getLogger().warning("Could not spawn Pip for " + player.getName() + ": "
                    + throwable.getMessage());
            return null;
        }
    }

    public Allay companion(Player player) {
        UUID entityId = companions.get(player.getUniqueId());
        if (entityId == null) {
            return null;
        }
        Entity entity = Bukkit.getEntity(entityId);
        if (entity instanceof Allay ghast && ghast.isValid() && !ghast.isDead()
                && player.getUniqueId().toString().equals(owner(ghast))) {
            return ghast;
        }
        companions.remove(player.getUniqueId(), entityId);
        return null;
    }

    public void remove(UUID playerId) {
        UUID entityId = companions.remove(playerId);
        if (entityId == null) {
            return;
        }
        Entity entity = Bukkit.getEntity(entityId);
        if (entity != null) {
            entity.remove();
        }
    }

    public void removeAll() {
        for (UUID playerId : List.copyOf(companions.keySet())) {
            remove(playerId);
        }
    }

    public boolean isTracked(UUID entityId) {
        return companions.containsValue(entityId);
    }

    public boolean isCompanion(Entity entity) {
        return entity != null && entity.getPersistentDataContainer()
                .has(markerKey, PersistentDataType.BYTE);
    }

    public boolean isOwnedBy(Player player, Entity entity) {
        return player != null && entity instanceof Allay ghast
                && player.getUniqueId().toString().equals(owner(ghast));
    }

    public void purgeOrphans() {
        for (World world : Bukkit.getWorlds()) {
            for (Entity entity : world.getEntities()) {
                if (isCompanion(entity) && !isTracked(entity.getUniqueId())) {
                    entity.remove();
                }
            }
        }
    }

    public void purgeLoaded(List<Entity> entities) {
        for (Entity entity : entities) {
            if (isCompanion(entity) && !isTracked(entity.getUniqueId())) {
                entity.remove();
            }
        }
    }

    public void setCollidable(Player player, boolean collidable) {
        Allay ghast = companion(player);
        if (ghast != null) {
            ghast.setCollidable(collidable);
        }
    }

    public NamespacedKey markerKey() {
        return markerKey;
    }

    private String owner(Allay ghast) {
        return ghast.getPersistentDataContainer().get(ownerKey, PersistentDataType.STRING);
    }

    private Component displayName(String name) {
        return Text.mm("<gradient:#9be15d:#00e3ae>" + name + "</gradient>");
    }
}
