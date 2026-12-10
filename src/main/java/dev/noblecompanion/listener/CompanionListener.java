package dev.noblecompanion.listener;

import org.bukkit.entity.Player;
import org.bukkit.event.EventHandler;
import org.bukkit.event.EventPriority;
import org.bukkit.event.Listener;
import org.bukkit.event.entity.EntityDamageEvent;
import org.bukkit.event.entity.EntityTargetLivingEntityEvent;
import org.bukkit.event.player.PlayerChangedWorldEvent;
import org.bukkit.event.player.PlayerInteractEntityEvent;
import org.bukkit.event.player.PlayerJoinEvent;
import org.bukkit.event.player.PlayerQuitEvent;
import org.bukkit.event.player.PlayerRespawnEvent;
import org.bukkit.event.entity.PlayerDeathEvent;
import org.bukkit.event.world.EntitiesLoadEvent;

import dev.noblecompanion.companion.CompanionManager;
import dev.noblecompanion.companion.PipContact;
import dev.noblecompanion.util.Text;

public final class CompanionListener implements Listener {

    private final CompanionManager manager;

    public CompanionListener(CompanionManager manager) {
        this.manager = manager;
    }

    @EventHandler
    public void onJoin(PlayerJoinEvent event) {
        manager.onJoin(event.getPlayer());
    }

    @EventHandler(priority = EventPriority.MONITOR)
    public void onQuit(PlayerQuitEvent event) {
        manager.onQuit(event.getPlayer());
    }

    @EventHandler
    public void onDeath(PlayerDeathEvent event) {
        manager.onDeath(event.getEntity());
    }

    @EventHandler
    public void onRespawn(PlayerRespawnEvent event) {
        manager.onRespawn(event.getPlayer());
    }

    @EventHandler
    public void onChangedWorld(PlayerChangedWorldEvent event) {
        manager.onChangedWorld(event.getPlayer());
    }

    @EventHandler(priority = EventPriority.HIGHEST, ignoreCancelled = true)
    public void onCompanionDamage(EntityDamageEvent event) {
        if (manager.isCompanion(event.getEntity())) {
            event.setCancelled(true);
        }
    }

    @EventHandler(ignoreCancelled = true)
    public void onCompanionTarget(EntityTargetLivingEntityEvent event) {
        if (manager.isCompanion(event.getEntity())) {
            event.setCancelled(true);
        }
    }

    @EventHandler
    public void onEntitiesLoad(EntitiesLoadEvent event) {
        manager.purgeLoaded(event.getEntities());
    }

    @EventHandler
    public void onInteract(PlayerInteractEntityEvent event) {
        if (!manager.isOwnedBy(event.getPlayer(), event.getRightClicked())) {
            return;
        }
        event.setCancelled(true);
        Player player = event.getPlayer();
        // Every click counts. Her answer depends on how often she has been touched, how she feels
        // and what is happening around her - not on a fixed line.
        PipContact.Reaction reaction = manager.onTouched(player);
        Text.actionBar(player, "<gradient:#9be15d:#00e3ae>Pip</gradient> <gray>· "
                + reaction.name().toLowerCase(java.util.Locale.ROOT) + "</gray>");
    }
}
