package dev.noblecompanion.companion;

import java.util.UUID;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.ConcurrentMap;

import org.bukkit.Bukkit;
import org.bukkit.Location;
import org.bukkit.entity.Allay;
import org.bukkit.entity.Player;
import org.bukkit.util.Vector;

/**
 * Smooth flight controller for Pip. It keeps Allay flight fluid and avoids teleport spam.
 */
public final class PipMovementController {

    private final ConcurrentMap<UUID, Location> anchor = new ConcurrentHashMap<>();

    public void install(Allay pip, Player owner) {
        if (pip == null) {
            return;
        }
        pip.setAI(true);
        pip.setGravity(false);
        pip.setCollidable(true);
        pip.setPersistent(true);
        if (owner != null) {
            anchor.put(pip.getUniqueId(), owner.getLocation());
        }
        Bukkit.getMobGoals().removeAllGoals(pip);
        if (owner != null && owner.isOnline()) {
            Bukkit.getMobGoals().addGoal(pip, 0, new PipFollowOwnerGoal(pip, owner));
        }
    }

    public void installWander(Allay pip, Location origin) {
        if (pip == null) {
            return;
        }
        pip.setAI(true);
        pip.setGravity(false);
        pip.setCollidable(true);
        Bukkit.getMobGoals().removeAllGoals(pip);
        Bukkit.getMobGoals().addGoal(pip, 0, new PipWanderGoal(pip, origin));
    }

    public void updateSmoothFollow(Allay pip, Player owner) {
        if (pip == null || owner == null || !owner.isOnline()) {
            return;
        }
        pip.setAI(true);
        pip.setGravity(false);
        pip.setCollidable(true);

        Location ownerLocation = owner.getLocation();
        Location target = ownerLocation.clone().add(
                Math.cos((System.currentTimeMillis() / 750.0D)) * 2.0D,
                1.5D,
                Math.sin((System.currentTimeMillis() / 750.0D)) * 2.0D);
        double distance = pip.getLocation().distanceSquared(target);

        if (distance > 400.0D) {
            pip.teleport(target);
            return;
        }

        Vector dir = target.toVector().subtract(pip.getLocation().toVector());
        if (dir.lengthSquared() > 0.01D) {
            dir.normalize().multiply(0.15D);
            Vector bob = new Vector(0.0D, Math.sin(System.currentTimeMillis() / 200.0D) * 0.02D, 0.0D);
            pip.setVelocity(pip.getVelocity().multiply(0.45D).add(dir).add(bob));
        }

        pip.lookAt(owner.getEyeLocation(), 30.0F, 30.0F);
    }

    public void clear(Allay pip) {
        if (pip == null) {
            return;
        }
        Bukkit.getMobGoals().removeAllGoals(pip);
        pip.setAI(false);
        pip.setGravity(true);
    }
}
