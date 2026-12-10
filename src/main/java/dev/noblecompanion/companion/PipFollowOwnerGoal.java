package dev.noblecompanion.companion;

import java.util.EnumSet;

import org.bukkit.Bukkit;
import org.bukkit.Location;
import org.bukkit.NamespacedKey;
import org.bukkit.entity.Allay;
import org.bukkit.entity.Player;
import org.bukkit.util.Vector;

import com.destroystokyo.paper.entity.ai.Goal;
import com.destroystokyo.paper.entity.ai.GoalKey;
import com.destroystokyo.paper.entity.ai.GoalType;

/**
 * Smooth follow goal for Pip. It uses the Paper mob goal API instead of scheduler-driven teleport tricks.
 */
public final class PipFollowOwnerGoal implements Goal<Allay> {

    private final Allay pip;
    private final Player owner;
    private final GoalKey<Allay> key;
    private long tickCounter;

    public PipFollowOwnerGoal(Allay pip, Player owner) {
        this.pip = pip;
        this.owner = owner;
        this.key = GoalKey.of(Allay.class, new NamespacedKey("noblecompanion", "pip_follow_owner"));
    }

    @Override
    public boolean shouldActivate() {
        return owner != null
                && owner.isOnline()
                && pip != null
                && pip.isValid()
                && owner.getWorld().equals(pip.getWorld())
                && owner.getLocation().distanceSquared(pip.getLocation()) > 9.0D;
    }

    @Override
    public boolean shouldStayActive() {
        return owner != null && owner.isOnline() && pip != null && pip.isValid();
    }

    @Override
    public void start() {
        pip.setAI(true);
        pip.setGravity(false);
        pip.setCollidable(true);
        pip.getPathfinder().stopPathfinding();
    }

    @Override
    public void stop() {
        pip.getPathfinder().stopPathfinding();
    }

    @Override
    public void tick() {
        if (owner == null || !owner.isOnline() || pip == null || !pip.isValid()) {
            return;
        }
        tickCounter++;
        Location ownerLocation = owner.getLocation();
        double orbitAngle = tickCounter * 0.08D;
        Vector offset = new Vector(Math.cos(orbitAngle) * 2.0D, 1.5D, Math.sin(orbitAngle) * 2.0D);
        Location target = ownerLocation.clone().add(offset);
        double distance = pip.getLocation().distanceSquared(target);

        if (distance > 400.0D) {
            pip.teleport(target);
            return;
        }

        pip.lookAt(owner.getEyeLocation(), 30.0F, 30.0F);
        if (distance <= 225.0D) {
            pip.getPathfinder().moveTo(target, 1.2D);
        } else {
            pip.getPathfinder().moveTo(target, 1.8D);
        }

        if (distance > 900.0D) {
            pip.teleport(target);
        }
    }

    @Override
    public GoalKey<Allay> getKey() {
        return key;
    }

    @Override
    public EnumSet<GoalType> getTypes() {
        return EnumSet.of(GoalType.MOVE, GoalType.LOOK);
    }
}
