package dev.noblecompanion.companion;

import java.util.EnumSet;
import java.util.Random;

import org.bukkit.Location;
import org.bukkit.NamespacedKey;
import org.bukkit.entity.Allay;
import org.bukkit.util.Vector;

import com.destroystokyo.paper.entity.ai.Goal;
import com.destroystokyo.paper.entity.ai.GoalKey;
import com.destroystokyo.paper.entity.ai.GoalType;

/**
 * Wander goal used when Pip is set to drift around the owner.
 */
public final class PipWanderGoal implements Goal<Allay> {

    private final Allay pip;
    private final Location origin;
    private final GoalKey<Allay> key;
    private final Random random = new Random();
    private long cooldown;

    public PipWanderGoal(Allay pip, Location origin) {
        this.pip = pip;
        this.origin = origin == null ? pip.getLocation() : origin.clone();
        this.key = GoalKey.of(Allay.class, new NamespacedKey("noblecompanion", "pip_wander"));
    }

    @Override
    public boolean shouldActivate() {
        return pip != null && pip.isValid() && origin != null;
    }

    @Override
    public boolean shouldStayActive() {
        return shouldActivate();
    }

    @Override
    public void start() {
        pip.setAI(true);
        pip.setGravity(false);
        pip.setCollidable(true);
    }

    @Override
    public void stop() {
        pip.getPathfinder().stopPathfinding();
    }

    @Override
    public void tick() {
        if (cooldown-- > 0L) {
            return;
        }
        cooldown = 80L;
        double offsetX = (random.nextDouble() - 0.5D) * 8.0D;
        double offsetZ = (random.nextDouble() - 0.5D) * 8.0D;
        double offsetY = 0.75D + (random.nextDouble() * 1.25D);
        Location target = origin.clone().add(offsetX, offsetY, offsetZ);
        pip.getPathfinder().moveTo(target, 1.0D);
        Vector lookTarget = new Vector(target.getX(), target.getY(), target.getZ());
        pip.lookAt(target, 15.0F, 15.0F);
        pip.setVelocity(pip.getVelocity().multiply(0.5D).add(lookTarget.normalize().multiply(0.10D)));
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
