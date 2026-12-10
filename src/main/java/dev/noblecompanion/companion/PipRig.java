package dev.noblecompanion.companion;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.UUID;
import java.util.concurrent.ConcurrentHashMap;

import org.bukkit.Color;
import org.bukkit.Location;
import org.bukkit.Material;
import org.bukkit.Particle;
import org.bukkit.World;
import org.bukkit.entity.BlockDisplay;
import org.bukkit.entity.Display;
import org.bukkit.entity.Allay;
import org.bukkit.entity.ItemDisplay;
import org.bukkit.entity.Player;
import org.bukkit.inventory.ItemStack;
import org.bukkit.util.Transformation;
import org.joml.AxisAngle4f;
import org.joml.Quaternionf;
import org.joml.Vector3f;

/**
 * The visible body attached to Pip.
 *
 * <p>A Happy Ghast has fixed geometry and no animation API, so expression has to come from
 * somewhere else. Two techniques, both fully server-supported:
 *
 * <ol>
 *   <li><b>Rig parts</b> - {@link ItemDisplay} and {@link BlockDisplay} entities riding Pip,
 *       positioned as emissive sacs along her body and a tail. Displays interpolate their
 *       transform client-side, so a keyframe every few ticks becomes smooth motion without
 *       per-frame packets.</li>
 *   <li><b>Particles as accent</b> - not as the animation itself. Sparks on indignation,
 *       motes on joy, dust on fatigue. They decorate the rig; they do not replace it.</li>
 * </ol>
 *
 * <p>Every part is invulnerable, silent, non-collidable and removed with the companion. Nothing
 * here changes gameplay state - it is purely what the player sees.
 */
public final class PipRig {

    /** One animated body piece. */
    private static final class Part {
        private Display entity;
        private final Vector3f baseOffset;
        private final Vector3f baseScale;
        private final float emissive;

        private Part(Display entity, Vector3f baseOffset, Vector3f baseScale, float emissive) {
            this.entity = entity;
            this.baseOffset = baseOffset;
            this.baseScale = baseScale;
            this.emissive = emissive;
        }
    }

    private final Map<UUID, List<Part>> rigs = new ConcurrentHashMap<>();

    /**
     * Builds the rig for one companion.
     *
     * <p>Happy Ghasts have glowing sacs along their underside and a tail; those are the shapes
     * reproduced here, in her own colours (soft green-teal, matching her name tag gradient).
     */
    public void build(Player owner, Allay ghast) {
        remove(owner.getUniqueId());
        World world = ghast.getWorld();
        Location at = ghast.getLocation().add(0, 1.2, 0);
        List<Part> parts = new ArrayList<>();

        // Body sacs: three glowing pods along the underside, largest in the middle.
        float[][] sacs = {
                {0.0f, -0.15f, 0.72f, 0.34f},
                {-0.42f, -0.22f, 0.0f, 0.40f},
                {0.42f, -0.22f, 0.0f, 0.40f},
                {0.0f, -0.15f, -0.72f, 0.34f},
        };
        for (float[] sac : sacs) {
            ItemDisplay pod = world.spawn(at, ItemDisplay.class, display -> {
                display.setItemStack(new ItemStack(Material.GLOWSTONE));
                display.setBillboard(Display.Billboard.FIXED);
                display.setItemDisplayTransform(ItemDisplay.ItemDisplayTransform.FIXED);
                display.setInterpolationDuration(4);
                display.setInterpolationDelay(0);
                display.setViewRange(1.4F);
                makeDecor(display);
            });
            parts.add(new Part(pod, new Vector3f(sac[0], sac[1], sac[2]),
                    new Vector3f(sac[3], sac[3] * 0.8f, sac[3]), 1.0f));
        }

        // Tail: a thin slab that trails and swings.
        BlockDisplay tail = world.spawn(at, BlockDisplay.class, display -> {
            display.setBlock(Material.SEA_LANTERN.createBlockData());
            display.setBillboard(Display.Billboard.FIXED);
            display.setInterpolationDuration(3);
            display.setViewRange(1.2F);
            makeDecor(display);
        });
        parts.add(new Part(tail, new Vector3f(0.0f, -0.35f, -1.15f),
                new Vector3f(0.28f, 0.10f, 0.62f), 0.8f));

        rigs.put(owner.getUniqueId(), parts);
        apply(owner.getUniqueId(), ghast.getLocation());
    }

    private void makeDecor(Display display) {
        display.setInvulnerable(true);
        display.setPersistent(false);
        display.setSilent(true);
        display.setGravity(false);
        display.setShadowRadius(0.0F);
        display.setShadowStrength(0.0F);
    }

    /**
     * Applies an animation pose to every part.
     *
     * @param pose the sampled keyframe, or {@code null} to hold the rest pose
     */
    public void apply(UUID id, Location anchor) {
        apply(id, anchor, null);
    }

    public void apply(UUID id, Location anchor, PipAnimation.Pose pose) {
        List<Part> parts = rigs.get(id);
        if (parts == null || anchor == null || anchor.getWorld() == null) {
            return;
        }
        double px = pose == null ? 0.0 : pose.x();
        double py = pose == null ? 0.0 : pose.y();
        double pz = pose == null ? 0.0 : pose.z();
        float pitch = (float) Math.toRadians(pose == null ? 0.0 : pose.pitch());
        float yaw = (float) Math.toRadians(pose == null ? 0.0 : pose.yaw());
        float roll = (float) Math.toRadians(pose == null ? 0.0 : pose.roll());
        float scale = (float) (pose == null ? 1.0 : pose.scale());

        Quaternionf rotation = new Quaternionf()
                .rotateY(yaw)
                .rotateX(pitch)
                .rotateZ(roll);

        for (Part part : parts) {
            if (part.entity == null || !part.entity.isValid()) {
                continue;
            }
            Vector3f offset = new Vector3f(part.baseOffset).mul(scale);
            Vector3f world = new Vector3f(offset)
                    .rotateY((float) Math.toRadians(anchor.getYaw()));
            Location target = anchor.clone()
                    .add(world.x + px, world.y + py, world.z + pz);
            target.setYaw(anchor.getYaw());
            part.entity.teleport(target);

            float s = scale * part.emissive;
            part.entity.setTransformation(new Transformation(
                    new Vector3f(0.0f, 0.0f, 0.0f),
                    rotation,
                    new Vector3f(part.baseScale).mul(s),
                    new Quaternionf()));
        }
    }

    /** Particle accents that match the current clip. */
    public void accent(PipAnimation.Clip clip, Location at) {
        if (at.getWorld() == null) {
            return;
        }
        switch (clip) {
            case SHIVER -> at.getWorld().spawnParticle(Particle.SMOKE, at, 2, 0.25, 0.25, 0.25, 0.0);
            case SPIN_JOY -> at.getWorld().spawnParticle(Particle.HAPPY_VILLAGER, at, 5,
                    0.4, 0.4, 0.4, 0.0);
            case PUFF_UP -> at.getWorld().spawnParticle(Particle.ANGRY_VILLAGER, at, 4,
                    0.3, 0.3, 0.3, 0.0);
            case SAG_EXHAUSTED -> at.getWorld().spawnParticle(Particle.ASH, at, 2,
                    0.3, 0.2, 0.3, 0.0);
            case IDLE_ALERT, RIP_FLARE -> at.getWorld().spawnParticle(Particle.END_ROD, at, 2,
                    0.3, 0.3, 0.3, 0.0);
            case FLINCH -> at.getWorld().spawnParticle(Particle.CRIT, at, 6,
                    0.3, 0.3, 0.3, 0.0);
            default -> {
            }
        }
    }

    public void remove(UUID id) {
        List<Part> parts = rigs.remove(id);
        if (parts == null) {
            return;
        }
        for (Part part : parts) {
            if (part.entity != null && part.entity.isValid()) {
                part.entity.remove();
            }
        }
    }

    public void removeAll() {
        for (UUID id : List.copyOf(rigs.keySet())) {
            remove(id);
        }
    }

    /** Whether the rig exists and survived (used by the debug command). */
    public boolean present(UUID id) {
        List<Part> parts = rigs.get(id);
        return parts != null && parts.stream().anyMatch(p -> p.entity != null && p.entity.isValid());
    }

    /** Applies a base colour to the sacs, so Pip's glow can shift with her emotion. */
    public void tint(UUID id, float red, float green, float blue) {
        List<Part> parts = rigs.get(id);
        if (parts == null) {
            return;
        }
        for (Part part : parts) {
            if (part.entity instanceof ItemDisplay || part.entity instanceof BlockDisplay) {
                part.entity.setGlowColorOverride(Color.fromRGB(
                        (int) (red * 255), (int) (green * 255), (int) (blue * 255)));
            }
        }
    }
}
