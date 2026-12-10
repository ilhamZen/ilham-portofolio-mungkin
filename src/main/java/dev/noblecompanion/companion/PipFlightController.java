package dev.noblecompanion.companion;

import java.util.Map;
import java.util.Random;
import java.util.UUID;
import java.util.concurrent.ConcurrentHashMap;

import org.bukkit.Location;
import org.bukkit.entity.Allay;
import org.bukkit.entity.Player;
import org.bukkit.util.Vector;

/**
 * Pip's flight. A physics-free steering controller that produces smooth, organic movement.
 *
 * <h2>Why not setVelocity(multiply(0.72)) every two ticks</h2>
 * The previous movement damped the velocity by a constant factor each tick and re-aimed at the
 * owner's feet. That is a spring with no notion of speed, so Pip either crawled or jittered,
 * snapped between targets, and never flew anywhere with intent. It also fought itself: the
 * damping and the steering were applied in the same step, so the sum was neither.
 *
 * <p>This controller instead maintains:
 * <ul>
 *   <li><b>velocity</b> integrated toward a target with a speed limit and acceleration limit,
 *       so turns are arcs rather than corners;</li>
 *   <li><b>a goal</b> that moves with Pip's intent - trailing the owner, holding an orbit,
 *       darting to a hurt player, bolting away from danger;</li>
 *   <li><b>idle life</b> - a slow sine weave plus a gentle bob, so a stationary Pip still
 *       breathes instead of hanging perfectly still like a dropped entity.</li>
 * </ul>
 *
 * <p>Everything is deterministic per player except the idle weave phase, so two Pips in the
 * same world do not fly in lockstep.
 */
public final class PipFlightController {

    /** What Pip is trying to do. Movement is the outer expression of the brain's decision. */
    public enum Intent {
        /** Trailing the owner at a comfortable distance. */
        FOLLOW,
        /** Holding an orbit while the owner stands still. */
        ORBIT,
        /** Flitting around within a small radius. */
        WANDER,
        /** Frozen in place - the owner asked Pip to stay. */
        HOLD,
        /** Darting to the owner urgently (someone is bleeding). */
        ALERT,
        /** Hovering close and low, guarding a hurt owner. */
        PROTECT,
        /** Backing away from a threat, keeping the owner between itself and the danger. */
        RETREAT,
        /** Circling the owner's head, delighted. */
        PLAY,
        /** Slow, drooping drift - low trust or exhaustion. */
        DEJECTED
    }

    private static final double MAX_TURN_RATE = 0.30D;
    private static final double TICK_SCALE = 2.0D;   // the manager ticks every 2 game ticks

    private final Map<UUID, State> states = new ConcurrentHashMap<>();
    private final Random random = new Random();

    private static final class State {
        private Vector velocity = new Vector();
        private Vector goal = null;
        private double orbitPhase;
        private double weavePhase;
        private long lastSeenMillis;
        private Intent intent = Intent.FOLLOW;
        private int sameIntentTicks;
        private double headingYaw;
    }

    /** Advances one player's Pip by one manager tick. */
    public void tick(Allay ghast, Player owner, Intent intent, double speed, double followDistance) {
        if (ghast == null || owner == null || !ghast.isValid()) {
            return;
        }
        State s = states.computeIfAbsent(owner.getUniqueId(), id -> {
            State fresh = new State();
            fresh.orbitPhase = random.nextDouble() * Math.PI * 2.0D;
            fresh.weavePhase = random.nextDouble() * Math.PI * 2.0D;
            fresh.headingYaw = owner.getLocation().getYaw();
            return fresh;
        });
        long now = System.currentTimeMillis();
        double dt = s.lastSeenMillis == 0L ? TICK_SCALE : Math.min(10.0D, (now - s.lastSeenMillis) / 50.0D);
        s.lastSeenMillis = now;

        if (intent != s.intent) {
            s.sameIntentTicks = 0;
            s.intent = intent;
        } else {
            s.sameIntentTicks++;
        }

        Location ghastLoc = ghast.getLocation();
        Location ownerLoc = owner.getLocation();
        if (!ownerLoc.getWorld().equals(ghastLoc.getWorld())) {
            // Different worlds: the manager handles respawn; never steer across worlds.
            return;
        }

        // ---- choose a goal ------------------------------------------------------------
        double distance = ghastLoc.distance(ownerLoc);
        Vector goal = goalFor(intent, s, owner, ownerLoc, ghastLoc, distance, followDistance);

        // ---- smooth the goal so the target does not teleport each tick -----------------
        if (s.goal == null) {
            s.goal = goal.clone();
        } else {
            // Exponential smoothing: the goal chases the raw target, which removes the
            // per-tick snapping that made Pip twitch whenever the owner strafed.
            s.goal.add(goal.clone().subtract(s.goal).multiply(Math.min(1.0D, 0.18D * dt)));
        }

        // ---- steering ------------------------------------------------------------------
        Vector toGoal = s.goal.clone().subtract(ghastLoc.toVector());
        double goalDistance = toGoal.length();

        Vector desired = new Vector();
        if (intent != Intent.HOLD && goalDistance > 0.05D) {
            // Arrive behaviour: full speed far away, easing in near the goal. Without the
            // square root Pip overshoots and oscillates around the owner forever.
            double slowdown = Math.min(1.0D, Math.sqrt(goalDistance / Math.max(0.5D, followDistance)));
            // Catch-up term. The configured speed is a cruising speed, not a ceiling: an owner
            // running at ~0.25 blocks/tick would otherwise outrun Pip entirely.
            double catchUp = Math.min(2.4D, Math.max(1.0D, goalDistance / Math.max(1.0D, followDistance)));

            // Long-range recovery. After a respawn or a /tp the owner can be 50+ blocks away.
            // Teleporting there would be visible and jarring, so instead the catch-up scales
            // with distance: a sprint that closes the gap in a few seconds, always in a straight
            // visible line. The curve is capped so she never crosses the map in one tick.
            if (goalDistance > 16.0D) {
                catchUp = Math.min(4.5D, 2.4D + (goalDistance - 16.0D) * 0.10D);
            }
            desired = toGoal.clone().normalize().multiply(speed * slowdown * catchUp);
        }

        // ---- idle life -----------------------------------------------------------------
        if (intent != Intent.HOLD) {
            s.weavePhase += 0.035D * dt;
            s.orbitPhase += 0.02D * dt;
            double weave = Math.sin(s.weavePhase) * 0.012D;
            double bob = Math.sin(s.weavePhase * 1.7D) * 0.008D;
            // Weave perpendicular to the direction of travel so it reads as a glide, not a wobble.
            Vector side = desired.lengthSquared() > 1.0E-4D
                    ? new Vector(-desired.getZ(), 0.0D, desired.getX()).normalize()
                    : new Vector(Math.cos(s.orbitPhase), 0.0D, Math.sin(s.orbitPhase));
            desired.add(side.multiply(weave));
            desired.setY(desired.getY() + bob);
        }

        // ---- accelerate toward the desired velocity, limited by turn rate ---------------
        Vector delta = desired.clone().subtract(s.velocity);
        double maxDelta = MAX_TURN_RATE * dt;
        if (delta.lengthSquared() > maxDelta * maxDelta) {
            delta.normalize().multiply(maxDelta);
        }
        s.velocity.add(delta);

        // Clamp to the intent's speed so nothing accumulates into a launch. The ceiling has
        // to allow the catch-up term, or the clamp silently undoes it.
        double maxSpeed = intent == Intent.HOLD ? 0.02D : speed * 5.0D;
        if (s.velocity.lengthSquared() > maxSpeed * maxSpeed) {
            s.velocity.normalize().multiply(maxSpeed);
        }

        // ---- hard safety ------------------------------------------------------------------
        // A ghast that is being steered must never be allowed to fall out of the world.
        if (ghastLoc.getY() < ownerLoc.getY() - 12.0D) {
            Vector up = new Vector(0.0D, 0.12D, 0.0D);
            s.velocity.add(up);
        }
        if (ghastLoc.getY() > ownerLoc.getY() + 18.0D && s.velocity.getY() > 0.0D) {
            s.velocity.setY(s.velocity.getY() * -0.3D);
        }

        ghast.setVelocity(s.velocity);

        // ---- look -----------------------------------------------------------------------
        // Look where Pip is going when moving, at the owner's face when hovering.
        Location look = s.velocity.lengthSquared() > 0.004D
                ? ghastLoc.clone().add(s.velocity.clone().multiply(6.0D))
                : owner.getEyeLocation();
        if (intent == Intent.PROTECT || intent == Intent.ALERT) {
            look = owner.getEyeLocation();
        }
        face(ghast, s, look, dt);
    }

    private Vector goalFor(Intent intent, State s, Player owner, Location ownerLoc, Location ghastLoc,
                           double distance, double followDistance) {
        switch (intent) {
            case HOLD -> {
                return ghastLoc.toVector();
            }
            case ORBIT -> {
                double radius = Math.max(1.8D, followDistance * 0.75D);
                return ownerLoc.clone().add(
                        Math.cos(s.orbitPhase) * radius,
                        1.5D + Math.sin(s.orbitPhase * 1.3D) * 0.35D,
                        Math.sin(s.orbitPhase) * radius).toVector();
            }
            case WANDER -> {
                double radius = Math.max(2.5D, followDistance * 1.6D);
                // A slow lissajous keeps the drift organic instead of a random re-roll.
                return ownerLoc.clone().add(
                        Math.cos(s.orbitPhase * 0.7D) * radius,
                        1.2D + Math.sin(s.orbitPhase * 1.1D) * 0.8D,
                        Math.sin(s.orbitPhase * 0.9D) * radius).toVector();
            }
            case ALERT -> {
                // Come to the owner's side, slightly ahead, at chest height.
                Vector facing = owner.getLocation().getDirection().setY(0.0D);
                if (facing.lengthSquared() < 0.01D) {
                    facing = new Vector(0.0D, 0.0D, 1.0D);
                }
                return ownerLoc.clone().add(facing.normalize().multiply(1.4D)).add(0.0D, 1.2D, 0.0D)
                        .toVector();
            }
            case PROTECT -> {
                // Hover directly between harm and the owner: low, close, in front.
                Vector facing = owner.getLocation().getDirection().setY(0.0D);
                if (facing.lengthSquared() < 0.01D) {
                    facing = new Vector(0.0D, 0.0D, 1.0D);
                }
                return ownerLoc.clone().add(facing.normalize().multiply(1.0D)).add(0.0D, 0.9D, 0.0D)
                        .toVector();
            }
            case RETREAT -> {
                // Back off along the line from the owner, but stay within eyesight.
                Vector away = ghastLoc.toVector().subtract(ownerLoc.toVector()).setY(0.0D);
                if (away.lengthSquared() < 0.01D) {
                    away = new Vector(1.0D, 0.0D, 0.0D);
                }
                double clamp = Math.min(7.0D, Math.max(4.0D, followDistance * 2.0D));
                return ownerLoc.clone().add(away.normalize().multiply(clamp)).add(0.0D, 2.2D, 0.0D)
                        .toVector();
            }
            case PLAY -> {
                double radius = Math.max(1.2D, followDistance * 0.45D);
                return ownerLoc.clone().add(
                        Math.cos(s.orbitPhase * 2.4D) * radius,
                        1.8D + Math.sin(s.orbitPhase * 3.1D) * 0.5D,
                        Math.sin(s.orbitPhase * 2.4D) * radius).toVector();
            }
            case DEJECTED -> {
                // Trails lower and further back than a healthy follow.
                Vector behind = ownerLoc.toVector().subtract(ghastLoc.toVector()).setY(0.0D);
                if (behind.lengthSquared() < 0.01D) {
                    behind = new Vector(1.0D, 0.0D, 0.0D);
                }
                return ownerLoc.clone().subtract(behind.normalize().multiply(0.0D))
                        .add(behind.clone().normalize().multiply(-0.5D))
                        .add(0.0D, 0.45D, 0.0D)
                        .toVector();
            }
            case FOLLOW -> {
                if (distance > followDistance) {
                    // Aim at a point slightly above and beside the owner's head so Pip does not
                    // clip through the player when arriving.
                    return ownerLoc.clone().add(0.0D, 1.9D, 0.0D).toVector();
                }
                // Close enough: hold a lazy orbit so Pip is not a static balloon.
                double radius = Math.max(1.6D, followDistance * 0.6D);
                return ownerLoc.clone().add(
                        Math.cos(s.orbitPhase * 0.8D) * radius,
                        1.6D + Math.sin(s.orbitPhase) * 0.25D,
                        Math.sin(s.orbitPhase * 0.8D) * radius).toVector();
            }
            default -> {
                return ownerLoc.clone().add(0.0D, 1.9D, 0.0D).toVector();
            }
        }
    }

    /**
     * Turns Pip toward a point with a limited yaw rate.
     *
     * <p>setRotation(Entity) applied every tick makes a ghast snap instantly, which reads as a
     * rendering glitch. A limited rate reads as a creature noticing something.
     */
    private void face(Allay ghast, State s, Location look, double dt) {
        Location from = ghast.getLocation();
        double dx = look.getX() - from.getX();
        double dy = look.getY() - from.getY();
        double dz = look.getZ() - from.getZ();
        double horizontal = Math.sqrt(dx * dx + dz * dz);
        if (horizontal < 1.0E-3D) {
            return;
        }
        double targetYaw = Math.toDegrees(Math.atan2(-dx, dz));
        double targetPitch = Math.toDegrees(-Math.atan2(dy, horizontal));
        double yawDelta = wrapDegrees(targetYaw - s.headingYaw);
        double maxTurn = 18.0D * dt;
        s.headingYaw = wrapDegrees(s.headingYaw + Math.max(-maxTurn, Math.min(maxTurn, yawDelta)));
        float oldPitch = from.getPitch();
        float newPitch = (float) (oldPitch + Math.max(-maxTurn, Math.min(maxTurn, targetPitch - oldPitch)));
        from.setYaw((float) s.headingYaw);
        from.setPitch(newPitch);
        ghast.teleport(from);
    }

    private static double wrapDegrees(double angle) {
        double a = angle % 360.0D;
        if (a >= 180.0D) {
            a -= 360.0D;
        }
        if (a < -180.0D) {
            a += 360.0D;
        }
        return a;
    }

    /** Called when a companion despawns or its owner leaves. */
    public void forget(UUID ownerId) {
        states.remove(ownerId);
    }

    public void clear() {
        states.clear();
    }

    /** Exposed for {@code /pip why}: what Pip's body is currently doing. */
    public String describe(UUID ownerId) {
        State s = states.get(ownerId);
        if (s == null) {
            return "unmoving";
        }
        return s.intent.name().toLowerCase(java.util.Locale.ROOT)
                + String.format(" (%.3f blocks/tick)", s.velocity.length());
    }
}
