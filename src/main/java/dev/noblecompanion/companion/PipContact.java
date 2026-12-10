package dev.noblecompanion.companion;

import java.util.Map;
import java.util.UUID;
import java.util.concurrent.ConcurrentHashMap;

import org.bukkit.World;
import org.bukkit.entity.Entity;
import org.bukkit.entity.Mob;
import org.bukkit.entity.Monster;
import org.bukkit.entity.Player;

import dev.noblecompanion.NobleCompanion;

/**
 * Pip's contact memory: every right-click counts, and each one means something.
 *
 * <p>A player can right-click her endlessly. Treating each click as an isolated event gives the
 * same line forever; instead every click accumulates into a record here, and her reaction is read
 * from that record <em>plus</em> her drives <em>plus</em> the world condition at the moment of the
 * click. The same click therefore means completely different things:
 *
 * <pre>
 *   click 1, calm, trusted        -> pleased
 *   click 30 in one minute        -> pestered, then genuinely angry
 *   click while the owner bleeds  -> urgent; she pushes them toward the wound
 *   click in a cave at night      -> she hushes them
 *   click right after a level-up  -> proud
 *   click while she is exhausted  -> flinches
 * </pre>
 *
 * <p>Nothing here is random. The reaction is resolved over a condition matrix, then expressed
 * through her drives so the words and the body match the moment.
 */
public final class PipContact {

    /** What a click meant. */
    public enum Reaction {
        PLEASED, STARTLED, SHY, URGENT, HUSH, TENDER, PROUD,
        PESTERED, PUSHED, SNAPPED, RECOIL,
        EXHAUSTED_FLINCH, ASLEEP_HUSH, AFK_SIGH, SOULBOND, GIFT_GLAD
    }

    /** A reaction plus the drive changes it makes.
     *
     * <p>Public so {@code CompanionManager} can read the dialogue key when presenting it; the
     * record itself stays immutable and is only ever handed out by {@link #spec}.
     */
    public record ReactionSpec(Reaction reaction, String dialogue, String meaning, double cooldown,
                               double attachment, double irritation, double patience,
                               double confidence, double vigilance, double attention) {
    }

    private static final Map<Reaction, ReactionSpec> SPECS = new ConcurrentHashMap<>();

    static {
        spec(Reaction.PLEASED, "right_click", "happy to be noticed", 0.0,
                0.06, -0.02, 0.0, 0.0, 0.0, -0.12);
        spec(Reaction.STARTLED, "right_click", "not expecting it", 0.0,
                0.04, 0.0, 0.0, 0.0, 0.06, -0.08);
        spec(Reaction.SHY, "right_click", "embarrassed by the attention", 0.0,
                0.05, 0.0, 0.0, -0.03, 0.0, -0.10);
        spec(Reaction.URGENT, "critical_mobs", "there is no time for this", 0.0,
                0.0, 0.04, 0.0, 0.0, 0.0, 0.0);
        spec(Reaction.HUSH, "idle", "keep quiet, something is listening", 2.0,
                0.0, 0.05, 0.0, 0.0, 0.05, 0.0);
        spec(Reaction.TENDER, "critical_alone", "she takes the touch as comfort", 3.0,
                0.08, 0.0, 0.0, 0.0, 0.0, 0.0);
        spec(Reaction.PROUD, "job_level_up", "she thinks she is being congratulated", 5.0,
                0.05, 0.0, 0.0, 0.10, 0.0, 0.0);
        spec(Reaction.PESTERED, "idle", "being poked too often", 1.5,
                0.0, 0.10, -0.12, 0.0, 0.0, 0.02);
        spec(Reaction.PUSHED, "idle", "this has gone past teasing", 3.0,
                -0.04, 0.18, -0.20, 0.0, 0.0, 0.0);
        spec(Reaction.SNAPPED, "critical_alone", "she has had enough", 8.0,
                -0.10, 0.30, -0.30, 0.05, 0.0, 0.0);
        spec(Reaction.RECOIL, "idle", "she wants distance", 2.0,
                -0.06, 0.14, 0.0, 0.0, 0.0, 0.0);
        spec(Reaction.EXHAUSTED_FLINCH, "exhausted_sprint", "she has nothing left", 0.0,
                0.0, 0.06, 0.0, 0.0, 0.0, 0.0);
        spec(Reaction.ASLEEP_HUSH, "idle", "the owner is asleep", 4.0,
                0.0, 0.02, 0.0, 0.0, 0.0, 0.04);
        spec(Reaction.AFK_SIGH, "idle", "talking to someone who is not there", 8.0,
                0.0, 0.0, 0.02, 0.0, 0.0, 0.06);
        spec(Reaction.SOULBOND, "soulbond_rare", "the touch means something more", 90.0,
                0.16, 0.0, 0.0, 0.06, 0.0, 0.0);
        spec(Reaction.GIFT_GLAD, "right_click", "she thinks the click is thanks", 20.0,
                0.10, 0.0, 0.0, 0.04, 0.0, 0.0);
    }

    private static void spec(Reaction reaction, String dialogue, String meaning, double cooldown,
                             double attachment, double irritation, double patience,
                             double confidence, double vigilance, double attention) {
        SPECS.put(reaction, new ReactionSpec(reaction, dialogue, meaning, cooldown,
                attachment, irritation, patience, confidence, vigilance, attention));
    }

    /** Everything she remembers about being touched. */
    private static final class Record {
        private int total;
        private final long[] recent = new long[64];
        private int recentCount;
        private long lastClick;
        private int duringAnnoyance;

        private double spamRate(long now) {
            int inWindow = 0;
            for (int i = 0; i < recentCount; i++) {
                if (now - recent[i] <= 8000L) {
                    inWindow++;
                }
            }
            return inWindow / 8.0D;
        }

        private void record(long now) {
            total++;
            if (recentCount < recent.length) {
                recent[recentCount++] = now;
            } else {
                System.arraycopy(recent, 1, recent, 0, recent.length - 1);
                recent[recent.length - 1] = now;
            }
            lastClick = now;
        }

        private double secondsSince(long now) {
            return lastClick == 0L ? 999.0D : (now - lastClick) / 1000.0D;
        }
    }

    private final NobleCompanion plugin;
    private final Map<UUID, Record> records = new ConcurrentHashMap<>();
    private final Map<UUID, Map<Reaction, Long>> lastFired = new ConcurrentHashMap<>();
    private final Map<UUID, Reaction> lastReaction = new ConcurrentHashMap<>();
    private final Map<UUID, Long> nextGeneratable = new ConcurrentHashMap<>();

    /**
     * Generation cost per click.
     *
     * <p>Each spoken line costs a real model forward pass - roughly 130-190 ms on the host GPU and
     * several seconds on CPU. Firing one per click lets a player holding right-click pin the
     * server thread, so clicks are rate-limited: a click during cooldown still *counts* in her
     * contact memory and still gets a body reaction, but reuses the last line instead of running
     * the model again. That keeps her responsive without letting her be farmed for compute.
     */
    private static final long GENERATION_COOLDOWN_MS = 3_000L;
    private int lastCachedCount;
    private final Map<UUID, String> cachedLine = new ConcurrentHashMap<>();

    public PipContact(NobleCompanion plugin) {
        this.plugin = plugin;
    }

    /** The world at the instant of contact. */
    public record Context(double ownerHealth, boolean underAttack, boolean bleeding,
                          boolean plagued, boolean drowning, boolean underground,
                          boolean dark, boolean night, int mobsNearby,
                          boolean sleeping, boolean afk, boolean leveledUp,
                          boolean gifted) {
    }

    public Context sense(Player player) {
        World world = player.getWorld();
        double max = player.getMaxHealth();
        double health = max <= 0 ? 1.0D : player.getHealth() / max;
        int mobs = 0;
        boolean targeted = false;
        for (Entity entity : player.getNearbyEntities(12, 8, 12)) {
            if (entity instanceof Monster monster) {
                mobs++;
                if (entity instanceof Mob mob && player.equals(mob.getTarget())) {
                    targeted = true;
                }
            }
        }
        int light = Math.max(world.getBlockAt(player.getLocation()).getLightFromSky(),
                player.getLocation().getBlock().getLightFromBlocks());
        boolean night = !(world.getTime() >= 0 && world.getTime() < 12300);
        return new Context(health, targeted, health < 0.35D, false, player.getRemainingAir() < 60,
                player.getLocation().getBlockY() < 55, light < 6, night, mobs,
                player.isSleeping(), false, false, false);
    }

    /** Resolves what this click means. */
    public Reaction choose(Player player, Context ctx, double irritation, double fatigue,
                           double patience, double attachment, double attention) {
        UUID id = player.getUniqueId();
        Record record = records.computeIfAbsent(id, key -> new Record());
        long now = System.currentTimeMillis();
        record.record(now);
        Map<Reaction, Long> fired = lastFired.computeIfAbsent(id, key -> new ConcurrentHashMap<>());

        java.util.function.Predicate<Reaction> available = reaction ->
                now - fired.getOrDefault(reaction, -999_999L) >= (long) (SPECS.get(reaction).cooldown() * 1000);

        double rate = record.spamRate(now);
        double since = record.secondsSince(now);

        Reaction chosen;
        if (ctx.drowning() || ctx.underAttack()) {
            chosen = Reaction.URGENT;
        } else if (ctx.bleeding() && available.test(Reaction.URGENT)) {
            chosen = Reaction.URGENT;
        } else if (ctx.plagued() && available.test(Reaction.TENDER)) {
            chosen = Reaction.TENDER;
        } else if ((ctx.underground() || ctx.dark() || ctx.night()) && ctx.mobsNearby() > 0
                && available.test(Reaction.HUSH)) {
            chosen = Reaction.HUSH;
        } else if (fatigue >= 0.85D) {
            chosen = Reaction.EXHAUSTED_FLINCH;
        } else if (ctx.sleeping()) {
            chosen = Reaction.ASLEEP_HUSH;
        } else if (ctx.afk() && available.test(Reaction.AFK_SIGH)) {
            chosen = Reaction.AFK_SIGH;
        } else if (attachment >= 0.85D && patience >= 0.5D && record.total >= 40
                && available.test(Reaction.SOULBOND)) {
            chosen = Reaction.SOULBOND;
        } else if (ctx.leveledUp() && available.test(Reaction.PROUD)) {
            chosen = Reaction.PROUD;
        } else if (ctx.gifted() && available.test(Reaction.GIFT_GLAD)) {
            chosen = Reaction.GIFT_GLAD;
        } else if (rate >= 1.2D) {
            record.duringAnnoyance++;
            // While a stronger reaction cools down she keeps pushing back rather than softening:
            // sustained spamming must read as a continuous angry state.
            chosen = available.test(Reaction.SNAPPED) ? Reaction.SNAPPED : Reaction.PUSHED;
        } else if (rate >= 0.6D) {
            chosen = available.test(Reaction.PUSHED) ? Reaction.PUSHED : Reaction.PESTERED;
        } else if (rate >= 0.25D) {
            chosen = available.test(Reaction.PESTERED) ? Reaction.PESTERED : Reaction.RECOIL;
        } else if (record.total > 8 && since < 1.0D) {
            chosen = available.test(Reaction.RECOIL) ? Reaction.RECOIL : Reaction.PESTERED;
        } else if (record.duringAnnoyance >= 3 && available.test(Reaction.RECOIL)) {
            chosen = Reaction.RECOIL;
        } else if (since < 2.0D && available.test(Reaction.SHY)) {
            chosen = Reaction.SHY;
        } else if (attention >= 0.7D) {
            chosen = Reaction.PLEASED;
        } else {
            chosen = Reaction.STARTLED;
        }

        fired.put(chosen, now);
        lastReaction.put(id, chosen);
        plugin.getLogger().fine("Pip contact: " + chosen + " (" + SPECS.get(chosen).meaning()
                + ") total=" + record.total + " rate=" + String.format("%.2f", rate));
        return chosen;
    }

    public ReactionSpec spec(Reaction reaction) {
        return SPECS.get(reaction);
    }

    public int totalClicks(Player player) {
        Record record = records.get(player.getUniqueId());
        return record == null ? 0 : record.total;
    }

    /**
     * Whether a new line should be generated, or the previous one reused.
     *
     * @return true when the model may run for this click
     */
    public boolean mayGenerate(Player player) {
        long now = System.currentTimeMillis();
        long readyAt = nextGeneratable.getOrDefault(player.getUniqueId(), 0L);
        if (now < readyAt) {
            return false;
        }
        nextGeneratable.put(player.getUniqueId(), now + GENERATION_COOLDOWN_MS);
        return true;
    }

    /** Remaining cooldown, for the action-bar hint. */
    public long cooldownRemaining(Player player) {
        long readyAt = nextGeneratable.getOrDefault(player.getUniqueId(), 0L);
        return Math.max(0L, readyAt - System.currentTimeMillis());
    }

    public void cacheLine(Player player, String line) {
        if (line != null && !line.isBlank()) {
            cachedLine.put(player.getUniqueId(), line);
        }
    }

    public String cachedLine(Player player) {
        return cachedLine.get(player.getUniqueId());
    }

    public double spamRate(Player player) {
        Record record = records.get(player.getUniqueId());
        return record == null ? 0.0D : record.spamRate(System.currentTimeMillis());
    }

    public String describe(Player player) {
        Record record = records.get(player.getUniqueId());
        if (record == null) {
            return "never touched";
        }
        Reaction last = lastReaction.get(player.getUniqueId());
        return String.format("%d touches, %.2f/s, last=%s", record.total,
                record.spamRate(System.currentTimeMillis()), last);
    }

    public void forget(UUID id) {
        records.remove(id);
        lastFired.remove(id);
        lastReaction.remove(id);
        cachedLine.remove(id);
        nextGeneratable.remove(id);
    }

    public void clear() {
        records.clear();
        lastFired.clear();
        lastReaction.clear();
        cachedLine.clear();
        nextGeneratable.clear();
    }
}
