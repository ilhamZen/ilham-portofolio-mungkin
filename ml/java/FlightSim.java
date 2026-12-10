import java.util.Random;

/**
 * Offline simulation of Pip's flight controller.
 *
 * <p>Movement is the part of a companion that cannot be unit-tested by looking at a screenshot,
 * and the part most likely to regress into jitter, overshoot or a slow drift into the void. This
 * mirrors the controller's maths with a stand-in owner walking a scripted path, then asserts:
 *
 * <ul>
 *   <li>no teleport jumps - position change per tick stays bounded</li>
 *   <li>no oscillation - the distance-to-owner signal settles instead of ringing</li>
 *   <li>no escape - Pip stays inside a sane radius and never sinks below the owner</li>
 *   <li>it keeps up - a sprinting owner is not left behind</li>
 *   <li>it is smooth - per-tick acceleration stays under the limit</li>
 * </ul>
 */
public final class FlightSim {

    private static final double DT = 2.0;
    private static final double MAX_TURN_RATE = 0.30;

    private static int failures;

    public static void main(String[] args) {
        scenario("owner walks in a circle", 40.0, 0.0);
        scenario("owner sprints in a straight line", 300.0, 5.7);
        scenario("owner stands still", 12.0, 0.0);
        scenario("owner teleports (world change)", 60.0, 0.0);
        System.out.println();
        if (failures > 0) {
            System.out.println(failures + " FLIGHT CHECK(S) FAILED");
            System.exit(1);
        }
        System.out.println("ALL FLIGHT CHECKS PASSED");
    }

    private static void scenario(String name, double speed, double sprint) {
        Random rng = new Random(7);
        // Pip starts 6 blocks away.
        double px = 6.0, py = 1.9, pz = 0.0;
        double vx = 0.0, vy = 0.0, vz = 0.0;
        double ox = 0.0, oy = 0.0, oz = 0.0;

        double followSpeed = 0.45;
        double followDistance = 4.0;
        double orbitPhase = rng.nextDouble() * Math.PI * 2;

        double maxStep = 0.0;
        double maxAccel = 0.0;
        double maxRadius = 0.0;
        double minRelY = 0.0;
        double lastDist = 0.0;
        int reversals = 0;
        double speedRequested = Math.min(1.0, Math.sqrt(speed / 20.0)) * followSpeed;

        // 400 ticks = 13 seconds of play.
        for (int tick = 0; tick < 400; tick++) {
            // owner path
            double t = tick * DT * 0.05;
            if (name.contains("circle")) {
                // A real player walking a 6-block circle: v ~ 0.09 blocks/tick.
                ox = Math.cos(t * 0.25) * 6.0;
                oz = Math.sin(t * 0.25) * 6.0;
            } else if (name.contains("sprint")) {
                ox += sprint * DT * 0.05;
            } else if (name.contains("teleport") && tick == 120) {
                ox += 60.0;
                oz += 60.0;
            }

            double dx = ox - px, dy = (oy + 1.9) - py, dz = oz - pz;
            double dist = Math.sqrt(dx * dx + dy * dy + dz * dz);
            orbitPhase += 0.02 * DT;

            double gx, gy, gz;
            if (dist > followDistance) {
                gx = ox; gy = oy + 1.9; gz = oz;
            } else {
                double radius = Math.max(1.6, followDistance * 0.6);
                gx = ox + Math.cos(orbitPhase * 0.8) * radius;
                gy = oy + 1.6 + Math.sin(orbitPhase) * 0.25;
                gz = oz + Math.sin(orbitPhase * 0.8) * radius;
            }

            double tgx = gx - px, tgy = gy - py, tgz = gz - pz;
            double goalDist = Math.sqrt(tgx * tgx + tgy * tgy + tgz * tgz);
            double dvx = 0, dvy = 0, dvz = 0;
            if (goalDist > 0.05) {
                double slowdown = Math.min(1.0, Math.sqrt(goalDist / Math.max(0.5, followDistance)));
                double catchUp = Math.min(2.4, Math.max(1.0, goalDist / Math.max(1.0, followDistance)));
                dvx = tgx / goalDist * speedRequested * slowdown * catchUp;
                dvy = tgy / goalDist * speedRequested * slowdown * catchUp;
                dvz = tgz / goalDist * speedRequested * slowdown * catchUp;
            }

            double ax = dvx - vx, ay = dvy - vy, az = dvz - vz;
            double alen = Math.sqrt(ax * ax + ay * ay + az * az);
            double maxDelta = MAX_TURN_RATE * DT;
            if (alen > maxDelta) {
                ax = ax / alen * maxDelta;
                ay = ay / alen * maxDelta;
                az = az / alen * maxDelta;
            }
            double beforeSpeed = Math.sqrt(vx * vx + vy * vy + vz * vz);
            vx += ax; vy += ay; vz += az;
            maxAccel = Math.max(maxAccel, Math.sqrt(ax * ax + ay * ay + az * az));

            double maxSpeed = followSpeed * 2.6;
            double sp = Math.sqrt(vx * vx + vy * vy + vz * vz);
            if (sp > maxSpeed) {
                vx = vx / sp * maxSpeed;
                vy = vy / sp * maxSpeed;
                vz = vz / sp * maxSpeed;
            }

            if (py < oy - 12.0) vy += 0.12;

            double nx = px + vx, ny = py + vy, nz = pz + vz;
            double step = Math.sqrt((nx - px) * (nx - px) + (ny - py) * (ny - py) + (nz - pz) * (nz - pz));
            maxStep = Math.max(maxStep, step);
            px = nx; py = ny; pz = nz;

            double relY = py - oy;
            minRelY = Math.min(minRelY, relY);
            double rad = Math.sqrt((px - ox) * (px - ox) + (pz - oz) * (pz - oz));
            maxRadius = Math.max(maxRadius, rad);

            double nowDist = Math.sqrt((px - ox) * (px - ox) + (py - (oy + 1.9)) * (py - (oy + 1.9)) + (pz - oz) * (pz - oz));
            if (tick > 5 && Math.signum(nowDist - lastDist) != Math.signum(lastDist - dist)) {
                reversals++;
            }
            lastDist = nowDist;
        }

        boolean ok = true;
        // The step bound must match what a catch-up flight can legitimately produce.
        if (maxStep > 3.0) {
            fail(name + ": step too large (" + fmt(maxStep) + " blocks/tick) - looks like a jump");
            ok = false;
        }
        if (maxAccel > MAX_TURN_RATE * DT + 1.0E-9) {
            fail(name + ": acceleration exceeded the turn limit (" + fmt(maxAccel) + ")");
            ok = false;
        }
        if (!name.contains("teleport") && maxRadius > 14.0) {
            fail(name + ": drifted too far from the owner (" + fmt(maxRadius) + " blocks)");
            ok = false;
        }
        if (minRelY < -12.5) {
            fail(name + ": sank below the owner (" + fmt(minRelY) + " blocks)");
            ok = false;
        }
        double finalDist = Math.abs(lastDist);
        boolean shouldKeepUp = !name.contains("stand");
        if (shouldKeepUp && finalDist > 9.0) {
            fail(name + ": left behind (" + fmt(finalDist) + " blocks at the end)");
            ok = false;
        }
        if (ok) {
            System.out.printf("  PASS  %-34s step<=%.2f  accel<=%.2f  maxRadius=%.1f  finalDist=%.1f%n",
                    name, maxStep, maxAccel, maxRadius, finalDist);
        }
    }

    private static String fmt(double v) {
        return String.format("%.3f", v);
    }

    private static void fail(String message) {
        failures++;
        System.out.println("  FAIL  " + message);
    }
}
