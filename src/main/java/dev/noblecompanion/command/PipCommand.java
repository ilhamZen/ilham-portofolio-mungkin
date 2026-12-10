package dev.noblecompanion.command;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Locale;
import java.util.stream.Collectors;

import org.bukkit.command.Command;
import org.bukkit.command.CommandSender;
import org.bukkit.command.TabExecutor;
import org.bukkit.entity.Allay;
import org.bukkit.entity.Player;

import dev.noblecompanion.NobleCompanion;
import dev.noblecompanion.ai.ActivePlaytimeTracker;
import dev.noblecompanion.ai.MilestoneEvolutionEngine;
import dev.noblecompanion.ai.PipKnowledge;
import dev.noblecompanion.companion.PipMemory;
import dev.noblecompanion.ai.MilestoneEvolutionEngine.MilestoneTier;
import dev.noblecompanion.api.CompanionAbility;
import dev.noblecompanion.api.CompanionMode;
import dev.noblecompanion.bridge.VitalityBridge;
import dev.noblecompanion.companion.CompanionManager;
import dev.noblecompanion.data.CompanionData;
import dev.noblecompanion.util.Text;

public final class PipCommand implements TabExecutor {

    private final NobleCompanion plugin;
    private final CompanionManager manager;
    private final VitalityBridge vitality;
    private final ActivePlaytimeTracker activePlaytimeTracker;
    private final MilestoneEvolutionEngine milestoneEvolutionEngine;

    public PipCommand(NobleCompanion plugin, CompanionManager manager, VitalityBridge vitality,
                      ActivePlaytimeTracker activePlaytimeTracker,
                      MilestoneEvolutionEngine milestoneEvolutionEngine) {
        this.plugin = plugin;
        this.manager = manager;
        this.vitality = vitality;
        this.activePlaytimeTracker = activePlaytimeTracker;
        this.milestoneEvolutionEngine = milestoneEvolutionEngine;
    }

    @Override
    public boolean onCommand(CommandSender sender, Command command, String label, String[] args) {
        if (!(sender instanceof Player player)) {
            sender.sendMessage(Text.mm("<red>Only players can call a companion.</red>"));
            return true;
        }
        if (args.length == 0 || args[0].equalsIgnoreCase("status")) {
            status(player);
            return true;
        }
        String sub = args[0].toLowerCase(Locale.ROOT);
        switch (sub) {
            case "summon", "call" -> manager.summon(player);
            case "dismiss", "release" -> manager.dismiss(player);
            case "disable" -> manager.disable(player);
            case "enable" -> manager.enable(player);
            case "mode", "stance" -> mode(player, args);
            case "ability", "abilities" -> ability(player, args);
            case "name", "rename" -> rename(player, args);
            case "danger" -> danger(player, args);
            case "why", "brain" -> why(player);
            case "mood" -> mood(player);
            case "memory", "remember" -> memory(player);
            case "know", "lore" -> know(player, args);
            case "come" -> come(player);
            case "stats" -> stats(player);
            case "help" -> help(player);
            case "reload" -> {
                if (!player.hasPermission("noblecompanion.admin")) {
                    Text.send(player, "<red>You lack permission.</red>");
                    return true;
                }
                plugin.reload();
                Text.send(player, "<green>NobleCompanion reloaded.</green>");
            }
            default -> help(player);
        }
        return true;
    }

    private void status(Player player) {
        CompanionData data = manager.data(player);
        Allay ghast = manager.companion(player);
        boolean active = ghast != null;
        Text.send(player, "<gradient:#9be15d:#00e3ae><bold>" + data.name() + "</bold></gradient> <dark_gray>·</dark_gray> <gray>"
                + (active ? "by your side" : "resting") + "</gray>");
        Text.send(player, "<gray>Mode:</gray> <white>" + data.mode().display() + "</white> <dark_gray>·</dark_gray> <gray>"
                + data.mode().description() + "</gray>");
        Text.send(player, "<gray>State:</gray> <white>" + (data.disabled() ? "disabled" : "enabled")
                + "</white> <dark_gray>·</dark_gray> <gray>Tutorial:</gray> <white>"
                + (data.welcomed() ? "welcomed" : "tutorial pending") + "</white>");
        // Comparing the reference itself, not a boolean derived from it, lets the compiler see
        // that ghast is non-null inside the block.
        if (ghast != null && active) {
            double distance = ghast.getLocation().distance(player.getLocation());
            Text.send(player, "<gray>Distance:</gray> <white>" + Text.number(distance) + "</white> <dark_gray>·</dark_gray> <gray>World:</gray> <white>"
                    + ghast.getWorld().getName() + "</white>");
        }
        List<String> abilities = new ArrayList<>();
        for (CompanionAbility ability : CompanionAbility.values()) {
            abilities.add((data.ability(ability) ? "<green>" : "<dark_gray>") + ability.key() + "</" 
                    + (data.ability(ability) ? "green" : "dark_gray") + ">");
        }
        Text.send(player, "<gray>Abilities:</gray> " + String.join(" <dark_gray>·</dark_gray> ", abilities));
        Text.send(player, "<gray>NobleVitality:</gray> " + (vitality.available()
                ? "<green>linked</green>" : "<dark_gray>absent</dark_gray>")
                + " <dark_gray>·</dark_gray> <gray>Mood:</gray> <white>"
                + manager.memory().mood(player.getUniqueId(), System.currentTimeMillis())
                        .name().toLowerCase(Locale.ROOT)
                + "</white> <dark_gray>·</dark_gray> <gray>/pip help</gray>");
    }

    private void mode(Player player, String[] args) {
        if (args.length < 2) {
            Text.send(player, "<gray>Usage: /pip mode <follow|stay|wander></gray>");
            return;
        }
        CompanionMode mode = CompanionMode.parse(args[1], null);
        if (mode == null) {
            Text.send(player, "<red>Unknown mode. Choose follow, stay or wander.</red>");
            return;
        }
        manager.setMode(player, mode);
    }

    private void ability(Player player, String[] args) {
        if (args.length < 2) {
            Text.send(player, "<gray>Usage: /pip ability <fetch|light|heal|alarm|soothe> [on|off]</gray>");
            return;
        }
        CompanionAbility ability = CompanionAbility.parse(args[1]);
        if (ability == null) {
            Text.send(player, "<red>Unknown ability.</red>");
            return;
        }
        if (args.length < 3) {
            manager.toggleAbility(player, ability);
            return;
        }
        boolean enabled = args[2].equalsIgnoreCase("on") || args[2].equalsIgnoreCase("true")
                || args[2].equalsIgnoreCase("enable");
        manager.setAbility(player, ability, enabled);
    }

    private void rename(Player player, String[] args) {
        if (args.length < 2) {
            Text.send(player, "<gray>Usage: /pip name <new name></gray>");
            return;
        }
        String name = Arrays.stream(args, 1, args.length).collect(Collectors.joining(" "));
        manager.rename(player, name);
    }

    private void danger(Player player, String[] args) {
        boolean enabled = args.length < 2 || args[1].equalsIgnoreCase("on") || args[1].equalsIgnoreCase("true");
        Text.send(player, enabled
                ? "<gray>Pip danger sensor: <green>on</green>. You may hear a warning before the next bad choice.</gray>"
                : "<gray>Pip danger sensor: <dark_gray>off</dark_gray>. Pip will stay quiet unless the mood turns severe.</gray>");
    }

    private void why(Player player) {
        Text.send(player, "<gradient:#9be15d:#00e3ae><bold>Pip's brain</bold></gradient>");
        Text.send(player, "<gray>Model:</gray> <white>" + manager.brainStatus() + "</white>");
        Text.send(player, "<gray>Last thought:</gray> <white>" + manager.lastDecision(player) + "</white>");
        Text.send(player, "<gray>Movement:</gray> <white>" + manager.movementStatus(player) + "</white>");
        Text.send(player, "<gray>Animation:</gray> <white>" + manager.animationStatus(player) + "</white>");
        Text.send(player, "<gray>Touched:</gray> <white>" + manager.contactStatus(player) + "</white>");
        Text.send(player, "<gray>Speech:</gray> <white>" + manager.speechStatus() + "</white>");
        Text.send(player, "<gray>Feeling:</gray> <white>" + manager.emotionStatus(player) + "</white>");
    }

    private void mood(Player player) {
        double hours = activePlaytimeTracker == null ? 0.0D : activePlaytimeTracker.getActiveHours(player.getUniqueId());
        MilestoneTier tier = milestoneEvolutionEngine == null ? MilestoneTier.STRANGER : milestoneEvolutionEngine.tierForHours(hours);
        Text.send(player, "<gray>Pip mood: <white>" + tier.label() + "</white> · active hours: <white>" + String.format(java.util.Locale.US, "%.2f", hours) + "</white></gray>");
    }

    private void memory(Player player) {
        // A panel, not a chat: the player never speaks to her, so this shows what she has kept
        // instead of inviting a conversation the model was not trained for.
        java.util.UUID id = player.getUniqueId();
        long now = System.currentTimeMillis();
        Text.send(player, "<gradient:#9be15d:#00e3ae><bold>Pip remembers</bold></gradient>");

        PipMemory.Mood mood = manager.memory().mood(id, now);
        String icon = switch (mood) {
            case WARM -> "<pink>♥</pink>";
            case IRRITATED -> "<red>✖</red>";
            case CONCERNED -> "<blue>⃝</blue>";
            case PROUD -> "<gold>★</gold>";
            case BORED -> "<dark_gray>…</dark_gray>";
            default -> "<gray>·</gray>";
        };
        Text.send(player, icon + " <gray>mood</gray> <white>"
                + mood.name().toLowerCase(Locale.ROOT) + "</white>");

        // The bar is a crude readout on purpose: it is a glance, not a stat screen. Six segments
        // over the recent-line window tell a player at once how tired of hearing it they are.
        Text.send(player, "<gray>" + manager.memory().describe(id, now)
                .replace("mood=" + mood.name().toLowerCase(Locale.ROOT) + ", ", "") + "</gray>");
        String recall = manager.memory().recall(id, now);
        if (!recall.isEmpty()) {
            Text.send(player, "<dark_gray>·</dark_gray> <gray>" + recall + "</gray>");
        }
        Text.send(player, "<gray>She speaks when she notices something, not on command.</gray>");
    }

    private void know(Player player, String[] args) {
        PipKnowledge knowledge = plugin.v3Runtime() == null ? null : plugin.v3Runtime().knowledge();
        if (knowledge == null || knowledge.empty()) {
            Text.send(player, "<red>She has no lore loaded.</red>");
            return;
        }
        String query = String.join(" ", java.util.Arrays.copyOfRange(args, 1, args.length));
        if (query.isBlank() || args.length < 2) {
            Text.send(player, "<gradient:#9be15d:#00e3ae><bold>Pip's lore</bold></gradient> <gray>"
                    + knowledge.size() + " things known</gray>");
            Text.send(player, "<gray>Mobs:</gray> <white>" + knowledge.kind("mob").size()
                    + "</white> <dark_gray>·</dark_gray> <gray>Effects:</gray> <white>"
                    + knowledge.kind("effect").size() + "</white> <dark_gray>·</dark_gray> "
                    + "<gray>Structures:</gray> <white>"
                    + knowledge.kind("structure").size() + "</white>");
            Text.send(player, "<gray>/pip know <name></gray> <dark_gray>—</dark_gray> "
                    + "<gray>e.g. /pip know warden</gray>");
            return;
        }
        PipKnowledge.Fact fact = knowledge.find(query);
        if (fact == null) {
            Text.send(player, "<gray>She has never heard of that. Or she is pretending.</gray>");
            return;
        }
        Text.send(player, "<light_purple>" + fact.name() + "</light_purple> <dark_gray>·</dark_gray> <gray>"
                + fact.kind() + "</gray>");
        Text.send(player, "<white>" + fact.text() + "</white>");
    }

    private void come(Player player) {
        manager.summon(player);
    }

    private void stats(Player player) {
        double hours = activePlaytimeTracker == null ? 0.0D : activePlaytimeTracker.getActiveHours(player.getUniqueId());
        MilestoneTier tier = milestoneEvolutionEngine == null ? MilestoneTier.STRANGER : milestoneEvolutionEngine.tierForHours(hours);
        Text.send(player, "<gray>Pip stats</gray>");
        Text.send(player, "<gray>Active hours:</gray> <white>" + String.format(java.util.Locale.US, "%.2f", hours) + "</white>");
        Text.send(player, "<gray>Milestone:</gray> <white>" + tier.label() + "</white>");
        Text.send(player, "<gray>Companion state:</gray> <white>" + (manager.data(player).disabled() ? "offline" : "active") + "</white>");
    }

    private void help(Player player) {
        Text.send(player, "<gradient:#9be15d:#00e3ae><bold>Pip</bold></gradient> <gray>· your companion</gray>");
        Text.send(player, "<gray>/pip status</gray> <dark_gray>—</dark_gray> <gray>current state</gray>");
        Text.send(player, "<gray>/pip summon</gray> <dark_gray>·</dark_gray> <gray>/pip dismiss</gray>");
        Text.send(player, "<gray>/pip disable</gray> <dark_gray>·</dark_gray> <gray>/pip enable</gray>");
        Text.send(player, "<gray>/pip mode <follow|stay|wander></gray>");
        Text.send(player, "<gray>/pip ability <fetch|light|heal|alarm|soothe> [on|off]</gray>");
        Text.send(player, "<gray>/pip name <name></gray>");
        Text.send(player, "<gray>/pip mood</gray> <dark_gray>·</dark_gray> <gray>/pip danger on|off</gray>");
        Text.send(player, "<gray>/pip memory</gray> <dark_gray>—</dark_gray> <gray>what she remembers about you</gray>");
        Text.send(player, "<gray>/pip know <name></gray> <dark_gray>—</dark_gray> <gray>her lore on a mob, effect or structure</gray>");
        Text.send(player, "<gray>/pip why</gray> <dark_gray>—</dark_gray> <gray>what Pip's brain just decided</gray>");
        Text.send(player, "<gray>/pip come</gray> <dark_gray>·</dark_gray> <gray>/pip stats</gray>");
        if (player.hasPermission("noblecompanion.admin")) {
            Text.send(player, "<gray>/pip reload</gray>");
        }
    }

    @Override
    public List<String> onTabComplete(CommandSender sender, Command command, String alias, String[] args) {
        if (args.length == 1) {
            List<String> options = new ArrayList<>(Arrays.asList("status", "why", "summon", "dismiss",
                    "disable", "enable", "mode", "ability", "name", "danger", "mood", "memory",
                    "know", "come", "stats", "help"));
            if (sender.hasPermission("noblecompanion.admin")) {
                options.add("reload");
            }
            return filter(options, args[0]);
        }
        if (args.length == 2 && args[0].equalsIgnoreCase("mode")) {
            return filter(Arrays.stream(CompanionMode.values())
                    .map(mode -> mode.name().toLowerCase(Locale.ROOT)).toList(), args[1]);
        }
        if (args.length == 2 && (args[0].equalsIgnoreCase("ability")
                || args[0].equalsIgnoreCase("abilities"))) {
            return filter(Arrays.stream(CompanionAbility.values()).map(CompanionAbility::key).toList(), args[1]);
        }
        if (args.length == 3 && (args[0].equalsIgnoreCase("ability")
                || args[0].equalsIgnoreCase("abilities"))) {
            return filter(List.of("on", "off"), args[2]);
        }
        return List.of();
    }

    private List<String> filter(List<String> values, String prefix) {
        String normalized = prefix.toLowerCase(Locale.ROOT);
        return values.stream().filter(value -> value.toLowerCase(Locale.ROOT).startsWith(normalized)).toList();
    }
}
