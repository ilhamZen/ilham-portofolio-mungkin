package dev.noblecompanion.ai;

import java.io.File;
import java.util.Collections;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Random;
import java.util.UUID;
import java.util.concurrent.ConcurrentHashMap;

import org.bukkit.configuration.file.YamlConfiguration;
import org.bukkit.entity.Player;

import dev.noblecompanion.NobleCompanion;
import dev.noblecompanion.ai.MilestoneEvolutionEngine.MilestoneTier;

public final class HierarchicalDialogueEngine {

    public enum ContextCategory {
        AFK,
        COMBAT,
        MINING,
        TRADING,
        IDLE,
        EMERGENCY,
        MILESTONE,
        FEELING_COMBO,
        DANGER,
        SOCIAL
    }

    public enum IntensityModifier {
        NEUTRAL,
        MILD_ANNOYED,
        MODERATE_TSUNDERE,
        HIGH_CONCERN,
        EMERGENCY_CARE
    }

    private final NobleCompanion plugin;
    private final Random random = new Random();
    private final Map<String, List<String>> templates = new ConcurrentHashMap<>();
    private final Map<String, Long> caffeineCache = new ConcurrentHashMap<>();

    public HierarchicalDialogueEngine(NobleCompanion plugin) {
        this.plugin = plugin;
        reload();
    }

    public void reload() {
        templates.clear();
        File file = new File(plugin.getDataFolder(), "dialogue_templates.yml");
        if (!file.exists()) {
            plugin.saveResource("dialogue_templates.yml", false);
        }
        YamlConfiguration yaml = YamlConfiguration.loadConfiguration(file);
        for (String key : yaml.getKeys(true)) {
            if (yaml.isList(key)) {
                templates.put(key.toLowerCase(Locale.ROOT), yaml.getStringList(key));
            }
        }
        if (templates.isEmpty()) {
            templates.put("fallback", List.of(
                    "Hmph. Fine. Keep moving before I have to do this for you.",
                    "Do not be dramatic. I am here, obviously.",
                    "You are not a complete disaster. Today."
            ));
        }
    }

    public String render(Player player, ContextCategory category, IntensityModifier intensity,
                         MilestoneTier tier, PipFeelingTracker.FeelingState feelings, String note) {
        String tag = category.name().toLowerCase(Locale.ROOT) + "." + intensity.name().toLowerCase(Locale.ROOT);
        List<String> pool = templates.getOrDefault(tag, templates.getOrDefault("fallback", List.of("Hmph. I am still here.")));
        String base = pool.isEmpty() ? "Hmph. I am still here." : pool.get(Math.abs(random.nextInt()) % pool.size());
        String trust = feelings == null ? "50" : Integer.toString(feelings.trust());
        String affection = feelings == null ? "50" : Integer.toString(feelings.affection());
        String respect = feelings == null ? "50" : Integer.toString(feelings.respect());
        String name = player == null ? "you" : player.getName();
        String variant = base
                .replace("{player}", name)
                .replace("{trust}", trust)
                .replace("{affection}", affection)
                .replace("{respect}", respect)
                .replace("{milestone}", tier.label())
                .replace("{note}", note == null ? "" : note);
        return validate(variant) ? variant : "Hmph. Fine. Keep moving, " + name + ".";
    }

    public boolean validate(String line) {
        return line != null && !line.isBlank() && line.length() >= 12;
    }

    public void remember(String key) {
        caffeineCache.put(key, System.currentTimeMillis());
    }

    public boolean isCached(String key, long ttlMillis) {
        Long last = caffeineCache.get(key);
        if (last == null) {
            return false;
        }
        return System.currentTimeMillis() - last < ttlMillis;
    }

    public Map<String, List<String>> templates() {
        return Collections.unmodifiableMap(templates);
    }
}
