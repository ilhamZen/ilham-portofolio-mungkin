package dev.noblecompanion.dialogue;

import java.io.File;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Random;
import java.util.concurrent.ConcurrentHashMap;

import org.bukkit.configuration.file.YamlConfiguration;
import org.bukkit.entity.Player;

import dev.noblecompanion.NobleCompanion;
import dev.noblecompanion.util.Text;

/** Loads owner-only tsundere lines from dialogue.yml. Never broadcasts. */
public final class TsundereDialogueSystem {

    private final NobleCompanion plugin;
    private final Random random = new Random();
    private final Map<String, List<String>> lines = new ConcurrentHashMap<>();

    public TsundereDialogueSystem(NobleCompanion plugin) {
        this.plugin = plugin;
        reload();
    }

    public void reload() {
        lines.clear();
        File file = new File(plugin.getDataFolder(), "dialogue.yml");
        if (!file.exists()) {
            plugin.saveResource("dialogue.yml", false);
        }
        YamlConfiguration yaml = YamlConfiguration.loadConfiguration(file);
        for (String key : yaml.getKeys(true)) {
            List<String> values = yaml.getStringList(key);
            if (!values.isEmpty()) {
                lines.put(key.toLowerCase(Locale.ROOT), List.copyOf(values));
            }
        }
        if (lines.isEmpty()) {
            plugin.getLogger().warning("dialogue.yml is empty; using the bundled fallback lines.");
        }
    }

    public String pick(String context) {
        List<String> values = lines.get(context.toLowerCase(Locale.ROOT));
        if (values == null || values.isEmpty()) {
            return fallback(context);
        }
        return values.get(random.nextInt(values.size()));
    }

    public String pick(String context, Player player) {
        return pick(context).replace("{player}", player.getName());
    }

    public void send(Player player, String context) {
        if (player != null && player.isOnline()) {
            Text.send(player, pick(context, player));
        }
    }

    public boolean has(String context) {
        return lines.containsKey(context.toLowerCase(Locale.ROOT));
    }

    private String fallback(String context) {
        return switch (context.toLowerCase(Locale.ROOT)) {
            case "critical_mobs" -> "You're bleeding out surrounded by monsters?! Idiot! ...Take this!";
            case "critical_players" -> "Dying in front of others? How embarrassing... Here, don't say I helped!";
            case "critical_alone" -> "You're alone and falling apart. Pathetic. ...Eat this and breathe.";
            case "exhausted_sprint" -> "Stop running! You're gasping like a fish! ...Rest NOW.";
            case "plague" -> "Ugh, you smell like decay. Don't get me sick! ...Take this tonic, not because I care!";
            case "mob_swarm" -> "That's a lot of ugly faces... Don't get cocky, I'm not carrying you!";
            case "inventory_full" -> "Your pockets are bursting! Sell or drop something, hoarder!";
            case "no_job" -> "Still no job? You'll starve. Pick one before I leave you!";
            case "first_join_1" -> "Hmph. So you're the mortal I'm stuck with? Fine, I'll guide you. ...Don't expect hand-holding.";
            case "first_join_2" -> "Rule one: pick a profession. Rule two: don't die. ...I can't believe I have to say this.";
            case "first_join_3" -> "The job board is in front of you, dummy. Choose one. ...I'll wait. Obviously.";
            case "first_join_4" -> "There. Now you're slightly less hopeless. ...Welcome, I guess.";
            case "right_click" -> "What do you want? I'm busy contemplating the void. ...Fine, what advice do you need?";
            default -> "Hmph. You're boring today. ...Not that I care or anything.";
        };
    }
}
