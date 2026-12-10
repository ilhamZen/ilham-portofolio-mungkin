package dev.noblecompanion.companion;

import java.util.Map;
import java.util.UUID;
import java.util.concurrent.ConcurrentHashMap;
import java.util.function.Consumer;

import org.bukkit.Bukkit;
import org.bukkit.entity.Player;

import dev.noblecompanion.NobleCompanion;
import dev.noblecompanion.util.Text;

/**
 * Pip asks a question and waits for an answer.
 *
 * <p>She asks in private chat and offers numbered options. The player answers with {@code /1} or
 * {@code /2} - which works identically from Java and Bedrock, unlike clickable chat components
 * that Geyser clients cannot use. That is why the hint always says "chat /1 or /2" rather than
 * "click here".
 *
 * <p>Questions expire after 30 seconds so a stale prompt cannot consume a message the player
 * typed for someone else.
 */
public final class InteractiveDialogueManager {

    private static final long EXPIRY_MILLIS = 30_000L;

    /** A question awaiting an answer. */
    private static final class PendingQuestion {
        private final String question;
        private final String[] options;
        private final Consumer<Integer> handler;
        private final long askedAt = System.currentTimeMillis();

        private PendingQuestion(String question, String[] options, Consumer<Integer> handler) {
            this.question = question;
            this.options = options;
            this.handler = handler;
        }

        private boolean expired() {
            return System.currentTimeMillis() - askedAt > EXPIRY_MILLIS;
        }
    }

    private final NobleCompanion plugin;
    private final Map<UUID, PendingQuestion> pending = new ConcurrentHashMap<>();

    public InteractiveDialogueManager(NobleCompanion plugin) {
        this.plugin = plugin;
    }

    /**
     * Asks the player something.
     *
     * @param handler receives the 1-based choice; always runs on the server thread
     */
    public void ask(Player player, String question, String[] options, Consumer<Integer> handler) {
        if (player == null || options.length < 1) {
            return;
        }
        pending.put(player.getUniqueId(), new PendingQuestion(question, options, handler));

        // Private chat only. Adventure API, so nothing leaks to other players.
        Text.send(player, "<gradient:#9be15d:#00e3ae><bold>Pip</bold></gradient> <gray>»</gray> "
                + "<white>" + question + "</white>");

        StringBuilder menu = new StringBuilder("<dark_gray>");
        for (int i = 0; i < options.length; i++) {
            if (i > 0) {
                menu.append(" <dark_gray>|</dark_gray> ");
            }
            menu.append("<yellow>").append(i + 1).append(".</yellow> <white>")
                    .append(options[i]).append("</white>");
        }
        Text.send(player, menu.toString());

        // Geyser-compatible hint: both clients can type a command.
        Text.actionBar(player, "<gray>Type <white>/1</white> or <white>/"
                + Math.min(2, options.length) + "</white> in chat</gray>");
    }

    /**
     * Handles a chat message that may be an answer.
     *
     * @return true when the message was consumed as an answer
     */
    public boolean handleAnswer(Player player, String message) {
        PendingQuestion question = pending.get(player.getUniqueId());
        if (question == null) {
            return false;
        }
        if (question.expired()) {
            pending.remove(player.getUniqueId());
            Text.send(player, "<dark_gray>Pip's patience ran out. Never mind.</dark_gray>");
            return false;
        }

        String trimmed = message.trim();
        int choice = -1;
        if (trimmed.equals("/1") || trimmed.equals("1")) {
            choice = 1;
        } else if (trimmed.equals("/2") || trimmed.equals("2")) {
            choice = 2;
        }
        if (choice < 1 || choice > question.options.length) {
            // Anything else is a normal message; she just notes that the question went unanswered.
            return false;
        }

        pending.remove(player.getUniqueId());
        int selected = choice;
        // Handlers touch gameplay state, so they must run on the server thread even if the chat
        // event arrives async.
        Bukkit.getScheduler().runTask(plugin, () -> {
            try {
                question.handler.accept(selected);
            } catch (Throwable throwable) {
                plugin.getLogger().warning("Pip question handler failed: " + throwable);
            }
        });
        Text.send(player, "<gray>Pip noted that.</gray>");
        return true;
    }

    public boolean hasPending(Player player) {
        PendingQuestion question = pending.get(player.getUniqueId());
        if (question != null && question.expired()) {
            pending.remove(player.getUniqueId());
            return false;
        }
        return question != null;
    }

    public void cancel(Player player) {
        pending.remove(player.getUniqueId());
    }

    /** Registers the {@code /1} and {@code /2} commands. */
    public void registerCommands() {
        register("1", 1);
        register("2", 2);
    }

    private void register(String label, int choice) {
        var command = plugin.getCommand(label);
        if (command == null) {
            plugin.getLogger().warning("Command /" + label + " is missing from plugin.yml.");
            return;
        }
        command.setExecutor((sender, cmd, alias, args) -> {
            if (!(sender instanceof Player player)) {
                return true;
            }
            // The answer is implied by which command was run, not by its arguments: /1 means
            // choice 1. Passing args.length here always produced "/0" and never matched.
            if (!handleAnswer(player, "/" + choice)) {
                Text.send(player, "<gray>Pip isn't asking you anything right now.</gray>");
            }
            return true;
        });
    }

    public void forget(UUID id) {
        pending.remove(id);
    }

    public void clear() {
        pending.clear();
    }
}
