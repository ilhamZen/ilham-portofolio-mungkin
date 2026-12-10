package dev.noblecompanion.listener;

import org.bukkit.entity.Player;
import org.bukkit.event.EventHandler;
import org.bukkit.event.EventPriority;
import org.bukkit.event.Listener;
import org.bukkit.event.player.AsyncPlayerChatEvent;

import dev.noblecompanion.companion.InteractiveDialogueManager;

/**
 * Catches {@code 1} and {@code 2} typed into chat while a menu is open, and nothing else.
 *
 * <p>Bedrock clients reached through Geyser cannot click chat components, so the only option that
 * works on both platforms is typing a digit. That is the entire scope of this listener: it is a
 * menu key handler, not a conversation. The message is never passed to a language model, never
 * stored, and never used as a prompt - a player typing at Pip in chat is talking to the server,
 * not to her.
 *
 * <p>Without a pending question it returns immediately, so ordinary chat is untouched. This is
 * also why there is no {@code /pip talk}: she speaks when she notices something, and the player
 * has no way to address her directly.
 *
 * <p>Chat events arrive on an async thread, so the handler only touches thread-safe state and
 * defers any world interaction to the server thread. That deferral lives in
 * {@code InteractiveDialogueManager}.
 */
public final class ChatChoiceListener implements Listener {

    private final InteractiveDialogueManager dialogues;

    public ChatChoiceListener(InteractiveDialogueManager dialogues) {
        this.dialogues = dialogues;
    }

    @EventHandler(priority = EventPriority.HIGHEST, ignoreCancelled = true)
    public void onChat(AsyncPlayerChatEvent event) {
        Player player = event.getPlayer();
        if (!dialogues.hasPending(player)) {
            return;
        }
        String message = event.getMessage().trim();
        if (!message.equals("1") && !message.equals("2")) {
            // Anything else is a normal message: a pending question must never swallow it.
            return;
        }
        if (dialogues.handleAnswer(player, "/" + message)) {
            event.setCancelled(true);
        }
    }
}
