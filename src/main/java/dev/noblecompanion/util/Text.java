package dev.noblecompanion.util;

import java.util.Locale;

import net.kyori.adventure.audience.Audience;
import net.kyori.adventure.text.Component;
import net.kyori.adventure.text.minimessage.MiniMessage;
import net.kyori.adventure.text.serializer.plain.PlainTextComponentSerializer;

import org.bukkit.entity.Player;

public final class Text {

    private static final MiniMessage MINI = MiniMessage.miniMessage();

    private Text() {
    }

    public static Component mm(String value) {
        return MINI.deserialize(value == null ? "" : value);
    }

    public static String plain(Component value) {
        return value == null ? "" : PlainTextComponentSerializer.plainText().serialize(value);
    }

    public static void send(Audience audience, String message) {
        if (audience != null) {
            audience.sendMessage(mm(message));
        }
    }

    public static void actionBar(Player player, String message) {
        if (player != null && player.isOnline()) {
            player.sendActionBar(mm(message));
        }
    }

    public static String number(double value) {
        if (Math.abs(value - Math.rint(value)) < 0.0001D) {
            return Long.toString(Math.round(value));
        }
        return String.format(Locale.US, "%.1f", value);
    }
}
