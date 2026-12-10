package dev.noblecompanion.api;

import org.bukkit.entity.Player;

public interface CompanionAPI {

    static CompanionAPI get() {
        return Holder.API;
    }

    static boolean isAvailable() {
        return Holder.API != null;
    }

    static void install(CompanionAPI api) {
        Holder.API = api;
    }

    static void uninstall() {
        Holder.API = null;
    }

    boolean isActive(Player player);

    boolean summon(Player player);

    void dismiss(Player player);

    CompanionMode getMode(Player player);

    void setMode(Player player, CompanionMode mode);

    String getName(Player player);

    void setName(Player player, String name);

    boolean hasAbility(Player player, CompanionAbility ability);

    void setAbility(Player player, CompanionAbility ability, boolean enabled);

    final class Holder {
        private static volatile CompanionAPI API;

        private Holder() {
        }
    }
}
