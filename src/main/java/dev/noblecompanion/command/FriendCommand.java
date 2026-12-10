package dev.noblecompanion.command;

import java.util.List;
import java.util.Locale;

import org.bukkit.Bukkit;
import org.bukkit.Location;
import org.bukkit.command.Command;
import org.bukkit.command.CommandSender;
import org.bukkit.command.TabExecutor;
import org.bukkit.entity.Player;

import dev.noblecompanion.NobleCompanion;
import dev.noblecompanion.companion.FriendTracker;
import dev.noblecompanion.util.Text;

/** {@code /friend <add|remove|tp|list> [player]} */
public final class FriendCommand implements TabExecutor {

    private final NobleCompanion plugin;
    private final FriendTracker friends;

    public FriendCommand(NobleCompanion plugin, FriendTracker friends) {
        this.plugin = plugin;
        this.friends = friends;
    }

    @Override
    public boolean onCommand(CommandSender sender, Command command, String label, String[] args) {
        if (!(sender instanceof Player player)) {
            Text.send(sender, "<red>Only players can keep friends.</red>");
            return true;
        }
        if (args.length == 0) {
            help(player);
            return true;
        }
        switch (args[0].toLowerCase(Locale.ROOT)) {
            case "add" -> {
                if (args.length < 2) {
                    Text.send(player, "<gray>Usage: /friend add <player></gray>");
                    return true;
                }
                if (player.getName().equalsIgnoreCase(args[1])) {
                    Text.send(player, "<gray>Pip thinks you can do better than yourself.</gray>");
                    return true;
                }
                if (friends.add(player, args[1])) {
                    Text.send(player, "<gray>Pip will remember <white>" + args[1] + "</white>."
                            + "</gray>");
                } else {
                    Text.send(player, "<red>That player has never been on this server.</red>");
                }
            }
            case "remove" -> {
                if (args.length < 2) {
                    Text.send(player, "<gray>Usage: /friend remove <player></gray>");
                    return true;
                }
                Text.send(player, friends.remove(player, args[1])
                        ? "<gray>Pip will forget " + args[1] + ".</gray>"
                        : "<gray>Pip does not know anyone called that.</gray>");
            }
            case "tp", "teleport" -> {
                if (args.length < 2) {
                    Text.send(player, "<gray>Usage: /friend tp <player></gray>");
                    return true;
                }
                Player target = Bukkit.getPlayerExact(args[1]);
                if (target == null || !target.isOnline()) {
                    Text.send(player, "<red>They are not online.</red>");
                    return true;
                }
                if (!target.getWorld().equals(player.getWorld())) {
                    Text.send(player, "<red>They are in another world.</red>");
                    return true;
                }
                if (!friends.isFriend(player, target)) {
                    Text.send(player, "<red>They are not on your friend list.</red>");
                    return true;
                }
                Location destination = target.getLocation();
                player.teleportAsync(destination).thenAccept(done -> {
                    if (Boolean.TRUE.equals(done)) {
                        Text.send(player, "<gray>Pip fluttered you over to <white>"
                                + target.getName() + "</white>.</gray>");
                    }
                });
            }
            case "list" -> {
                List<FriendTracker.Friend> all = friends.list(player);
                if (all.isEmpty()) {
                    Text.send(player, "<gray>Pip does not remember anyone yet.</gray>");
                    return true;
                }
                Text.send(player, "<gradient:#9be15d:#00e3ae>People Pip remembers</gradient>");
                for (FriendTracker.Friend friend : all) {
                    Text.send(player, "<gray>·</gray> <white>" + FriendTracker.describe(friend)
                            + "</white>");
                }
            }
            default -> help(player);
        }
        return true;
    }

    private void help(Player player) {
        Text.send(player, "<gradient:#9be15d:#00e3ae><bold>Friends</bold></gradient>");
        Text.send(player, "<gray>/friend add <player></gray>");
        Text.send(player, "<gray>/friend remove <player></gray>");
        Text.send(player, "<gray>/friend tp <player></gray>");
        Text.send(player, "<gray>/friend list</gray>");
    }

    @Override
    public List<String> onTabComplete(CommandSender sender, Command command, String alias,
                                      String[] args) {
        if (args.length == 1) {
            return List.of("add", "remove", "tp", "list").stream()
                    .filter(option -> option.startsWith(args[0].toLowerCase(Locale.ROOT)))
                    .toList();
        }
        if (args.length == 2) {
            return Bukkit.getOnlinePlayers().stream().map(Player::getName)
                    .filter(name -> name.toLowerCase(Locale.ROOT)
                            .startsWith(args[1].toLowerCase(Locale.ROOT)))
                    .toList();
        }
        return List.of();
    }
}
