package dev.noblecompanion.ai;

import java.util.Map;
import java.util.UUID;
import java.util.concurrent.ConcurrentHashMap;

import org.bukkit.entity.Player;
import org.bukkit.inventory.ItemStack;

public final class TransactionAccumulator {

    public record TransactionWindow(
            int itemCountDelta,
            double totalSpent,
            double totalReceived,
            int transactionCount,
            long firstTransactionTimeMillis,
            long lastUpdatedMillis
    ) {
    }

    private final Map<UUID, TransactionWindow> windows = new ConcurrentHashMap<>();

    public void register(Player player, ItemStack before, ItemStack after) {
        if (player == null) {
            return;
        }
        int beforeCount = before == null ? 0 : before.getAmount();
        int afterCount = after == null ? 0 : after.getAmount();
        int delta = afterCount - beforeCount;
        if (delta == 0) {
            return;
        }
        TransactionWindow current = windows.getOrDefault(player.getUniqueId(),
                new TransactionWindow(0, 0.0D, 0.0D, 0, System.currentTimeMillis(), System.currentTimeMillis()));
        int count = current.transactionCount() + 1;
        double spent = current.totalSpent() + Math.max(0, -delta * 2.5D);
        double received = current.totalReceived() + Math.max(0, delta * 2.5D);
        windows.put(player.getUniqueId(),
                new TransactionWindow(delta, spent, received, count, current.firstTransactionTimeMillis(), System.currentTimeMillis()));
    }

    public TransactionWindow get(UUID playerId) {
        return windows.get(playerId);
    }

    public String evaluate(UUID playerId) {
        TransactionWindow window = windows.get(playerId);
        if (window == null) {
            return "no transaction window to assess";
        }
        if (window.transactionCount() == 1 && System.currentTimeMillis() - window.firstTransactionTimeMillis() < 5_000L) {
            return "wait for the trade to finish";
        }
        if (window.transactionCount() >= 1 && (System.currentTimeMillis() - window.firstTransactionTimeMillis() > 5_000L || window.transactionCount() >= 5)) {
            if (window.totalSpent() > 50.0D) {
                return "wasteful spending detected";
            }
            if (window.itemCountDelta() >= 5) {
                return "bread gluttony detected";
            }
            return "trade pattern evaluated";
        }
        return "stable transaction rhythm";
    }
}
