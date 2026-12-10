package dev.noblecompanion.menu;

import java.util.List;

import org.bukkit.Bukkit;
import org.bukkit.Material;
import org.bukkit.entity.Player;
import org.bukkit.event.EventHandler;
import org.bukkit.event.Listener;
import org.bukkit.event.inventory.InventoryClickEvent;
import org.bukkit.inventory.Inventory;
import org.bukkit.inventory.ItemStack;
import org.bukkit.inventory.meta.ItemMeta;

public final class PipDialogueMenu implements Listener {

    public static final String TITLE = "Pip's Advice";

    public void open(Player player) {
        Inventory inventory = Bukkit.createInventory(player, 9, TITLE);
        inventory.setItem(0, createItem(Material.COMPASS, "Where should I go?", List.of("Trust-based direction hint.")));
        inventory.setItem(1, createItem(Material.GOLDEN_APPLE, "Can you heal me?", List.of("Affection-gated rescue.")));
        inventory.setItem(2, createItem(Material.EMERALD, "How much money?", List.of("Respect-toned balance report.")));
        inventory.setItem(3, createItem(Material.IRON_SWORD, "Am I strong?", List.of("Skill assessment.")));
        inventory.setItem(4, createItem(Material.CLOCK, "How long together?", List.of("Milestone-aware reveal.")));
        inventory.setItem(5, createItem(Material.ENDER_PEARL, "Teleport home?", List.of("Trust-gated recall.")));
        inventory.setItem(6, createItem(Material.BOOK, "Tell me a story.", List.of("Lore and memory dump.")));
        inventory.setItem(7, createItem(Material.BARRIER, "Warn me of danger.", List.of("Toggle danger sensor.")));
        inventory.setItem(8, createItem(Material.RED_BED, "Leave me alone.", List.of("Disable Pip temporarily.")));
        player.openInventory(inventory);
    }

    @EventHandler
    public void onClick(InventoryClickEvent event) {
        if (!(event.getWhoClicked() instanceof Player player)) {
            return;
        }
        if (!event.getView().getTitle().equals(TITLE)) {
            return;
        }
        event.setCancelled(true);
        ItemStack clicked = event.getCurrentItem();
        if (clicked == null || clicked.getType() == Material.AIR) {
            return;
        }
        player.sendMessage("Pip: ...I know that option. You are still not getting out of this one.");
        player.closeInventory();
    }

    private ItemStack createItem(Material material, String name, List<String> lore) {
        ItemStack stack = new ItemStack(material);
        ItemMeta meta = stack.getItemMeta();
        if (meta != null) {
            meta.setDisplayName(name);
            meta.setLore(lore);
            stack.setItemMeta(meta);
        }
        return stack;
    }
}
