package dev.mcrl.envmod.kit;

import net.minecraft.enchantment.Enchantments;
import net.minecraft.item.ItemStack;
import net.minecraft.item.Items;
import net.minecraft.registry.Registry;
import net.minecraft.registry.RegistryKeys;
import net.minecraft.registry.entry.RegistryEntry;
import net.minecraft.enchantment.Enchantment;
import net.minecraft.server.network.ServerPlayerEntity;

/**
 * Kit definitions (data-driven from kits/*.yaml in M1). The sword kit is hard-wired here
 * for the M0 spike: diamond armor with Protection III, unenchanted diamond sword.
 *
 * API used (verified via Yarn 1.21.1 javap):
 *   ItemStack#addEnchantment(RegistryEntry&lt;Enchantment&gt;, int)
 *   Registry#getEntry(RegistryKey) -> Optional&lt;RegistryEntry.Reference&gt;
 *   RegistryKeys.ENCHANTMENT
 */
public final class SwordKit {

    private SwordKit() {
    }

    /** Equips the sword kit on a player using vanilla equipment slots. */
    public static void equip(ServerPlayerEntity player) {
        Registry<Enchantment> enchantments = player.getRegistryManager().get(RegistryKeys.ENCHANTMENT);
        player.equipStack(net.minecraft.entity.EquipmentSlot.HEAD, enchanted(new ItemStack(Items.DIAMOND_HELMET), enchantments));
        player.equipStack(net.minecraft.entity.EquipmentSlot.CHEST, enchanted(new ItemStack(Items.DIAMOND_CHESTPLATE), enchantments));
        player.equipStack(net.minecraft.entity.EquipmentSlot.LEGS, enchanted(new ItemStack(Items.DIAMOND_LEGGINGS), enchantments));
        player.equipStack(net.minecraft.entity.EquipmentSlot.FEET, enchanted(new ItemStack(Items.DIAMOND_BOOTS), enchantments));
        player.getInventory().setStack(0, new ItemStack(Items.DIAMOND_SWORD));
        player.getInventory().selectedSlot = 0;
        player.getHungerManager().setFoodLevel(20);
        player.getHungerManager().setSaturationLevel(5.0f);
    }

    private static ItemStack enchanted(ItemStack stack, Registry<Enchantment> enchantments) {
        RegistryEntry.Reference<Enchantment> protection =
            enchantments.getEntry(Enchantments.PROTECTION).orElseThrow();
        stack.addEnchantment(protection, 3);
        return stack;
    }
}
