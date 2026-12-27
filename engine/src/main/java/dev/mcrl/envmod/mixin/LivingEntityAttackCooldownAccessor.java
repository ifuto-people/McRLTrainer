package dev.mcrl.envmod.mixin;

import net.minecraft.entity.LivingEntity;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.gen.Accessor;

/** Virtual players do not advance this timer, so the duel loop reads and writes it directly. */
@Mixin(LivingEntity.class)
public interface LivingEntityAttackCooldownAccessor {
    @Accessor("lastAttackedTicks")
    int envmod$getLastAttackedTicks();

    @Accessor("lastAttackedTicks")
    void envmod$setLastAttackedTicks(int ticks);
}
