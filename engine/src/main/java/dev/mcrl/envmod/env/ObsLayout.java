package dev.mcrl.envmod.env;

/**
 * Single source of truth for the 450-float observation layout (spec §5.2).
 * Mirrored in schema/obs_layout.json — a build-time test asserts both agree.
 */
public final class ObsLayout {

    public static final int SIZE = 450;

    // ── Self block: offset 0, capacity 128 ──
    public static final int SELF_HP = 0;
    public static final int SELF_FOOD = 1;
    public static final int SELF_X = 2;
    public static final int SELF_Y = 3;
    public static final int SELF_Z = 4;
    public static final int SELF_VX = 5;
    public static final int SELF_VY = 6;
    public static final int SELF_VZ = 7;
    public static final int SELF_YAW_SIN = 8;
    public static final int SELF_YAW_COS = 9;
    public static final int SELF_PITCH_SIN = 10;
    public static final int SELF_PITCH_COS = 11;
    public static final int SELF_ON_GROUND = 12;
    public static final int SELF_FALL_DISTANCE = 13;
    public static final int SELF_COOLDOWN = 14;
    public static final int SELF_ARMOR = 15;
    public static final int SELF_SELECTED_SLOT = 16;
    public static final int SELF_FIRE_TICKS = 17;
    public static final int SELF_HOTBAR_BASE = 18; // slots 0..8 → 18..26

    // ── Enemy block: offset 128, capacity 64 ──
    public static final int ENEMY_VISIBLE = 128;
    public static final int ENEMY_DX = 129;
    public static final int ENEMY_DY = 130;
    public static final int ENEMY_DZ = 131;
    public static final int ENEMY_VX = 132;
    public static final int ENEMY_VY = 133;
    public static final int ENEMY_VZ = 134;
    public static final int ENEMY_DISTANCE = 135;
    public static final int ENEMY_ON_GROUND = 136;
    public static final int ENEMY_SPRINT = 137;
    public static final int ENEMY_HURT_TICKS = 138;
    public static final int ENEMY_HP_DIRECT = 139;
    public static final int ENEMY_YAW_ERR = 140;
    public static final int ENEMY_PITCH_ERR = 141;
    public static final int ENEMY_LAST_DX = 142;
    public static final int ENEMY_LAST_DY = 143;
    public static final int ENEMY_LAST_DZ = 144;
    public static final int ENEMY_LAST_AGE = 145;
    // 146..163 fight analysis: confidence, recent strafe/close/trend, predicted strafe/close/distance,
    // prediction errors, accuracy, exchange, combo, hits taken, surprise, sprint, airborne, quiet time.
    // 164..191 reserved

    // ── Terrain block: offset 192, capacity 128 ──
    public static final int TERRAIN_HEIGHTS = 192;    // 7x7 = 49 → 192..240
    public static final int TERRAIN_OCCUPANCY = 241;  // 3x3x3 = 27 → 241..267
    public static final int TERRAIN_DOWN_RAY = 268;   // 1
    // 269..319 reserved (8 horizontal rays in M2)

    // ── Projectile block: offset 320, capacity 32 ── (M1+: 4 slots × 8 features)
    public static final int PROJECTILE_BASE = 320;

    // ── Game block: offset 352, capacity 16 ──
    public static final int GAME_ELAPSED_FRACTION = 352;
    public static final int GAME_LIMIT_FRACTION = 353;
    public static final int GAME_ARENA_TYPE = 354;

    // ── Crosshair block: offset 368, capacity 32 ──
    public static final int CROSSHAIR_PRESENT = 368;
    public static final int CROSSHAIR_DISTANCE = 369;
    public static final int CROSSHAIR_BLOCK_FACE = 370;
    public static final int CROSSHAIR_ENTITY_TYPE = 371;
    public static final int CROSSHAIR_BOW_CHARGE = 372;
    public static final int CROSSHAIR_BLOCK_PRESENT = 373;
    public static final int CROSSHAIR_ENTITY_PRESENT = 374;

    // ── Reserved: 400..449 ──

    private ObsLayout() {
    }
}
