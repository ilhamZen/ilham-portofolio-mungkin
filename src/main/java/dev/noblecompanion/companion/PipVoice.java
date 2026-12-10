package dev.noblecompanion.companion;

import org.bukkit.Sound;

/** Owner-only voice cues; pitch shifts down while the plague is active. */
public enum PipVoice {

    TALK(Sound.ENTITY_HAPPY_GHAST_AMBIENT, 0.3F, 1.0F),
    HAPPY(Sound.ENTITY_HAPPY_GHAST_AMBIENT, 0.4F, 1.6F),
    ANGRY(Sound.ENTITY_GHAST_AMBIENT, 0.6F, 0.9F),
    EXHAUSTED(Sound.ENTITY_GHAST_DEATH, 0.2F, 0.5F),
    THINK(Sound.BLOCK_NOTE_BLOCK_PLING, 0.4F, 1.4F),
    ANNOYED(Sound.ENTITY_GHAST_HURT, 0.4F, 1.2F),
    PROUD(Sound.ENTITY_HAPPY_GHAST_AMBIENT, 0.5F, 1.3F),
    SOULBOND(Sound.ENTITY_HAPPY_GHAST_AMBIENT, 0.6F, 1.5F),
    INSULT(Sound.ENTITY_GHAST_HURT, 0.5F, 0.7F),
    CYNICAL(Sound.BLOCK_NOTE_BLOCK_PLING, 0.4F, 0.8F),
    TRADER(Sound.ENTITY_VILLAGER_TRADE, 0.4F, 1.1F),
    GUIDE(Sound.ENTITY_VILLAGER_AMBIENT, 0.4F, 1.2F),
    LONELY(Sound.ENTITY_GHAST_AMBIENT, 0.3F, 0.6F);

    private final Sound sound;
    private final float volume;
    private final float pitch;

    PipVoice(Sound sound, float volume, float pitch) {
        this.sound = sound;
        this.volume = volume;
        this.pitch = pitch;
    }

    public Sound sound() {
        return sound;
    }

    public float volume() {
        return volume;
    }

    public float pitch() {
        return pitch;
    }
}
