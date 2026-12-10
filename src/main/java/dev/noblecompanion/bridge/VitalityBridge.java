package dev.noblecompanion.bridge;

import java.lang.reflect.Method;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;

import org.bukkit.entity.Player;

import dev.noblecompanion.NobleCompanion;

public final class VitalityBridge {

    private final NobleCompanion plugin;
    private final Map<String, Method> methods = new ConcurrentHashMap<>();
    private volatile Object api;
    private volatile boolean resolved;

    public VitalityBridge(NobleCompanion plugin) {
        this.plugin = plugin;
    }

    public boolean available() {
        return api() != null;
    }

    public void refresh() {
        resolved = false;
        api = null;
        methods.clear();
        api();
    }

    public double staminaPercent(Player player) {
        Object value = invoke("getStaminaPercent", new Class<?>[]{Player.class}, player);
        return value instanceof Number number ? number.doubleValue() : 1.0D;
    }

    public int plagueStage(Player player) {
        Object value = invoke("getPlagueStage", new Class<?>[]{Player.class}, player);
        return value instanceof Integer integer ? integer : 0;
    }

    public boolean cureStage(Player player) {
        Object value = invoke("curePlagueStage", new Class<?>[]{Player.class, int.class}, player, 1);
        return Boolean.TRUE.equals(value);
    }

    public void restore(Player player, double amount) {
        if (amount <= 0.0D) {
            return;
        }
        try {
            invoke("restoreStamina", new Class<?>[]{Player.class, double.class}, player, amount);
        } catch (Throwable ignored) {
            // NobleVitality is optional.
        }
    }

    private Object invoke(String name, Class<?>[] parameters, Object... arguments) {
        Object handle = api();
        if (handle == null) {
            return null;
        }
        try {
            String key = name + java.util.Arrays.toString(parameters);
            Method method = methods.get(key);
            if (method == null) {
                method = handle.getClass().getMethod(name, parameters);
                method.setAccessible(true);
                methods.put(key, method);
            }
            return method.invoke(handle, arguments);
        } catch (Throwable throwable) {
            return null;
        }
    }

    private Object api() {
        if (resolved) {
            return api;
        }
        synchronized (this) {
            if (resolved) {
                return api;
            }
            try {
                Class<?> type = Class.forName("dev.noblevitality.api.VitalityAPI");
                api = type.getMethod("get").invoke(null);
            } catch (Throwable throwable) {
                api = null;
            }
            resolved = true;
            return api;
        }
    }
}
