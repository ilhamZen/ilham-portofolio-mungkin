package dev.noblecompanion.bridge;

import java.lang.reflect.Method;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;

import org.bukkit.entity.Player;

import dev.noblecompanion.NobleCompanion;

/** Optional reflection-only link to NobleProfessions. */
public final class ProfessionsBridge {

    private final NobleCompanion plugin;
    private final Map<String, Method> methods = new ConcurrentHashMap<>();
    private volatile Object api;
    private volatile boolean resolved;

    public ProfessionsBridge(NobleCompanion plugin) {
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

    public String activeJob(Player player) {
        Object value = invoke("getActiveJob", new Class<?>[]{Player.class}, player);
        return value instanceof String job && !job.isBlank() ? job : null;
    }

    public boolean purseFull(Player player) {
        Object value = invoke("isPurseFull", new Class<?>[]{Player.class}, player);
        return Boolean.TRUE.equals(value);
    }

    public int transactionCount(Player player) {
        Object value = invoke("getTransactionCount", new Class<?>[]{Player.class}, player);
        if (value instanceof Number n) {
            return n.intValue();
        }
        return 0;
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
                Class<?> type = Class.forName("dev.nobleprofessions.api.NobleProfessionsAPI");
                api = type.getMethod("get").invoke(null);
            } catch (Throwable throwable) {
                api = null;
            }
            resolved = true;
            return api;
        }
    }
}
