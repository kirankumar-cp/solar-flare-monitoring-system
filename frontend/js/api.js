(function () {
  "use strict";

  const API_BASE_URL = window.SOLAR_API_BASE_URL || "https://solar-flare-monitoring-system.onrender.com";

  async function request(path, options) {
    const endpoint = `${API_BASE_URL.replace(/\/+$/, "")}${path}`;
    let response;
    try {
      response = await fetch(endpoint, {
        ...options,
        headers: {
          Accept: "application/json",
          ...(options && options.headers ? options.headers : {}),
        },
        cache: "no-store",
      });
    } catch (error) {
      const reason = error instanceof Error ? error.message : String(error);
      console.error(`[SolarApi] Network or CORS failure for ${path}`, {
        endpoint,
        reason,
        error,
      });
      throw new Error(`Cannot reach the FastAPI backend at ${path}: ${reason}`);
    }

    let payload;
    try {
      payload = await response.json();
    } catch (error) {
      console.error(`[SolarApi] Invalid JSON from ${path}`, {
        endpoint,
        status: response.status,
        error,
      });
      throw new Error(`Backend returned an unreadable response for ${path} (HTTP ${response.status}).`);
    }
    if (!response.ok) {
      const detail = payload && payload.detail;
      const message = typeof detail === "string"
        ? detail
        : detail && detail.message
          ? detail.message
          : `Backend request failed (${response.status}).`;
      console.error(`[SolarApi] HTTP ${response.status} for ${path}`, {
        endpoint,
        detail,
      });
      throw new Error(`Backend request failed for ${path} (HTTP ${response.status}): ${message}`);
    }
    return payload;
  }

  window.SolarApi = Object.freeze({
    current: () => request("/api/solar/current"),
    history: (limit = 500) => request(`/api/solar/history?limit=${encodeURIComponent(limit)}`),
    status: (limit = 500) => request(`/api/solar/status?limit=${encodeURIComponent(limit)}`),
    probabilities: () => request("/api/solar/probabilities"),
    live: () => request("/api/solar/live"),
    databaseStatus: () => request("/api/database/status"),
    nasaStatus: () => request("/api/nasa/status"),
    nasaEvents: () => request("/api/nasa/events"),
    nasaCmeEvents: () => request("/api/nasa/cme-events"),
    earthImage: () => request("/api/earth/image"),
    refresh: () => request("/api/solar/refresh", { method: "POST" }),
  });
})();
