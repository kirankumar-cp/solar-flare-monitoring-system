(function () {
  "use strict";

  const API_BASE_URL = window.SOLAR_API_BASE_URL || "http://127.0.0.1:8000";

  async function request(path, options) {
    let response;
    try {
      response = await fetch(`${API_BASE_URL}${path}`, {
        ...options,
        headers: {
          Accept: "application/json",
          ...(options && options.headers ? options.headers : {}),
        },
        cache: "no-store",
      });
    } catch (error) {
      throw new Error("Cannot reach the FastAPI backend. Check that it is running on port 8000.");
    }

    let payload;
    try {
      payload = await response.json();
    } catch (error) {
      throw new Error(`Backend returned an unreadable response (${response.status}).`);
    }
    if (!response.ok) {
      const detail = payload && payload.detail;
      const message = typeof detail === "string"
        ? detail
        : detail && detail.message
          ? detail.message
          : `Backend request failed (${response.status}).`;
      throw new Error(message);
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
