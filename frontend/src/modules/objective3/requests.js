// Thin request layer for Objective 3 (flight delay & propagation prediction).
// Every call goes through the shared API client (frontend/src/shared/api/client.js) so error
// handling, timeouts, and JSON parsing stay in one place. The factory below accepts an injected
// `apiFn` so tests can assert on the exact path/options without hitting the network.
import { api as sharedApi } from '../../shared/api/client.js';

export const BASE_PATH = '/objective3';

// `flight_key` has the shape `YYYY-MM-DD|AIRLINE|NUMBER|ORIGIN|DEST|HHMM` and must be
// percent-encoded as a whole path segment (encodeURIComponent turns `|` into `%7C`).
export function encodeFlightKey(flightKey) {
  return encodeURIComponent(String(flightKey));
}

export function createObjective3Requests(apiFn = sharedApi) {
  return {
    fetchStatus(options) {
      return apiFn(`${BASE_PATH}/status`, options);
    },

    fetchDays(options) {
      return apiFn(`${BASE_PATH}/days`, options);
    },

    fetchAirports(date, options) {
      const query = date ? `?${new URLSearchParams({ date })}` : '';
      return apiFn(`${BASE_PATH}/airports${query}`, options);
    },

    fetchFlights(airport, date, options) {
      const query = new URLSearchParams({ airport, date });
      return apiFn(`${BASE_PATH}/flights?${query}`, options);
    },

    // `options` is the usual fetch-option bag (e.g. `{ signal }`) plus an optional
    // `recompute: true` to ask the backend to recompute this flight's prediction live
    // through the Level-B engine (`GET .../flights/{key}?recompute=true`, see
    // API_CONTRACT.md); `recompute` is stripped before being passed through to `apiFn`.
    fetchFlightDetail(flightKey, options = {}) {
      const { recompute, ...fetchOptions } = options;
      const query = recompute ? '?recompute=true' : '';
      return apiFn(`${BASE_PATH}/flights/${encodeFlightKey(flightKey)}${query}`, fetchOptions);
    },

    explainFlight(flightKey, { forceTemplate = false } = {}, options) {
      return apiFn(`${BASE_PATH}/flights/${encodeFlightKey(flightKey)}/explain`, {
        ...options,
        method: 'POST',
        body: JSON.stringify({ force_template: !!forceTemplate }),
      });
    },
  };
}

export const objective3Requests = createObjective3Requests();
