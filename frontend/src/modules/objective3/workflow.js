// Pure state machine + formatting helpers for the Objective 3 module.
// Kept free of React/DOM so it can be unit-tested with node --test in isolation, and so the
// component file only has to wire the reducer up to effects and markup.

export const initialObjective3State = {
  status: { phase: 'idle', data: null, error: null },
  days: { phase: 'idle', data: null, error: null },
  selectedDay: null,
  airports: { phase: 'idle', data: null, error: null },
  selectedAirport: null,
  flights: { phase: 'idle', data: null, error: null },
  filterTier: 'all',
  search: '',
  selectedFlightKey: null,
  detail: { phase: 'idle', data: null, error: null },
  explain: { phase: 'idle', data: null, error: null },
  // Level-B on-demand recompute (`GET .../flights/{key}?recompute=true`), kept separate
  // from `detail` so re-requesting it does not re-trigger the whole detail load/spinner.
  recompute: { phase: 'idle', data: null, error: null },
  // Bumped by RETRY so a retry re-runs the matching fetch effect even when the selection is unchanged.
  reload: { airports: 0, flights: 0, detail: 0 },
};

function loadingSlice() {
  return { phase: 'loading', data: null, error: null };
}
function loadedSlice(data) {
  return { phase: 'loaded', data, error: null };
}
function errorSlice(error) {
  return { phase: 'error', data: null, error: error?.message || String(error || 'Request failed.') };
}

export function objective3Reducer(state, action) {
  switch (action.type) {
    case 'STATUS_LOADING':
      return { ...state, status: loadingSlice() };
    case 'STATUS_LOADED':
      return { ...state, status: loadedSlice(action.payload) };
    case 'STATUS_ERROR':
      return { ...state, status: errorSlice(action.error) };

    case 'DAYS_LOADING':
      return { ...state, days: loadingSlice() };
    case 'DAYS_LOADED':
      return { ...state, days: loadedSlice(action.payload) };
    case 'DAYS_ERROR':
      return { ...state, days: errorSlice(action.error) };

    case 'SELECT_DAY':
      return {
        ...state,
        selectedDay: action.day,
        selectedAirport: null,
        selectedFlightKey: null,
        airports: initialObjective3State.airports,
        flights: initialObjective3State.flights,
        detail: initialObjective3State.detail,
        explain: initialObjective3State.explain,
        search: '',
        filterTier: 'all',
      };

    case 'AIRPORTS_LOADING':
      return { ...state, airports: loadingSlice() };
    case 'AIRPORTS_LOADED':
      return { ...state, airports: loadedSlice(action.payload) };
    case 'AIRPORTS_ERROR':
      return { ...state, airports: errorSlice(action.error) };

    case 'SELECT_AIRPORT':
      return {
        ...state,
        selectedAirport: action.airport,
        selectedFlightKey: null,
        flights: initialObjective3State.flights,
        detail: initialObjective3State.detail,
        explain: initialObjective3State.explain,
        search: '',
        filterTier: 'all',
      };

    case 'FLIGHTS_LOADING':
      return { ...state, flights: loadingSlice() };
    case 'FLIGHTS_LOADED':
      return { ...state, flights: loadedSlice(action.payload) };
    case 'FLIGHTS_ERROR':
      return { ...state, flights: errorSlice(action.error) };

    case 'SET_FILTER_TIER':
      return { ...state, filterTier: action.tier };
    case 'SET_SEARCH':
      return { ...state, search: action.value };

    case 'SELECT_FLIGHT':
      return {
        ...state,
        selectedFlightKey: action.flightKey,
        detail: initialObjective3State.detail,
        explain: initialObjective3State.explain,
        recompute: initialObjective3State.recompute,
      };

    case 'DETAIL_LOADING':
      return { ...state, detail: loadingSlice(), recompute: initialObjective3State.recompute };
    case 'DETAIL_LOADED':
      return { ...state, detail: loadedSlice(action.payload) };
    case 'DETAIL_ERROR':
      return { ...state, detail: errorSlice(action.error) };

    case 'RECOMPUTE_LOADING':
      return { ...state, recompute: loadingSlice() };
    case 'RECOMPUTE_LOADED':
      return { ...state, recompute: loadedSlice(action.payload) };
    case 'RECOMPUTE_ERROR':
      return { ...state, recompute: errorSlice(action.error) };

    case 'EXPLAIN_LOADING':
      return { ...state, explain: loadingSlice() };
    case 'EXPLAIN_LOADED':
      return { ...state, explain: loadedSlice(action.payload) };
    case 'EXPLAIN_ERROR':
      return { ...state, explain: errorSlice(action.error) };
    case 'EXPLAIN_RESET':
      return { ...state, explain: initialObjective3State.explain };

    case 'RETRY':
      return { ...state, reload: { ...state.reload, [action.slice]: (state.reload?.[action.slice] || 0) + 1 } };

    default:
      return state;
  }
}

// ---- Pure selectors / formatting helpers -------------------------------------------------

export function filterFlights(flights, { filterTier = 'all', search = '' } = {}) {
  const list = Array.isArray(flights) ? flights : [];
  const needle = search.trim().toLowerCase();
  return list.filter(flight => {
    if (filterTier !== 'all' && flight.alert !== filterTier) return false;
    if (!needle) return true;
    const haystack = `${flight.flight_number || ''} ${flight.tail || ''} ${flight.airline || ''}`.toLowerCase();
    return haystack.includes(needle);
  });
}

export function sortFlightsByDeparture(flights) {
  return [...(flights || [])].sort((a, b) => String(a.sched_dep_utc || '').localeCompare(String(b.sched_dep_utc || '')));
}

const TIER_LABELS = { green: 'On time', orange: 'Elevated risk', red: 'High risk' };
export function tierLabel(tier) {
  return TIER_LABELS[tier] || 'Unknown';
}

export function tierClass(tier) {
  return ['green', 'orange', 'red'].includes(tier) ? `objective3-tier-${tier}` : 'objective3-tier-unknown';
}

export function formatPercent(value, digits = 0) {
  if (value === null || value === undefined || Number.isNaN(Number(value))) return 'unavailable';
  return `${(Number(value) * 100).toFixed(digits)}%`;
}

export function formatMinutes(value, digits = 1) {
  if (value === null || value === undefined || Number.isNaN(Number(value))) return 'unavailable';
  const rounded = Number(value).toFixed(digits);
  return `${Number(value) > 0 ? '+' : ''}${rounded} min`;
}

export function formatThresholds(thresholds) {
  if (!thresholds) return 'Thresholds unavailable.';
  return `green below ${formatPercent(thresholds.orange)}, orange up to ${formatPercent(thresholds.red)}, red at or above ${formatPercent(thresholds.red)}.`;
}

// `sched_dep_utc`/`sched_arr_utc` arrive as ISO-8601 UTC timestamps (API_CONTRACT.md),
// e.g. "2026-04-02T06:13:00+00:00" -- but also tolerates the older space-separated shape
// ("2026-04-02 06:13:00+00:00") some cached/older responses may still carry, since `Date`
// parses a space the same way once it's swapped for a `T`. Renders just the readable
// UTC clock time, e.g. "06:13 UTC", rather than the full raw timestamp string.
export function formatSchedTime(value) {
  if (!value) return 'unavailable';
  const isoish = /^\d{4}-\d{2}-\d{2} /.test(value) ? value.replace(' ', 'T') : value;
  const parsed = new Date(isoish);
  if (Number.isNaN(parsed.getTime())) return String(value);
  const hh = String(parsed.getUTCHours()).padStart(2, '0');
  const mm = String(parsed.getUTCMinutes()).padStart(2, '0');
  return `${hh}:${mm} UTC`;
}

// `next_leg.dest` is null when the next leg is outside the bundle AND its flight_key
// failed to parse (see API_CONTRACT.md's next_leg note) -- never print "MCO-?" for an
// unknown destination; fall back to naming the flight by airline+number when we have it.
export function formatNextLegRoute(nextLeg) {
  if (!nextLeg) return 'unknown';
  const origin = nextLeg.origin || 'unknown origin';
  if (nextLeg.dest) return `${origin} → ${nextLeg.dest}`;
  if (nextLeg.airline && nextLeg.flight_number) {
    return `${origin} → unknown destination (flight ${nextLeg.airline}${nextLeg.flight_number})`;
  }
  return `${origin} → unknown destination`;
}

// `radar` is a bucket of `{ field_key: { label, unit, value } }` (see API_CONTRACT.md's
// `weather` shape) -- there is no top-level `status` string. `n_frames.value` (how many of
// the 3 expected radar frames were usable) is the authoritative outage signal; the
// `status_lag*` text fields (e.g. "image missing on server") back it up for flights where
// `n_frames` itself is unavailable.
export function isRadarOutage(radar) {
  if (!radar || typeof radar !== 'object') return false;
  const nFrames = radar.n_frames?.value;
  if (typeof nFrames === 'number') return nFrames < 3;
  return ['status_lag0', 'status_lag1', 'status_lag2'].some(key => {
    const status = String(radar[key]?.value || '').toLowerCase();
    return status.includes('outage') || status.includes('missing') || status.includes('unavailable') || status.includes('gap');
  });
}

// Short human-readable summary for the radar bucket (used where the old `radar.status`
// string was previously assumed to exist).
export function radarStatusSummary(radar) {
  if (!radar || typeof radar !== 'object') return 'unavailable';
  const nFrames = radar.n_frames?.value;
  if (typeof nFrames !== 'number') return 'unavailable';
  if (nFrames >= 3) return 'all 3 frames usable';
  if (nFrames === 0) return 'no usable frames (outage)';
  return `${nFrames} of 3 frames usable`;
}

const FALLBACK_REASON_LABELS = {
  no_api_key: 'LLM not configured for this deployment',
  llm_error: 'LLM call failed',
  number_check_failed: 'LLM numbers did not match the record',
  forced: 'Template explanation requested',
};
export function fallbackReasonLabel(reason) {
  if (!reason) return null;
  return FALLBACK_REASON_LABELS[reason] || reason;
}

export function explainSourceLabel(explain) {
  if (!explain) return '';
  return explain.source === 'llm' ? `LLM (${explain.model || 'model unavailable'})` : 'Template';
}

// Builds the per-leg series used by the aircraft-chain chart: prior legs (actual only), the
// current flight (prediction + actual once known), then the next leg (prediction + actual).
export function buildChainSeries(detail) {
  if (!detail) return [];
  const chain = Array.isArray(detail.chain) ? [...detail.chain].sort((a, b) => (a.seq_pos || 0) - (b.seq_pos || 0)) : [];
  const points = chain.map(leg => ({
    key: leg.flight_key,
    label: `Leg ${leg.seq_pos}`,
    kind: 'prior',
    actualDelayMin: leg.dep_delay_min ?? null,
    predictedDelayMin: null,
  }));

  const production = detail.prediction?.production || {};
  points.push({
    key: detail.flight?.flight_key || 'current',
    label: 'This flight',
    kind: 'current',
    actualDelayMin: detail.actual?.dep_delay_min ?? null,
    predictedDelayMin: production.delay_min ?? null,
  });

  if (detail.next_leg) {
    points.push({
      key: detail.next_leg.flight_key,
      label: 'Next leg',
      kind: 'next',
      actualDelayMin: detail.next_leg.actual_dep_delay_min ?? null,
      predictedDelayMin: detail.next_leg.pred_delay_min ?? production.next_delay_min ?? null,
    });
  }

  return points;
}

export function hasRecomputedInference(detail) {
  return !!detail?.inference?.recomputed;
}

// Flattens `inference.recomputed.max_abs_diff` (9 keys: {xgboost,fusion,production} x
// {delay_min,p_late15,next_delay_min}) into a small list for display, largest-diff first.
export function recomputedDiffRows(recomputed) {
  const diffs = recomputed?.max_abs_diff;
  if (!diffs || typeof diffs !== 'object') return [];
  return Object.entries(diffs)
    .map(([key, value]) => ({ key, value: Number(value) }))
    .sort((a, b) => Math.abs(b.value) - Math.abs(a.value));
}

// Weather field buckets ("metar" | "taf" | "radar") hold `{ field_key: { label, unit,
// value } }` -- not a `raw`/`summary` string (see API_CONTRACT.md's `weather` shape).
// Renders them as an ordered list of readable rows, dropping null/unset values.
export function weatherFieldRows(bucket) {
  if (!bucket || typeof bucket !== 'object') return [];
  return Object.values(bucket)
    .filter(field => field && field.value !== null && field.value !== undefined)
    .map(field => ({
      label: field.label,
      unit: field.unit,
      value: formatWeatherValue(field),
    }));
}

function formatWeatherValue({ unit, value }) {
  if (unit === 'bool') return value ? 'Yes' : 'No';
  // "count (of 3 expected)" reads oddly next to a number; show it as "3 of 3".
  const expected = typeof unit === 'string' ? unit.match(/^count \(of (\d+) expected\)$/) : null;
  if (expected && typeof value === 'number') return `${value} of ${expected[1]}`;
  if (typeof value === 'number') {
    const rounded = Number.isInteger(value) ? value : Math.round(value * 1000) / 1000;
    return unit ? `${rounded} ${unit}` : String(rounded);
  }
  return String(value);
}

// Display-only tidy-ups for the "Top contributing factors" list. The backend labels stay
// as they are (the explanation check relies on them); only what the page shows changes.
// "Origin Radar radar echo coverage" -> "Origin Radar echo coverage".
export function formatReasonLabel(label) {
  if (typeof label !== 'string') return label;
  return label.replace(/\b(\w+) \1\b/gi, '$1');
}

// Factor values can carry many decimals (e.g. 4.242622); show at most 2.
export function formatReasonValue(value) {
  if (typeof value === 'number' && !Number.isInteger(value)) return String(Math.round(value * 100) / 100);
  return String(value);
}
