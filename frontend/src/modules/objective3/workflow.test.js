import test from 'node:test';
import assert from 'node:assert/strict';
import {
  buildChainSeries, explainSourceLabel, fallbackReasonLabel, filterFlights, formatMinutes,
  formatNextLegRoute, formatPercent, formatSchedTime,
  hasRecomputedInference, initialObjective3State, isRadarOutage, objective3Reducer, radarStatusSummary,
  recomputedDiffRows, sortFlightsByDeparture, tierClass, tierLabel, weatherFieldRows,
  formatReasonLabel, formatReasonValue,
} from './workflow.js';

test('status, days, airports, flights, detail and explain transition loading -> loaded', () => {
  let state = initialObjective3State;
  state = objective3Reducer(state, { type: 'STATUS_LOADING' });
  assert.equal(state.status.phase, 'loading');
  state = objective3Reducer(state, { type: 'STATUS_LOADED', payload: { ready: true, level: 'A' } });
  assert.equal(state.status.phase, 'loaded');
  assert.equal(state.status.data.level, 'A');

  state = objective3Reducer(state, { type: 'DAYS_LOADED', payload: { days: [{ date: '2026-04-02' }] } });
  state = objective3Reducer(state, { type: 'SELECT_DAY', day: { date: '2026-04-02' } });
  assert.equal(state.selectedDay.date, '2026-04-02');
  assert.equal(state.airports.phase, 'idle');

  state = objective3Reducer(state, { type: 'AIRPORTS_LOADING' });
  assert.equal(state.airports.phase, 'loading');
  state = objective3Reducer(state, { type: 'AIRPORTS_LOADED', payload: { airports: [{ code: 'DEN' }] } });
  assert.equal(state.airports.data.airports[0].code, 'DEN');

  state = objective3Reducer(state, { type: 'SELECT_AIRPORT', airport: 'DEN' });
  assert.equal(state.selectedAirport, 'DEN');

  state = objective3Reducer(state, { type: 'FLIGHTS_LOADING' });
  state = objective3Reducer(state, { type: 'FLIGHTS_LOADED', payload: { flights: [] } });
  assert.equal(state.flights.phase, 'loaded');

  state = objective3Reducer(state, { type: 'SELECT_FLIGHT', flightKey: 'fk-1' });
  assert.equal(state.selectedFlightKey, 'fk-1');
  state = objective3Reducer(state, { type: 'DETAIL_LOADING' });
  state = objective3Reducer(state, { type: 'DETAIL_LOADED', payload: { flight: { flight_key: 'fk-1' } } });
  assert.equal(state.detail.data.flight.flight_key, 'fk-1');

  state = objective3Reducer(state, { type: 'EXPLAIN_LOADING' });
  assert.equal(state.explain.phase, 'loading');
  state = objective3Reducer(state, { type: 'EXPLAIN_LOADED', payload: { text: 'ok', source: 'template' } });
  assert.equal(state.explain.data.source, 'template');
});

test('loading -> error transitions capture a readable message for every slice', () => {
  let state = initialObjective3State;
  state = objective3Reducer(state, { type: 'STATUS_LOADING' });
  state = objective3Reducer(state, { type: 'STATUS_ERROR', error: new Error('offline') });
  assert.equal(state.status.phase, 'error');
  assert.equal(state.status.error, 'offline');

  state = objective3Reducer(state, { type: 'DAYS_ERROR', error: new Error('days down') });
  assert.equal(state.days.error, 'days down');

  state = objective3Reducer(state, { type: 'AIRPORTS_ERROR', error: 'plain string error' });
  assert.equal(state.airports.error, 'plain string error');

  state = objective3Reducer(state, { type: 'FLIGHTS_ERROR', error: new Error('flights down') });
  assert.equal(state.flights.error, 'flights down');

  state = objective3Reducer(state, { type: 'DETAIL_ERROR', error: new Error('detail down') });
  assert.equal(state.detail.error, 'detail down');

  state = objective3Reducer(state, { type: 'EXPLAIN_ERROR', error: new Error('explain down') });
  assert.equal(state.explain.error, 'explain down');
});

test('selecting a new day clears downstream airport/flight/detail/explain state', () => {
  let state = { ...initialObjective3State, selectedAirport: 'DEN', selectedFlightKey: 'fk-1', search: 'abc', filterTier: 'red' };
  state = objective3Reducer(state, { type: 'SELECT_DAY', day: { date: '2026-08-14' } });
  assert.equal(state.selectedAirport, null);
  assert.equal(state.selectedFlightKey, null);
  assert.equal(state.search, '');
  assert.equal(state.filterTier, 'all');
});

test('filterFlights handles an empty flight list', () => {
  assert.deepEqual(filterFlights(undefined, {}), []);
  assert.deepEqual(filterFlights([], { filterTier: 'red' }), []);
});

test('filterFlights filters by tier and by flight number / tail search text', () => {
  const flights = [
    { flight_key: 'a', alert: 'red', flight_number: '2746', tail: 'N652FR', airline: 'F9' },
    { flight_key: 'b', alert: 'green', flight_number: '100', tail: 'N900AA', airline: 'AA' },
  ];
  assert.deepEqual(filterFlights(flights, { filterTier: 'red', search: '' }).map(f => f.flight_key), ['a']);
  assert.deepEqual(filterFlights(flights, { filterTier: 'all', search: 'n900aa' }).map(f => f.flight_key), ['b']);
  assert.deepEqual(filterFlights(flights, { filterTier: 'all', search: '2746' }).map(f => f.flight_key), ['a']);
});

test('sortFlightsByDeparture orders by sched_dep_utc ascending', () => {
  const flights = [{ flight_key: 'b', sched_dep_utc: '2026-04-02T12:00:00Z' }, { flight_key: 'a', sched_dep_utc: '2026-04-02T05:00:00Z' }];
  assert.deepEqual(sortFlightsByDeparture(flights).map(f => f.flight_key), ['a', 'b']);
});

test('tier formatting helpers produce stable text labels', () => {
  assert.equal(tierLabel('red'), 'High risk');
  assert.equal(tierLabel('orange'), 'Elevated risk');
  assert.equal(tierLabel('green'), 'On time');
  assert.equal(tierLabel('bogus'), 'Unknown');
  assert.equal(tierClass('red'), 'objective3-tier-red');
  assert.equal(tierClass('bogus'), 'objective3-tier-unknown');
});

test('formatPercent and formatMinutes handle missing values and signs', () => {
  assert.equal(formatPercent(null), 'unavailable');
  assert.equal(formatPercent(0.2367, 1), '23.7%');
  assert.equal(formatMinutes(undefined), 'unavailable');
  assert.equal(formatMinutes(-1.52), '-1.5 min');
  assert.equal(formatMinutes(4.94), '+4.9 min');
});

// Fixtures below are captured from a real `GET /api/objective3/flights/{key}` response
// (scratch uvicorn run against the real backend during the integration pass) -- the
// `weather.*.radar` bucket has no top-level `status` string; it is `{ field_key: { label,
// unit, value } }`, with `n_frames.value` as the authoritative outage signal.
const RADAR_OK_FIXTURE = {
  share_ge20: { label: 'Radar echo coverage >=20 dBZ (% of pixels)', unit: 'percent', value: 33.673 },
  n_frames: { label: 'Usable radar frames (of 3)', unit: 'count (of 3 expected)', value: 3 },
  status_lag0: { label: 'Radar frame status (newest)', unit: 'text', value: 'ok' },
  status_lag1: { label: 'Radar frame status (previous)', unit: 'text', value: 'ok' },
  status_lag2: { label: 'Radar frame status (oldest)', unit: 'text', value: 'ok' },
};
const RADAR_OUTAGE_FIXTURE = {
  share_ge20: { label: 'Radar echo coverage >=20 dBZ (% of pixels)', unit: 'percent', value: null },
  n_frames: { label: 'Usable radar frames (of 3)', unit: 'count (of 3 expected)', value: 0 },
  status_lag0: { label: 'Radar frame status (newest)', unit: 'text', value: 'image missing on server' },
  status_lag1: { label: 'Radar frame status (previous)', unit: 'text', value: 'image missing on server' },
  status_lag2: { label: 'Radar frame status (oldest)', unit: 'text', value: 'image missing on server' },
};

test('isRadarOutage reads n_frames.value from the real weather.radar bucket shape', () => {
  assert.equal(isRadarOutage(RADAR_OUTAGE_FIXTURE), true);
  assert.equal(isRadarOutage(RADAR_OK_FIXTURE), false);
  assert.equal(isRadarOutage({ n_frames: { value: 2 } }), true);
  assert.equal(isRadarOutage(undefined), false);
});

test('isRadarOutage falls back to status_lag* text when n_frames is unavailable', () => {
  assert.equal(isRadarOutage({ status_lag0: { value: 'data gap' } }), true);
  assert.equal(isRadarOutage({ status_lag0: { value: 'ok' } }), false);
});

test('radarStatusSummary describes the frame count', () => {
  assert.equal(radarStatusSummary(RADAR_OK_FIXTURE), 'all 3 frames usable');
  assert.equal(radarStatusSummary(RADAR_OUTAGE_FIXTURE), 'no usable frames (outage)');
  assert.equal(radarStatusSummary({ n_frames: { value: 1 } }), '1 of 3 frames usable');
  assert.equal(radarStatusSummary(undefined), 'unavailable');
});

test('weatherFieldRows renders the real { field_key: {label,unit,value} } bucket shape, dropping nulls', () => {
  const metarFixture = {
    age_min: { label: 'METAR age (minutes)', unit: 'minutes', value: 57.0 },
    gust_kt: { label: 'Wind gust (kt)', unit: 'knots', value: null },
    ts_weather: { label: 'Thunderstorm reported in METAR body', unit: 'bool', value: false },
  };
  const rows = weatherFieldRows(metarFixture);
  assert.deepEqual(rows, [
    { label: 'METAR age (minutes)', unit: 'minutes', value: '57 minutes' },
    { label: 'Thunderstorm reported in METAR body', unit: 'bool', value: 'No' },
  ]);
  assert.deepEqual(weatherFieldRows(undefined), []);
  assert.deepEqual(weatherFieldRows(null), []);
});

// Bug fix regression: `share_ge40` is already a percent 0-100 from the backend (fixed unit
// "percent", not the old mislabeled "fraction 0-1"), and must render as that raw number, not
// multiplied by 100 again. Real bundled example: flight 2026-08-14|OO|5336|ORD|CRW|0700's
// origin x_o_radar_share_ge40 = 1.302 (-> "1.302 percent", never "130.2 percent"). Also covers
// `max_dbz_near`'s "no echo" sentinel, which the backend now surfaces as the string "no echo"
// (unit cleared) instead of a misleading "-35 dBZ".
test('weatherFieldRows renders the fixed radar share_ge40/max_dbz_near units', () => {
  const radarFixture = {
    share_ge40: { label: 'Radar echo coverage >=40 dBZ (% of pixels)', unit: 'percent', value: 1.302 },
    max_dbz_near: { label: 'Max nearby radar reflectivity (dBZ, or no echo)', unit: '', value: 'no echo' },
  };
  const rows = weatherFieldRows(radarFixture);
  assert.deepEqual(rows, [
    { label: 'Radar echo coverage >=40 dBZ (% of pixels)', unit: 'percent', value: '1.302 percent' },
    { label: 'Max nearby radar reflectivity (dBZ, or no echo)', unit: '', value: 'no echo' },
  ]);
});

test('recomputedDiffRows flattens max_abs_diff, largest first, and handles a missing field', () => {
  const recomputed = {
    matches_frozen: true,
    max_abs_diff: {
      xgboost_delay_min: 0.0, fusion_delay_min: 0.0000186, production_delay_min: 0.0000093,
    },
  };
  const rows = recomputedDiffRows(recomputed);
  assert.equal(rows[0].key, 'fusion_delay_min');
  assert.equal(rows.length, 3);
  assert.deepEqual(recomputedDiffRows(null), []);
  assert.deepEqual(recomputedDiffRows({}), []);
});

test('fallbackReasonLabel and explainSourceLabel describe the explain payload', () => {
  assert.equal(fallbackReasonLabel(null), null);
  assert.equal(fallbackReasonLabel('no_api_key'), 'LLM not configured for this deployment');
  assert.equal(fallbackReasonLabel('something_new'), 'something_new');
  assert.equal(explainSourceLabel({ source: 'llm', model: 'openai/gpt-oss-20b' }), 'LLM (openai/gpt-oss-20b)');
  assert.equal(explainSourceLabel({ source: 'template' }), 'Template');
});

test('buildChainSeries orders prior legs, the current flight, then the next leg', () => {
  const detail = {
    flight: { flight_key: 'fk-current' },
    chain: [
      { seq_pos: 2, flight_key: 'fk-2', dep_delay_min: 5 },
      { seq_pos: 1, flight_key: 'fk-1', dep_delay_min: -2 },
    ],
    prediction: { production: { delay_min: 3.1, next_delay_min: -4.94 } },
    actual: { dep_delay_min: 18 },
    next_leg: { flight_key: 'fk-next', pred_delay_min: -4.94, actual_dep_delay_min: -3 },
  };
  const series = buildChainSeries(detail);
  assert.deepEqual(series.map(p => p.label), ['Leg 1', 'Leg 2', 'This flight', 'Next leg']);
  assert.equal(series[0].actualDelayMin, -2);
  assert.equal(series[2].predictedDelayMin, 3.1);
  assert.equal(series[2].actualDelayMin, 18);
  assert.equal(series[3].predictedDelayMin, -4.94);
});

test('buildChainSeries returns an empty array without a detail payload', () => {
  assert.deepEqual(buildChainSeries(null), []);
});

test('RECOMPUTE_LOADING/LOADED/ERROR transition the recompute slice independently of detail', () => {
  let state = initialObjective3State;
  state = objective3Reducer(state, { type: 'SELECT_FLIGHT', flightKey: 'fk-1' });
  state = objective3Reducer(state, { type: 'DETAIL_LOADED', payload: { flight: { flight_key: 'fk-1' } } });
  state = objective3Reducer(state, { type: 'RECOMPUTE_LOADING' });
  assert.equal(state.recompute.phase, 'loading');
  assert.equal(state.detail.phase, 'loaded'); // unaffected by a recompute in flight
  state = objective3Reducer(state, {
    type: 'RECOMPUTE_LOADED',
    payload: { recomputed: { matches_frozen: true } },
  });
  assert.equal(state.recompute.data.recomputed.matches_frozen, true);

  state = objective3Reducer(state, { type: 'RECOMPUTE_ERROR', error: new Error('recompute down') });
  assert.equal(state.recompute.phase, 'error');
  assert.equal(state.recompute.error, 'recompute down');
});

test('selecting a new flight or reloading its detail clears a stale recompute result', () => {
  let state = { ...initialObjective3State, recompute: { phase: 'loaded', data: { matches_frozen: true }, error: null } };
  state = objective3Reducer(state, { type: 'SELECT_FLIGHT', flightKey: 'fk-2' });
  assert.equal(state.recompute.phase, 'idle');

  state = { ...initialObjective3State, recompute: { phase: 'loaded', data: { matches_frozen: true }, error: null } };
  state = objective3Reducer(state, { type: 'DETAIL_LOADING' });
  assert.equal(state.recompute.phase, 'idle');
});

// The backend now normalizes every timestamp to strict ISO-8601 (API_CONTRACT.md's "C" polish),
// e.g. "2026-04-02T06:13:00+00:00" -- but formatSchedTime must stay robust to the older
// space-separated shape too (real bundle CSV export format, in case a cached/older response
// still carries it), since `Date` parses a space the same way once it's swapped for a `T`.
test('formatSchedTime renders a readable UTC clock time for both ISO and space-separated timestamps', () => {
  assert.equal(formatSchedTime('2026-04-02T06:13:00+00:00'), '06:13 UTC');
  assert.equal(formatSchedTime('2026-04-02 06:13:00+00:00'), '06:13 UTC');
  assert.equal(formatSchedTime('2026-08-14T23:05:00+00:00'), '23:05 UTC');
  assert.equal(formatSchedTime(null), 'unavailable');
  assert.equal(formatSchedTime(undefined), 'unavailable');
  assert.equal(formatSchedTime('not-a-date'), 'not-a-date');
});

// real-payload-shaped fixture (B: next_leg parsed from the flight_key when the next leg is
// not itself in the bundle -- a real example from the service: flight_key
// "2026-04-02|F9|2746|DEN|TPA|0013", next leg "2026-04-02|F9|2340|TPA|PHL|0720", not bundled).
test('formatNextLegRoute prints the parsed dest when the next leg is not in the bundle', () => {
  const notInBundle = {
    flight_key: '2026-04-02|F9|2340|TPA|PHL|0720', origin: 'TPA', dest: 'PHL',
    airline: 'F9', flight_number: '2340', sched_dep_local_hhmm: '0720', sched_dep_utc: null,
    pred_delay_min: -4.94, actual_dep_delay_min: -3.0, in_bundle: false,
  };
  assert.equal(formatNextLegRoute(notInBundle), 'TPA → PHL');
});

test('formatNextLegRoute never prints "XXX-?" when dest could not be parsed at all', () => {
  const unparseable = { flight_key: 'bogus', origin: 'TPA', dest: null, airline: null, flight_number: null };
  const text = formatNextLegRoute(unparseable);
  assert.ok(!text.includes('?'));
  assert.equal(text, 'TPA → unknown destination');
});

test('hasRecomputedInference reflects the inference.recomputed field', () => {
  assert.equal(hasRecomputedInference({ inference: { recomputed: { matches_frozen: true } } }), true);
  assert.equal(hasRecomputedInference({ inference: { recomputed: null } }), false);
  assert.equal(hasRecomputedInference(null), false);
});

test('weatherFieldRows shows radar frame counts as "N of 3"', () => {
  const rows = weatherFieldRows({
    n_frames: { label: 'Usable radar frames (of 3)', unit: 'count (of 3 expected)', value: 3 },
  });
  assert.equal(rows[0].value, '3 of 3');
});

test('formatReasonLabel drops a repeated word and formatReasonValue keeps 2 decimals', () => {
  assert.equal(formatReasonLabel('Origin Radar radar echo coverage >=20 dBZ (% of pixels)'), 'Origin Radar echo coverage >=20 dBZ (% of pixels)');
  assert.equal(formatReasonLabel('Previous leg departure delay (minutes)'), 'Previous leg departure delay (minutes)');
  assert.equal(formatReasonValue(4.242622), '4.24');
  assert.equal(formatReasonValue(-6), '-6');
  assert.equal(formatReasonValue('VFR'), 'VFR');
});
