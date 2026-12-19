import test from 'node:test';
import assert from 'node:assert/strict';
import { createObjective3Requests, encodeFlightKey } from './requests.js';

test('encodeFlightKey percent-encodes the pipe-delimited flight key', () => {
  const key = '2026-04-02|F9|2746|DEN|TPA|0915';
  const encoded = encodeFlightKey(key);
  assert.equal(encoded, '2026-04-02%7CF9%7C2746%7CDEN%7CTPA%7C0915');
  assert.equal(decodeURIComponent(encoded), key);
});

test('fetchStatus and fetchDays call the expected fixed paths', async () => {
  const calls = [];
  const apiFn = async (path, options) => { calls.push({ path, options }); return { ok: true }; };
  const requests = createObjective3Requests(apiFn);
  await requests.fetchStatus();
  await requests.fetchDays();
  assert.equal(calls[0].path, '/objective3/status');
  assert.equal(calls[1].path, '/objective3/days');
});

test('fetchAirports omits the query string when no date is given and includes it otherwise', async () => {
  const calls = [];
  const apiFn = async path => { calls.push(path); return {}; };
  const requests = createObjective3Requests(apiFn);
  await requests.fetchAirports();
  await requests.fetchAirports('2026-08-14');
  assert.equal(calls[0], '/objective3/airports');
  assert.equal(calls[1], '/objective3/airports?date=2026-08-14');
});

test('fetchFlights requires airport and date and builds a query string', async () => {
  const calls = [];
  const apiFn = async path => { calls.push(path); return {}; };
  const requests = createObjective3Requests(apiFn);
  await requests.fetchFlights('DEN', '2026-04-02');
  assert.equal(calls[0], '/objective3/flights?airport=DEN&date=2026-04-02');
});

test('fetchFlightDetail encodes the flight key in the path', async () => {
  const calls = [];
  const apiFn = async path => { calls.push(path); return {}; };
  const requests = createObjective3Requests(apiFn);
  await requests.fetchFlightDetail('2026-04-02|F9|2746|DEN|TPA|0915');
  assert.equal(calls[0], '/objective3/flights/2026-04-02%7CF9%7C2746%7CDEN%7CTPA%7C0915');
});

test('fetchFlightDetail omits the recompute query string by default', async () => {
  const calls = [];
  const apiFn = async (path, options) => { calls.push({ path, options }); return {}; };
  const requests = createObjective3Requests(apiFn);
  await requests.fetchFlightDetail('2026-04-02|F9|2746|DEN|TPA|0915', { signal: 'abort-signal' });
  assert.equal(calls[0].path, '/objective3/flights/2026-04-02%7CF9%7C2746%7CDEN%7CTPA%7C0915');
  assert.deepEqual(calls[0].options, { signal: 'abort-signal' });
});

test('fetchFlightDetail appends ?recompute=true and strips it from the fetch options', async () => {
  const calls = [];
  const apiFn = async (path, options) => { calls.push({ path, options }); return {}; };
  const requests = createObjective3Requests(apiFn);
  await requests.fetchFlightDetail('2026-04-02|F9|2746|DEN|TPA|0915', {
    recompute: true, signal: 'abort-signal',
  });
  assert.equal(
    calls[0].path,
    '/objective3/flights/2026-04-02%7CF9%7C2746%7CDEN%7CTPA%7C0915?recompute=true',
  );
  assert.deepEqual(calls[0].options, { signal: 'abort-signal' });
});

test('explainFlight posts a JSON body with force_template and encodes the key', async () => {
  const calls = [];
  const apiFn = async (path, options) => { calls.push({ path, options }); return { source: 'template' }; };
  const requests = createObjective3Requests(apiFn);
  await requests.explainFlight('2026-04-02|F9|2746|DEN|TPA|0915', { forceTemplate: true });
  assert.equal(calls[0].path, '/objective3/flights/2026-04-02%7CF9%7C2746%7CDEN%7CTPA%7C0915/explain');
  assert.equal(calls[0].options.method, 'POST');
  assert.deepEqual(JSON.parse(calls[0].options.body), { force_template: true });
});

test('explainFlight defaults force_template to false', async () => {
  const calls = [];
  const apiFn = async (path, options) => { calls.push({ path, options }); return {}; };
  const requests = createObjective3Requests(apiFn);
  await requests.explainFlight('key');
  assert.deepEqual(JSON.parse(calls[0].options.body), { force_template: false });
});
