import test from 'node:test';
import assert from 'node:assert/strict';
import { createApiClient } from '../src/shared/api/client.js';

function response(body, { status = 200, headers = {} } = {}) {
  return new Response(body, { status, headers });
}

test('shared API client parses successful JSON objects', async () => {
  const client = createApiClient({ baseUrl: 'https://aero.test/api', fetchImpl: async url => { assert.equal(url, 'https://aero.test/api/health'); return response('{"status":"ok"}'); } });
  assert.deepEqual(await client.api('/health'), { status: 'ok' });
});

test('bodyless requests omit JSON content type while JSON bodies retain it', async () => {
  const client = createApiClient({ fetchImpl: async (_url, options) => {
    if (options.method === 'POST') assert.equal(options.headers['Content-Type'], 'application/json');
    else assert.equal(options.headers['Content-Type'], undefined);
    return response('{"status":"ok"}');
  } });

  await client.api('/health');
  await client.api('/check', { method: 'POST', body: JSON.stringify({ ready: true }) });
});

test('shared API client reports server detail and rejects malformed success payloads', async () => {
  const failed = createApiClient({ fetchImpl: async () => response('{"detail":"Record unavailable"}', { status: 404 }) });
  await assert.rejects(failed.api('/events/1'), /Record unavailable/);
  const malformed = createApiClient({ fetchImpl: async () => response('<html>bad gateway</html>') });
  await assert.rejects(malformed.api('/health'), /empty or invalid response/);
  const array = createApiClient({ fetchImpl: async () => response('[]') });
  await assert.rejects(array.api('/health'), /empty or invalid response/);
});

test('multipart uploads leave content type to the browser so boundaries are included', async () => {
  const file = new Blob(['test'], { type: 'video/mp4' });
  const form = new FormData(); form.append('video', file, 'recording.mp4');
  const client = createApiClient({ fetchImpl: async (_url, options) => {
    assert.equal(options.headers['Content-Type'], undefined);
    assert.equal(options.body, form);
    return response('{"job_id":"j1"}');
  } });
  assert.deepEqual(await client.api('/objective1/analyze', { method: 'POST', body: form }), { job_id: 'j1' });
});

test('shared API client supports downloads and caller cancellation', async () => {
  const client = createApiClient({ fetchImpl: async (_url, options) => {
    if (options.signal.aborted) throw new DOMException('Aborted', 'AbortError');
    return response('report data');
  } });
  const blob = await client.apiBlob('/objective1/jobs/j1/report');
  assert.equal(await blob.text(), 'report data');
  const controller = new AbortController(); controller.abort();
  await assert.rejects(client.api('/health', { signal: controller.signal }), /request was cancelled/);
});

test('shared API timeout remains active while the response body is being read', async () => {
  const client = createApiClient({ timeoutMs: 5, fetchImpl: async (_url, options) => ({
    ok: true,
    status: 200,
    text: () => new Promise((_resolve, reject) => options.signal.addEventListener('abort', () => reject(new DOMException('Aborted', 'AbortError')), { once: true })),
  }) });
  await assert.rejects(client.api('/health'), /request timed out/);
});

test('shared API client converts transport failures into a retryable connection message', async () => {
  const client = createApiClient({ fetchImpl: async () => { throw new TypeError('socket disconnected'); } });
  await assert.rejects(client.api('/health'), /Could not reach the AERO API/);
});
