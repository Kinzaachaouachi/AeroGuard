import test from 'node:test';
import assert from 'node:assert/strict';
import { createObjective5Requests } from './requests.js';

test('Objective 5 requests use the module endpoints and shared API function', async () => {
  const calls = [];
  const requests = createObjective5Requests((path, options) => {
    calls.push({ path, options });
    return Promise.resolve({ ready: true });
  });

  await requests.fetchStatus();
  const form = new FormData();
  form.append('sensor_text', 'motor_id,time_cycle');
  await requests.analyze(form);

  assert.equal(calls[0].path, '/objective5/status');
  assert.equal(calls[1].path, '/objective5/analyze');
  assert.equal(calls[1].options.method, 'POST');
  assert.equal(calls[1].options.body, form);
  assert.equal(calls[1].options.timeoutMs, 180000);
});
