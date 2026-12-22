import test from 'node:test';
import assert from 'node:assert/strict';
import {
  createObjective5Form,
  formatProbability,
  objective5StatusLabel,
  validateObjective5Inputs,
} from './workflow.js';

test('Objective 5 requires an image, sensor readings, or both', () => {
  assert.match(validateObjective5Inputs({ image: null, sensorText: '' }), /Add an inspection image/);
  assert.equal(validateObjective5Inputs({ image: null, sensorText: 'motor_id,time_cycle' }), '');
});

test('Objective 5 validates image format and upload size', () => {
  assert.match(validateObjective5Inputs({ image: { name: 'engine.txt', size: 10 } }), /Choose a PNG/);
  assert.match(validateObjective5Inputs({ image: { name: 'engine.jpg', size: 21 * 1024 * 1024 } }), /20 MB/);
  assert.equal(validateObjective5Inputs({ image: { name: 'engine.webp', size: 12 } }), '');
});

test('Objective 5 multipart requests preserve optional image and pasted sensor data', async () => {
  const image = new Blob(['image bytes'], { type: 'image/png' });
  const form = createObjective5Form({ image, sensorText: 'motor_id,time_cycle\n1,1' });
  assert.equal(await form.get('image').text(), 'image bytes');
  assert.equal(form.get('sensor_text'), 'motor_id,time_cycle\n1,1');
});

test('Objective 5 result formatters handle probabilities and status labels', () => {
  assert.equal(formatProbability(0.625), '62.5%');
  assert.equal(formatProbability(Number.NaN), 'Unavailable');
  assert.equal(objective5StatusLabel('EARLY DEGRADATION'), 'Early degradation indication');
});
