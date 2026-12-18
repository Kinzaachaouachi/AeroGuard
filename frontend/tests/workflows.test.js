import test from 'node:test';
import assert from 'node:assert/strict';
import { buildSearchParams } from '../src/modules/objective2/searchParams.js';
import { createObjective1Form, validateVideoFile } from '../src/modules/objective1/requests.js';

test('historical archive requests retain the API filters and pagination contract', () => {
  const params = buildSearchParams('  engine failure ', { year: ' 1998 ', aircraft: '', weather: ' VMC ' }, 24);
  assert.equal(params.get('q'), '  engine failure ');
  assert.equal(params.get('limit'), '12');
  assert.equal(params.get('offset'), '24');
  assert.equal(params.get('year'), '1998');
  assert.equal(params.get('weather'), 'VMC');
  assert.equal(params.has('aircraft'), false);
});

test('Objective 1 upload form preserves required video and optional eye tracking fields', async () => {
  const video = new Blob(['video bytes'], { type: 'video/mp4' });
  const tracking = new Blob(['timestamp,gaze_angle_x'], { type: 'text/csv' });
  const form = createObjective1Form(video, tracking);
  assert.equal(await form.get('video').text(), 'video bytes');
  assert.equal(form.get('video').type, 'video/mp4');
  assert.equal(await form.get('eye_tracking_csv').text(), 'timestamp,gaze_angle_x');
  assert.equal(form.get('eye_tracking_csv').type, 'text/csv');
  assert.deepEqual([...form.keys()], ['video', 'eye_tracking_csv']);
  assert.equal(createObjective1Form(video, null).has('eye_tracking_csv'), false);
});

test('Objective 1 validates uploaded video size and supported media types', () => {
  assert.equal(validateVideoFile({ name: 'flight.MP4', type: '', size: 10 }), '');
  assert.match(validateVideoFile({ name: 'notes.txt', type: 'text/plain', size: 10 }), /Choose an MP4/);
  assert.match(validateVideoFile({ name: 'flight.mov', type: 'video/quicktime', size: 251 * 1024 * 1024 }), /250 MB/);
  assert.match(validateVideoFile({ name: 'empty.mp4', type: 'video/mp4', size: 0 }), /empty/);
});
