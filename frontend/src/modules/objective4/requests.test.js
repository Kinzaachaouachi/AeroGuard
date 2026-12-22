import test from 'node:test';
import assert from 'node:assert/strict';
import { createObjective4Form, validateObjective4Video } from './requests.js';

test('Objective 4 upload form contains only the recorded video', async () => {
  const video = new Blob(['video bytes'], { type: 'video/mp4' });
  const form = createObjective4Form(video);
  assert.equal(await form.get('video').text(), 'video bytes');
  assert.equal(form.get('video').type, 'video/mp4');
  assert.deepEqual([...form.keys()], ['video']);
});

test('Objective 4 validates supported video files and upload limits', () => {
  assert.equal(validateObjective4Video({ name: 'inspection.MP4', type: '', size: 10 }), '');
  assert.match(validateObjective4Video({ name: 'notes.txt', type: 'text/plain', size: 10 }), /Choose an MP4/);
  assert.match(validateObjective4Video({ name: 'empty.mp4', type: 'video/mp4', size: 0 }), /empty/);
  assert.match(validateObjective4Video({ name: 'inspection.mov', type: 'video/quicktime', size: 251 * 1024 * 1024 }), /250 MB/);
});
