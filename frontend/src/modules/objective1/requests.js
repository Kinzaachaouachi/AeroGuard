export function createObjective1Form(video, eyeTrackingCsv) {
  const form = new FormData();
  form.append('video', video);
  if (eyeTrackingCsv) form.append('eye_tracking_csv', eyeTrackingCsv);
  return form;
}

export function validateVideoFile(file) {
  if (!file) return '';
  if (file.size <= 0) return 'The selected video file is empty.';
  if (file.size > 250 * 1024 * 1024) return 'Choose a video no larger than 250 MB.';
  const supportedExtension = /\.(mp4|mov|mkv|avi|m4v)$/i.test(file.name || '');
  if (!supportedExtension && !String(file.type || '').startsWith('video/')) return 'Choose an MP4, MOV, MKV, AVI, or M4V video.';
  return '';
}
