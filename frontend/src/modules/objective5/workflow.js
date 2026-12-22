export const MAX_IMAGE_BYTES = 20 * 1024 * 1024;
export const MAX_SENSOR_BYTES = 10 * 1024 * 1024;
const IMAGE_TYPES = new Set(['png', 'jpg', 'jpeg', 'webp', 'bmp', 'tif', 'tiff']);

export function validateObjective5Inputs({ image, sensorText }) {
  const hasSensor = typeof sensorText === 'string' && sensorText.trim().length > 0;
  if (!image && !hasSensor) return 'Add an inspection image, sensor CSV data, or both.';
  if (image) {
    const extension = image.name?.split('.').pop()?.toLowerCase();
    if (!IMAGE_TYPES.has(extension)) return 'Choose a PNG, JPEG, WEBP, BMP, TIF, or TIFF image.';
    if (!image.size) return 'The selected image is empty.';
    if (image.size > MAX_IMAGE_BYTES) return 'The image must be no larger than 20 MB.';
  }
  if (hasSensor && new TextEncoder().encode(sensorText).length > MAX_SENSOR_BYTES) {
    return 'Sensor data must be no larger than 10 MB.';
  }
  return '';
}

export function createObjective5Form({ image, sensorText }) {
  const form = new FormData();
  if (image) form.append('image', image);
  if (sensorText?.trim()) form.append('sensor_text', sensorText);
  return form;
}

export function formatProbability(value) {
  return Number.isFinite(value) ? `${(value * 100).toFixed(1)}%` : 'Unavailable';
}

export function objective5StatusLabel(status) {
  if (status === 'CRITICAL ANOMALY' || status === 'ANOMALY') return 'Anomaly indication';
  if (status === 'EARLY DEGRADATION') return 'Early degradation indication';
  if (status === 'NORMAL') return 'No anomaly indication';
  return 'Result unavailable';
}
