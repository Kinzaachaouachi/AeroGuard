export function buildSearchParams(query, filters, offset = 0) {
  const params = new URLSearchParams({ q: query, limit: '12', offset: String(offset) });
  Object.entries(filters || {}).forEach(([key, value]) => { if (typeof value === 'string' && value.trim()) params.set(key, value.trim()); });
  return params;
}
