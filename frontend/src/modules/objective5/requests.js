import { api } from '../../shared/api/client.js';

export function createObjective5Requests(apiFn = api) {
  return {
    fetchStatus: ({ signal } = {}) => apiFn('/objective5/status', { signal }),
    analyze: (form, { signal } = {}) => apiFn('/objective5/analyze', {
      method: 'POST',
      body: form,
      signal,
      timeoutMs: 180000,
    }),
  };
}

export const objective5Requests = createObjective5Requests();
