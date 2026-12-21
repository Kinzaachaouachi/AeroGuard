export const API = import.meta.env?.VITE_API_URL || 'http://localhost:8000/api';

export function createApiClient({ baseUrl = API, fetchImpl = globalThis.fetch, timeoutMs = 45000 } = {}) {
  async function request(path, options = {}, consume = response => response) {
    const { signal: externalSignal, timeoutMs: requestTimeout = timeoutMs, ...requestOptions } = options;
    const controller = new AbortController();
    let timedOut = false;
    const timeout = setTimeout(() => { timedOut = true; controller.abort(); }, requestTimeout);
    const forwardAbort = () => controller.abort();
    if (externalSignal?.aborted) controller.abort();
    else externalSignal?.addEventListener('abort', forwardAbort, { once: true });
    const cleanup = () => {
      clearTimeout(timeout);
      externalSignal?.removeEventListener('abort', forwardAbort);
    };

    let response;
    try {
      const isMultipart = typeof FormData !== 'undefined' && requestOptions.body instanceof FormData;
      const hasBody = requestOptions.body !== undefined && requestOptions.body !== null;
      const headers = {
        ...(!isMultipart && hasBody ? { 'Content-Type': 'application/json' } : {}),
        ...(requestOptions.headers || {}),
      };
      response = await fetchImpl(`${baseUrl}${path}`, { ...requestOptions, headers, signal: controller.signal });
    } catch (error) {
      cleanup();
      if (externalSignal?.aborted) throw new Error('The request was cancelled.');
      if (timedOut || error?.name === 'AbortError') throw new Error('The request timed out. Please retry.');
      throw new Error('Could not reach the AERO API. Check the backend connection and retry.');
    }

    try {
      return await consume(response);
    } catch (error) {
      if (externalSignal?.aborted) throw new Error('The request was cancelled.');
      if (timedOut || error?.name === 'AbortError') throw new Error('The request timed out. Please retry.');
      throw error;
    } finally {
      cleanup();
    }
  }

  async function api(path, options = {}) {
    return request(path, options, async response => {
      let raw;
      try { raw = await response.text(); }
      catch { throw new Error('The API response could not be read. Please retry.'); }
      let result = null;
      if (raw) { try { result = JSON.parse(raw); } catch { result = null; } }
      if (!response.ok) throw new Error(typeof result?.detail === 'string' ? result.detail : `The API returned HTTP ${response.status}.`);
      if (!result || typeof result !== 'object' || Array.isArray(result)) throw new Error('The API returned an empty or invalid response. Please retry.');
      return result;
    });
  }

  async function apiBlob(path, options = {}) {
    return request(path, options, async response => {
      if (!response.ok) {
        let raw = '';
        try { raw = await response.text(); } catch { /* Use the HTTP status when the body cannot be read. */ }
        let payload = null;
        try { payload = JSON.parse(raw); } catch { /* Use the HTTP status when no structured detail exists. */ }
        throw new Error(typeof payload?.detail === 'string' ? payload.detail : `The API returned HTTP ${response.status}.`);
      }
      try { return await response.blob(); }
      catch { throw new Error('The report download could not be read. Please retry.'); }
    });
  }

  return { api, apiBlob, request };
}

const client = createApiClient();
export const api = client.api;
export const apiBlob = client.apiBlob;
