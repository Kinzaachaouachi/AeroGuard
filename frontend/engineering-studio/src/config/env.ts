/**
 * Central frontend environment configuration.
 *
 * Only public, non-secret values belong here. Provider keys and other secrets
 * must never be exposed through Vite environment variables because everything
 * prefixed with `VITE_` is bundled into the client.
 */

export const DEFAULT_ORCHESTRATION_API_URL = 'http://127.0.0.1:8000'
export const DEFAULT_RAG_API_BASE_URL = 'http://127.0.0.1:8088'
export const DEFAULT_API_MODE: ApiMode = 'live'

export type ApiMode = 'mock' | 'hybrid' | 'live'

export interface AppEnvironment {
  /** Base URL of the AI Orchestration API (for example http://127.0.0.1:8000). */
  orchestrationApiUrl: string
  /** Base URL of the RAG Knowledge API (for example http://127.0.0.1:8088). */
  ragApiBaseUrl: string
/** API preference for remaining optional prototype views. Live is the default. */
  apiMode: ApiMode
}

export class EnvironmentConfigError extends Error {
  constructor(message: string) {
    super(message)
    this.name = 'EnvironmentConfigError'
  }
}

type EnvironmentSource = Record<string, string | undefined>

const API_MODES: readonly ApiMode[] = ['mock', 'hybrid', 'live']

function readViteEnvironment(): EnvironmentSource {
  return (import.meta.env ?? {}) as EnvironmentSource
}

function firstDefined(
  env: EnvironmentSource,
  names: readonly string[],
): string | undefined {
  for (const name of names) {
    const value = env[name]?.trim()
    if (value) return value
  }
  return undefined
}

/**
 * Validate and normalise a service base URL.
 *
 * A base URL is an origin only: scheme, host and optional port. Credentials,
 * paths, query strings and fragments are rejected so request paths can be
 * appended predictably.
 */
export function validateBaseUrl(name: string, value: string): string {
  const raw = value.trim()
  if (!raw) {
    throw new EnvironmentConfigError(`${name} must not be empty.`)
  }

  let parsed: URL
  try {
    parsed = new URL(raw)
  } catch {
    throw new EnvironmentConfigError(
      `${name} must be an absolute URL such as http://127.0.0.1:8000 (received "${raw}").`,
    )
  }

  if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') {
    throw new EnvironmentConfigError(
      `${name} must use http or https (received "${raw}").`,
    )
  }
  if (parsed.username || parsed.password) {
    throw new EnvironmentConfigError(`${name} must not contain credentials.`)
  }
  if (parsed.pathname !== '/' || parsed.search || parsed.hash) {
    throw new EnvironmentConfigError(
      `${name} must be an origin without a path, query or fragment (received "${raw}").`,
    )
  }

  return parsed.origin
}

function parseApiMode(value: string | undefined): ApiMode {
  if (!value) return DEFAULT_API_MODE
  const mode = value.toLowerCase()
  if (!API_MODES.includes(mode as ApiMode)) {
    throw new EnvironmentConfigError(
      `VITE_API_MODE must be one of ${API_MODES.join(', ')} (received "${value}").`,
    )
  }
  return mode as ApiMode
}

/**
 * Build a validated configuration from an environment-like object.
 * Exported for tests and for tooling that needs to validate a file ahead of time.
 */
export function loadEnvironment(
  env: EnvironmentSource = readViteEnvironment(),
): AppEnvironment {
  const orchestrationApiUrl = validateBaseUrl(
    'VITE_ORCHESTRATION_API_URL',
    firstDefined(env, [
      'VITE_ORCHESTRATION_API_URL',
      'VITE_ORCHESTRATION_API_BASE_URL',
    ]) ?? DEFAULT_ORCHESTRATION_API_URL,
  )

  const ragApiBaseUrl = validateBaseUrl(
    'VITE_RAG_API_BASE_URL',
    firstDefined(env, ['VITE_RAG_API_BASE_URL', 'VITE_RAG_API_URL']) ??
      DEFAULT_RAG_API_BASE_URL,
  )

  return {
    orchestrationApiUrl,
    ragApiBaseUrl,
    apiMode: parseApiMode(env.VITE_API_MODE?.trim()),
  }
}

export function getEnvironment(): AppEnvironment {
  return loadEnvironment()
}
