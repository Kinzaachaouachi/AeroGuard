import type {
  ExecutionResults,
  ExecutionState,
  OrchestrationApi,
} from '../../services/orchestrationApi'
import {
  REQUIREMENTS_MAX_CONSECUTIVE_POLL_ERRORS,
  REQUIREMENTS_POLL_INTERVAL_MS,
  REQUIREMENTS_POLL_TIMEOUT_MS,
  classifyExecutionStatus,
  type PollOutcome,
} from './execution'

export interface PollRequirementsOptions {
  api: Pick<OrchestrationApi, 'getExecution' | 'getResults' | 'getTrace'>
  signal?: AbortSignal
  intervalMs?: number
  timeoutMs?: number
  maxConsecutiveErrors?: number
  onSnapshot?: (state: ExecutionState) => void
  /**
   * Enables trace observation while polling. The trace is fetched on the first
   * snapshot, whenever the backend status changes, and on terminal states.
   * Between those points it is refreshed no more often than traceIntervalMs.
   */
  onTrace?: (trace: Record<string, unknown>[]) => void
  onTraceError?: (message: string) => void
  traceIntervalMs?: number
  now?: () => number
}

function traceNodes(trace: Record<string, unknown>[]): string[] {
  return trace
    .map((entry) => {
      if (typeof entry.node === 'string') return entry.node
      if (typeof entry.event === 'string') return entry.event
      return null
    })
    .filter((value): value is string => Boolean(value))
}

function abortError(): Error {
  const error = new Error('Aborted')
  error.name = 'AbortError'
  return error
}

function isAbort(error: unknown): boolean {
  return (
    (error instanceof Error && error.name === 'AbortError') ||
    (typeof error === 'object' &&
      error !== null &&
      'code' in error &&
      (error as { code?: unknown }).code === 'aborted')
  )
}

function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : 'Unknown orchestration API error'
}

function delay(ms: number, signal?: AbortSignal): Promise<void> {
  return new Promise((resolve, reject) => {
    if (signal?.aborted) {
      reject(abortError())
      return
    }

    const cleanup = () => signal?.removeEventListener('abort', onAbort)
    const timer = setTimeout(() => {
      cleanup()
      resolve()
    }, Math.max(0, ms))
    const onAbort = () => {
      clearTimeout(timer)
      cleanup()
      reject(abortError())
    }
    signal?.addEventListener('abort', onAbort, { once: true })
  })
}

async function fetchTraceNodes(
  api: Pick<OrchestrationApi, 'getTrace'>,
  executionId: string,
  signal?: AbortSignal,
): Promise<string[]> {
  try {
    const response = await api.getTrace(executionId, { signal })
    return traceNodes(response.trace)
  } catch {
    return []
  }
}

function stateError(state: ExecutionState): string {
  const messages = state.errors
    .map((error) => {
      if (typeof error.message === 'string' && error.message.trim()) return error.message
      if (typeof error.category === 'string' && error.category.trim()) return error.category
      try {
        return JSON.stringify(error)
      } catch {
        return null
      }
    })
    .filter((value): value is string => Boolean(value))

  return messages.length > 0
    ? messages.join('; ')
    : `Execution ${state.status} without a reported reason.`
}

/**
 * Poll an execution until it reaches a terminal state, the caller aborts, or the
 * configured timeout/consecutive-network-error budget is exhausted.
 */
export async function pollRequirementsExecution(
  executionId: string,
  options: PollRequirementsOptions,
): Promise<PollOutcome> {
  const intervalMs = options.intervalMs ?? REQUIREMENTS_POLL_INTERVAL_MS
  const timeoutMs = options.timeoutMs ?? REQUIREMENTS_POLL_TIMEOUT_MS
  const maxConsecutiveErrors =
    options.maxConsecutiveErrors ?? REQUIREMENTS_MAX_CONSECUTIVE_POLL_ERRORS
  const traceIntervalMs = options.traceIntervalMs ?? 10_000
  const now = options.now ?? Date.now
  const startedAt = now()

  let lastState: ExecutionState | undefined
  let lastTrace: Record<string, unknown>[] | undefined
  let lastTraceStatus: string | undefined
  let lastTraceAt = Number.NEGATIVE_INFINITY
  let consecutiveErrors = 0

  while (true) {
    if (options.signal?.aborted) return { kind: 'aborted' }

    try {
      const previousStatus = lastState?.status
      const state = await options.api.getExecution(executionId, {
        signal: options.signal,
      })
      consecutiveErrors = 0
      lastState = state
      options.onSnapshot?.(state)

      const statusClass = classifyExecutionStatus(state.status)

      if (options.onTrace) {
        const statusChanged =
          previousStatus !== undefined && previousStatus !== state.status
        const traceDue =
          lastTraceStatus === undefined ||
          statusClass !== 'pending' ||
          statusChanged ||
          now() - lastTraceAt >= traceIntervalMs

        if (traceDue) {
          try {
            const response = await options.api.getTrace(executionId, {
              signal: options.signal,
            })
            lastTrace = response.trace
            lastTraceStatus = state.status
            lastTraceAt = now()
            options.onTrace(response.trace)
          } catch (error) {
            if (isAbort(error) || options.signal?.aborted) return { kind: 'aborted' }
            lastTraceStatus = state.status
            lastTraceAt = now()
            options.onTraceError?.(errorMessage(error))
          }
        }
      }

      if (statusClass === 'completed') {
        let result: ExecutionResults | undefined
        let resultWarning: string | undefined

        try {
          result = await options.api.getResults(executionId, {
            signal: options.signal,
          })
          if (Object.keys(result).length === 0) {
            const fallback = state.final_result
            if (fallback && Object.keys(fallback).length > 0) {
              result = fallback
              resultWarning =
                'The results endpoint returned an empty report; the report returned with execution state was used instead.'
            } else {
              return {
                kind: 'result_error',
                state,
                error:
                  'Execution completed but the backend returned an empty requirements report.',
                traceNodes: [],
              }
            }
          }
        } catch (error) {
          if (isAbort(error) || options.signal?.aborted) return { kind: 'aborted' }

          const fallback = state.final_result
          if (fallback && Object.keys(fallback).length > 0) {
            result = fallback
            resultWarning = `The results endpoint failed (${errorMessage(error)}); the report returned with execution state was used instead.`
          } else {
            return {
              kind: 'result_error',
              state,
              error: `Execution completed but its requirements report could not be retrieved: ${errorMessage(error)}`,
              traceNodes: [],
            }
          }
        }

        return {
          kind: 'completed',
          state,
          result: result ?? {},
          resultWarning,
          traceNodes: [],
        }
      }

      if (
        statusClass === 'failed' ||
        statusClass === 'cancelled' ||
        statusClass === 'attention'
      ) {
        const fetchedNodes =
          lastTrace !== undefined
            ? traceNodes(lastTrace)
            : await fetchTraceNodes(
                options.api,
                executionId,
                options.signal,
              )
        return {
          kind: statusClass,
          state,
          error: stateError(state),
          traceNodes: fetchedNodes,
        }
      }
    } catch (error) {
      if (isAbort(error) || options.signal?.aborted) return { kind: 'aborted' }

      consecutiveErrors += 1
      if (consecutiveErrors >= maxConsecutiveErrors) {
        return {
          kind: 'network_error',
          error: `Unable to read execution status: ${errorMessage(error)}`,
          lastState,
        }
      }
    }

    const elapsed = now() - startedAt
    if (elapsed >= timeoutMs) {
      return {
        kind: 'timeout',
        error: `Execution did not reach a terminal state within ${Math.round(timeoutMs / 1000)} seconds.`,
        lastState,
      }
    }

    const backoff = Math.min(
      intervalMs * Math.max(1, consecutiveErrors || 1),
      5000,
    )
    try {
      await delay(Math.min(backoff, timeoutMs - elapsed), options.signal)
    } catch {
      return { kind: 'aborted' }
    }
  }
}
