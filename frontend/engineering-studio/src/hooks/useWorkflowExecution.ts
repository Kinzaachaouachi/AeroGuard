import { useCallback, useEffect, useRef, useState } from 'react'
import { useApp } from '../app/store'
import type { ApiMode } from '../config/env'
import {
  applyPollOutcome,
  latestExecution,
  patchExecution,
  REQUIREMENTS_POLL_INTERVAL_MS,
  type PollOutcome,
} from '../features/requirements/execution'
import { pollRequirementsExecution } from '../features/requirements/polling'
import {
  orchestrationApi,
  type ExecutionState,
} from '../services/orchestrationApi'
import { describeWorkflowError } from '../features/agents/executionWorkflow'
import type { DesignProject, ProjectExecution } from '../types'

export const WORKFLOW_OBSERVE_TIMEOUT_MS = 10 * 60 * 1000

export interface WorkflowExecutionController {
  execution: ProjectExecution | undefined
  state: ExecutionState | null
  trace: Record<string, unknown>[]
  observing: boolean
  refreshing: boolean
  lastSynchronisedAt: string | null
  error: string | null
  traceError: string | null
  refresh: () => void
  cancel: () => Promise<void>
  cancelling: boolean
  cancelError: string | null
  cancelNotice: string | null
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

function backendTimestamp(state: ExecutionState): string | null {
  const updated = state.timestamps?.updated
  return typeof updated === 'string' && updated.trim() ? updated : null
}

/**
 * Observe the project's existing orchestration execution.
 *
 * This hook never creates an execution. It resumes observation from the
 * persisted project/execution association, polls the backend, refreshes the
 * trace only when it can have changed, and stops on terminal states.
 */
export function useWorkflowExecution(
  project: DesignProject | undefined,
  mode: ApiMode,
): WorkflowExecutionController {
  const { updateProject } = useApp()
  const execution = project ? latestExecution(project) : undefined
  const executionId = execution?.executionId

  const [state, setState] = useState<ExecutionState | null>(null)
  const [trace, setTrace] = useState<Record<string, unknown>[]>([])
  const [observing, setObserving] = useState(false)
  const [refreshing, setRefreshing] = useState(false)
  const [lastSynchronisedAt, setLastSynchronisedAt] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [traceError, setTraceError] = useState<string | null>(null)
  const [refreshNonce, setRefreshNonce] = useState(0)
  const [cancelling, setCancelling] = useState(false)
  const [cancelError, setCancelError] = useState<string | null>(null)
  const [cancelNotice, setCancelNotice] = useState<string | null>(null)
  const observedExecution = useRef<string | undefined>(undefined)

  useEffect(() => {
    if (mode === 'mock' || !project?.id || !executionId) {
      observedExecution.current = undefined
      setState(null)
      setTrace([])
      setObserving(false)
      setRefreshing(false)
      setLastSynchronisedAt(null)
      setError(null)
      setTraceError(null)
      return
    }

    const projectId = project.id
    if (observedExecution.current !== executionId) {
      observedExecution.current = executionId
      setState(null)
      setTrace([])
      setLastSynchronisedAt(null)
    }

    const controller = new AbortController()
    let cancelled = false

    setObserving(true)
    setError(null)
    setTraceError(null)

    pollRequirementsExecution(executionId, {
      api: orchestrationApi,
      signal: controller.signal,
      intervalMs: REQUIREMENTS_POLL_INTERVAL_MS,
      timeoutMs: WORKFLOW_OBSERVE_TIMEOUT_MS,
      onSnapshot: (snapshot) => {
        if (cancelled) return
        setState(snapshot)
        setRefreshing(false)
        setLastSynchronisedAt(backendTimestamp(snapshot) ?? new Date().toISOString())
        setError(null)
        updateProject(projectId, (currentProject) =>
          patchExecution(currentProject, executionId, {
            status: snapshot.status,
            lastPolledAt: new Date().toISOString(),
            error: undefined,
          }),
        )
      },
      onTrace: (backendTrace) => {
        if (cancelled) return
        setTrace(backendTrace)
        setTraceError(null)
      },
      onTraceError: (message) => {
        if (cancelled) return
        setTraceError(message)
      },
    })
      .then((outcome: PollOutcome) => {
        if (cancelled || outcome.kind === 'aborted') return
        setObserving(false)
        setRefreshing(false)

        if (outcome.kind === 'network_error' || outcome.kind === 'timeout') {
          setError(outcome.error)
          return
        }

        if (
          outcome.kind === 'completed' ||
          outcome.kind === 'failed' ||
          outcome.kind === 'cancelled' ||
          outcome.kind === 'attention' ||
          outcome.kind === 'result_error'
        ) {
          setState(outcome.state)
        }

        updateProject(projectId, (currentProject) =>
          applyPollOutcome(
            currentProject,
            executionId,
            outcome,
            new Date().toISOString(),
          ),
        )
      })
      .catch((pollFailure: unknown) => {
        if (cancelled || isAbort(pollFailure)) return
        setObserving(false)
        setRefreshing(false)
        setError(describeWorkflowError(pollFailure))
      })

    return () => {
      cancelled = true
      controller.abort()
    }
  }, [executionId, mode, project?.id, refreshNonce, updateProject])

  const refresh = useCallback(() => {
    if (mode === 'mock' || !executionId) return
    setRefreshing(true)
    setError(null)
    setRefreshNonce((value) => value + 1)
  }, [executionId, mode])

  const cancel = useCallback(async () => {
    if (mode === 'mock' || !project?.id || !executionId || cancelling) return
    setCancelling(true)
    setCancelError(null)
    setCancelNotice(null)

    try {
      const response = await orchestrationApi.cancelExecution(executionId)
      updateProject(project.id, (currentProject) =>
        patchExecution(currentProject, executionId, { status: response.status }),
      )
      setCancelNotice(
        `The backend accepted the cancellation request (status: ${response.status}). Confirming the reported state…`,
      )
      setRefreshNonce((value) => value + 1)
    } catch (cancelFailure) {
      setCancelError(describeWorkflowError(cancelFailure))
    } finally {
      setCancelling(false)
    }
  }, [cancelling, executionId, mode, project?.id, updateProject])

  return {
    execution,
    state,
    trace,
    observing,
    refreshing,
    lastSynchronisedAt,
    error,
    traceError,
    refresh,
    cancel,
    cancelling,
    cancelError,
    cancelNotice,
  }
}
