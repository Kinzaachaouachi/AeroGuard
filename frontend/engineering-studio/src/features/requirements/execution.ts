import type { ApiMode } from '../../config/env'
import type {
  CreateExecutionResponse,
  ExecutionResults,
  ExecutionState,
  OrchestrationApi,
} from '../../services/orchestrationApi'
import type { DesignProject, ProjectExecution } from '../../types'
import {
  prepareRequirementsSubmission,
  type RequirementsValidationIssue,
} from './mapping'

export const REQUIREMENTS_POLL_INTERVAL_MS = 2000
export const REQUIREMENTS_POLL_TIMEOUT_MS = 600_000
export const REQUIREMENTS_MAX_CONSECUTIVE_POLL_ERRORS = 3

export type ExecutionStatusClass =
  | 'pending'
  | 'completed'
  | 'failed'
  | 'cancelled'
  | 'attention'

export function classifyExecutionStatus(status: string): ExecutionStatusClass {
  switch (status) {
    case 'queued':
    case 'running':
    case 'waiting_for_approval':
    case 'waiting_for_tool':
      return 'pending'
    case 'completed':
      return 'completed'
    case 'failed':
      return 'failed'
    case 'cancelled':
      return 'cancelled'
    default:
      return 'attention'
  }
}

export function isPollableStatus(status: string): boolean {
  return classifyExecutionStatus(status) === 'pending'
}

/**
 * Whether the latest persisted execution still needs orchestration work.
 * Pending executions are polled again on remount even after a transient read
 * error, and a completed execution without a stored report is retried so a
 * reload between the terminal status and result retrieval does not lose it.
 */
export function executionNeedsPolling(execution: ProjectExecution | undefined): boolean {
  if (!execution) return false
  if (classifyExecutionStatus(execution.status) === 'pending') return true
  if (execution.status === 'completed') {
    return !execution.finalResult || Object.keys(execution.finalResult).length === 0
  }
  return false
}

export function latestExecution(project: DesignProject): ProjectExecution | undefined {
  const executions = project.executions ?? []
  if (executions.length === 0) return undefined
  if (project.activeExecutionId) {
    const active = executions.find((item) => item.executionId === project.activeExecutionId)
    if (active) return active
  }
  return executions[executions.length - 1]
}

/**
 * Prevent a second submission while a backend execution may still be running.
 * Recovery from an unknown status requires inspecting the execution rather
 * than starting a duplicate run.
 */
export function canSubmitRequirements(project: DesignProject): {
  allowed: boolean
  reason?: string
} {
  const execution = latestExecution(project)
  if (!execution) return { allowed: true }
  const statusClass = classifyExecutionStatus(execution.status)
  if (statusClass === 'completed' || statusClass === 'failed' || statusClass === 'cancelled') {
    return { allowed: true }
  }

  return {
    allowed: false,
    reason: `Execution ${execution.executionId} is still ${execution.status}. Wait for it to finish before submitting again.`,
  }
}

export class RequirementsSubmissionError extends Error {
  constructor(public readonly issues: RequirementsValidationIssue[]) {
    super(issues.map((issue) => issue.message).join(' ') || 'Requirements submission failed validation.')
    this.name = 'RequirementsSubmissionError'
  }
}

export interface RequirementsConfirmationDeps {
  api: Pick<OrchestrationApi, 'createExecution'>
  now?: () => Date
}

export type RequirementsConfirmationResult =
  | { kind: 'submitted'; execution: ProjectExecution }

export interface PollCompletedOutcome {
  kind: 'completed'
  state: ExecutionState
  result: ExecutionResults
  resultWarning?: string
  traceNodes: string[]
}

export interface PollFailureOutcome {
  kind: 'failed' | 'cancelled' | 'attention'
  state: ExecutionState
  error: string
  traceNodes: string[]
}

export interface PollResultErrorOutcome {
  kind: 'result_error'
  state: ExecutionState
  error: string
  traceNodes: string[]
}

export interface PollTimeoutOutcome {
  kind: 'timeout' | 'network_error'
  error: string
  lastState?: ExecutionState
}

export interface PollAbortedOutcome {
  kind: 'aborted'
}

export type PollOutcome =
  | PollCompletedOutcome
  | PollFailureOutcome
  | PollResultErrorOutcome
  | PollTimeoutOutcome
  | PollAbortedOutcome

export function createExecutionRecord(
  response: CreateExecutionResponse,
  submittedAt: string,
): ProjectExecution {
  return {
    executionId: response.execution_id,
    submittedAt,
    status: response.status || 'queued',
  }
}

/** Attach an execution without ever replacing the project's own ID. */
export function attachExecution(
  project: DesignProject,
  execution: ProjectExecution,
): DesignProject {
  const executions = [...(project.executions ?? []), execution]
  return {
    ...project,
    executions,
    activeExecutionId: execution.executionId,
  }
}

export function patchExecution(
  project: DesignProject,
  executionId: string,
  patch: Partial<ProjectExecution>,
): DesignProject {
  return {
    ...project,
    executions: (project.executions ?? []).map((execution) =>
      execution.executionId === executionId ? { ...execution, ...patch } : execution,
    ),
  }
}

export function applyPollOutcome(
  project: DesignProject,
  executionId: string,
  outcome: PollOutcome,
  checkedAt: string,
): DesignProject {
  if (outcome.kind === 'aborted') return project

  if (outcome.kind === 'completed') {
    return patchExecution(project, executionId, {
      status: 'completed',
      completedAt: checkedAt,
      lastPolledAt: checkedAt,
      finalResult: outcome.result,
      resultWarning: outcome.resultWarning,
      traceNodes: outcome.traceNodes,
      error: undefined,
    })
  }

  if (
    outcome.kind === 'failed' ||
    outcome.kind === 'cancelled' ||
    outcome.kind === 'attention'
  ) {
    return patchExecution(project, executionId, {
      status: outcome.state.status,
      completedAt: checkedAt,
      lastPolledAt: checkedAt,
      error: outcome.error,
      traceNodes: outcome.traceNodes,
    })
  }

  if (outcome.kind === 'result_error') {
    return patchExecution(project, executionId, {
      status: outcome.state.status,
      completedAt: checkedAt,
      lastPolledAt: checkedAt,
      error: outcome.error,
      traceNodes: outcome.traceNodes,
    })
  }

  return patchExecution(project, executionId, {
    lastPolledAt: checkedAt,
    error: outcome.error,
  })
}

export async function submitRequirementsExecution(
  project: DesignProject,
  deps: RequirementsConfirmationDeps,
): Promise<ProjectExecution> {
  const prepared = prepareRequirementsSubmission(project)
  if (prepared.issues.length > 0) {
    throw new RequirementsSubmissionError(prepared.issues)
  }

  const response = await deps.api.createExecution(prepared.request)
  const now = deps.now?.() ?? new Date()
  return createExecutionRecord(response, now.toISOString())
}

/**
 * Submit a requirements brief to the live Orchestration API.
 */
export async function confirmRequirements(
  project: DesignProject,
  _mode: ApiMode,
  deps: RequirementsConfirmationDeps,
): Promise<RequirementsConfirmationResult> {
  const submitCheck = canSubmitRequirements(project)
  if (!submitCheck.allowed) {
    throw new RequirementsSubmissionError([
      {
        field: 'execution',
        message: submitCheck.reason ?? 'An execution is already in progress.',
      },
    ])
  }

  const execution = await submitRequirementsExecution(project, deps)
  return { kind: 'submitted', execution }
}
