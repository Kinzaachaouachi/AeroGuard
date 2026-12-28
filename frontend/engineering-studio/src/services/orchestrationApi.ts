/**
 * Typed client for the AeroGuard AI Orchestration API.
 *
 * The interfaces mirror the FastAPI/Pydantic schemas in
 * `Ai-Orchestration/orchestration/state/models.py` and
 * `Ai-Orchestration/orchestration/api/schemas.py`.
 *
 * This client is intentionally independent of the mock/localStorage layer. A
 * failed request surfaces as an error and is never converted into mock data.
 */
import {
  getEnvironment,
  validateBaseUrl,
} from '../config/env'
import type {
  CanonicalGeometryResponse,
  CanonicalGeometryResult,
  RequirementsChatRequest,
  RequirementsExecutionApproval,
  RequirementsStateResponse,
  RequirementsValidateRequest,
} from '../types'

/* ------------------------------------------------------------------ */
/* Shared enums                                                        */
/* ------------------------------------------------------------------ */

export type ExecutionStatus =
  | 'queued'
  | 'running'
  | 'waiting_for_approval'
  | 'waiting_for_tool'
  | 'completed'
  | 'failed'
  | 'cancelled'
  | 'reconciliation_required'

export type RequirementsReadiness = 'ready' | 'needs_clarification' | 'failed'

export type FindingOrigin =
  | 'user_information'
  | 'knowledge_service'
  | 'agent_interpretation'
  | 'explicit_assumption'
  | 'engineering_tool'
  | 'deterministic_calculation'
  | 'validation_check'

export type CheckpointStatus =
  | 'available'
  | 'non_resumable'
  | 'resume_requested'
  | 'resume_running'
  | 'resume_succeeded'
  | 'resume_failed'

export type ApprovalStatus =
  | 'pending'
  | 'approved'
  | 'rejected'
  | 'expired'
  | 'cancelled'
  | 'executing'
  | 'completed'
  | 'failed'
  | 'reconciliation_required'

export type ApprovalDecision = 'approve' | 'reject'

/* ------------------------------------------------------------------ */
/* Execution schemas                                                   */
/* ------------------------------------------------------------------ */

export interface EvidenceReference {
  document_id?: string | number | null
  filename?: string | null
  pages: number[]
  excerpt?: string | null
  citation_id?: string | null
  source_path?: string | null
  origin?: FindingOrigin | null
}

export interface ComponentDesignContext {
  component_identity?: unknown
  purpose?: unknown
  geometry?: unknown
  dimensions?: unknown
  materials?: unknown
  operating_conditions?: unknown
  requirements?: unknown
  specifications?: unknown
  objectives?: unknown
  constraints?: unknown
  user_images?: unknown[]
  user_documents?: unknown[]
  knowledge_evidence?: EvidenceReference[]
  prior_results?: Record<string, unknown>[]
  [key: string]: unknown
}

export interface AgentTask {
  task_id: string
  agent: string
  objective: string
  status: string
  dependencies: string[]
  component_context: ComponentDesignContext | null
}

export interface AgentFinding {
  kind: string
  summary: string
  origin: FindingOrigin
  source_refs: string[]
  details: Record<string, unknown>
}

export interface ValidationFinding {
  check_id: string
  status: 'passed' | 'failed' | 'warning' | 'not_assessed'
  severity: 'critical' | 'high' | 'medium' | 'low' | 'informational'
  summary: string
  explanation: string
  source_refs: string[]
  citation_ids: string[]
  missing_information: string[]
}

export interface ValidationReport {
  overall_status: 'passed' | 'failed' | 'warning' | 'not_assessed'
  summary: string
  counts: Record<string, number>
  findings: ValidationFinding[]
}

export interface AgentNumericalResult {
  name: string
  value: string
  unit: string | null
  origin:
    | 'user_information'
    | 'knowledge_service'
    | 'engineering_tool'
    | 'deterministic_calculation'
  source_reference: string
  tool_execution_ref: string | null
}

export interface AgentResult {
  task_id: string
  agent: string
  status: string
  findings: Record<string, unknown>[]
  structured_findings: AgentFinding[]
  evidence: EvidenceReference[]
  numerical_results: AgentNumericalResult[]
  readiness_status: RequirementsReadiness | null
  component_scope: string | null
  analysis_scope: string | null
  knowledge_retrieval_status: 'succeeded' | 'no_results' | 'failed' | 'not_attempted' | null
  missing_information: string[]
  structural_risks: string[]
  material_candidates: string[]
  material_properties: Record<string, unknown>[]
  material_comparisons: Record<string, unknown>[]
  manufacturing_considerations: string[]
  material_risks: string[]
  optimization_objectives: Record<string, unknown>[]
  design_variables: Record<string, unknown>[]
  candidate_comparisons: Record<string, unknown>[]
  constraint_assessments: Record<string, unknown>[]
  optimization_status: 'compared' | 'incomplete' | 'insufficient_data' | null
  optimal_candidate: string | null
  validation_report: ValidationReport | null
  unavailable_analyses: string[]
  tool_execution_refs: string[]
  assumptions: string[]
  limitations: string[]
  unresolved_questions: string[]
  recommended_next_action: string | null
  provider_provenance: Record<string, unknown> | null
}

export interface NumericalParameter {
  name: string
  value: string
  unit: string | null
  source_text: string
}

export interface RequirementsExtraction {
  design_objective: string
  explicit_requirements: string[]
  numerical_parameters: NumericalParameter[]
  constraints_and_limitations: string[]
  available_specifications: string[]
  assumptions: string[]
  missing_information: string[]
  ambiguities: string[]
  potential_contradictions: string[]
}

export interface RequirementsCompletenessReview {
  sufficiently_specified: boolean
  critical_missing_information: string[]
  optional_missing_information: string[]
  inconsistencies: string[]
  clarification_questions: string[]
  summary: string
}

export interface ExecutionState {
  execution_id: string
  workflow_id: string
  workflow_version: string
  state_schema_version: string
  thread_id: string | null
  status: ExecutionStatus
  user_request: string
  design_specification: Record<string, unknown>
  execution_plan: Record<string, unknown>
  requirements_extraction: RequirementsExtraction | null
  completeness_review: RequirementsCompletenessReview | null
  requirements_readiness: RequirementsReadiness | null
  aerodynamics_requested: boolean
  structures_requested: boolean
  materials_requested: boolean
  optimization_requested: boolean
  validation_requested: boolean
  geometry_requested: boolean
  geometry_specification: Record<string, unknown> | null
  geometry_result: CanonicalGeometryResult | null
  engineering_validation: ValidationReport | null
  agent_tasks: AgentTask[]
  agent_results: AgentResult[]
  knowledge_references: Record<string, unknown>[]
  tool_executions: Record<string, unknown>[]
  assumptions: string[]
  constraints: string[]
  unresolved_questions: string[]
  validation_results: Record<string, unknown>[]
  approval_requests: Record<string, unknown>[]
  final_result: Record<string, unknown>
  errors: Record<string, unknown>[]
  timestamps: Record<string, string>
  trace: Record<string, unknown>[]
  engineering_criteria: Record<string, unknown> | null
  engineering_evaluation: Record<string, unknown> | null
  optimization_problem: Record<string, unknown> | null
  optimization_result: Record<string, unknown> | null
  coordination_result: Record<string, unknown> | null
  engineering_report: Record<string, unknown> | null
}

export interface CreateExecutionRequest {
  user_request: string
  design_specification?: Record<string, unknown>
  /** Present only for an explicitly approved conversational requirements version. */
  approval?: RequirementsExecutionApproval
}

export interface CreateExecutionResponse {
  execution_id: string
  status: ExecutionStatus
}

export interface ExecutionResults {
  [key: string]: unknown
}

export interface ExecutionTraceResponse {
  execution_id: string
  workflow_id: string
  trace: Record<string, unknown>[]
}

export interface CheckpointRecord {
  checkpoint_id: string
  execution_id: string
  checkpoint_generation: number
  parent_checkpoint_id: string | null
  node_name: string
  workflow_id: string
  workflow_version: string
  state_schema_version: string
  status: CheckpointStatus
  resume_eligible: boolean
  created_at: string
}

export interface CheckpointsResponse {
  execution_id: string
  checkpoints: CheckpointRecord[]
}

export interface ResumeLeaseSummary {
  execution_id: string
  resume_id: string
  fencing_generation: number
  expires_at: string
  claimed_at: string
  heartbeat_at: string
  attempt_number: number
  status: 'active' | 'expired' | 'released' | 'cancelled'
}

export interface RecoveryStatusResponse {
  execution_id: string
  execution_status: ExecutionStatus
  latest_checkpoint: CheckpointRecord | null
  active_lease: ResumeLeaseSummary | null
  resume_attempt_history: Record<string, unknown>[]
  reconciled_expired_leases: number
  retry_policy: string
}

export interface ResumeExecutionRequest {
  checkpoint_id: string
  idempotency_key: string
}

export interface ResumeExecutionResponse {
  execution_id: string
  checkpoint_id: string
  resume_status: string
  outcome: Record<string, unknown>
  http_status: number
}

export interface CancelExecutionResponse {
  execution_id: string
  status: ExecutionStatus
}

/* ------------------------------------------------------------------ */
/* Approval schemas                                                    */
/* ------------------------------------------------------------------ */

export interface CreateApprovalRequest {
  checkpoint_id: string
  action_type: string
  action_description: string
  rationale: string
  inputs?: Record<string, unknown>
  assumptions?: string[]
  resources?: Record<string, unknown>
  risks?: string[]
  expires_at?: string | null
}

/** The public approval representation returned by the API. */
export interface Approval {
  approval_id: string
  execution_id: string
  checkpoint_id: string
  checkpoint_generation: number
  workflow_id: string
  workflow_version: string
  action_type: string
  action_description: string
  rationale: string
  created_at: string
  expires_at: string
  status: ApprovalStatus
  requested_by: string | null
}

export interface ListApprovalsResponse {
  execution_id: string
  approvals: Approval[]
}

export interface ApprovalDecisionRequest {
  decision: ApprovalDecision
  reason: string
  idempotency_key: string
}

export interface ApprovalDecisionResponse {
  approval_id: string
  execution_id: string
  checkpoint_id: string
  approval_status: ApprovalStatus
  decision: ApprovalDecision
  reason: string
  actor_id: string
  actor_role: string
  idempotency_key: string
  decided_at: string
}

export interface ResumeApprovedRequest {
  idempotency_key: string
}

export interface ResumeApprovedResponse {
  approval_id: string
  execution_id: string
  checkpoint_id: string
  approval_status: ApprovalStatus
  result: Record<string, unknown>
}

/* ------------------------------------------------------------------ */
/* Client                                                              */
/* ------------------------------------------------------------------ */

export type OrchestrationApiErrorCode =
  | 'http'
  | 'network'
  | 'timeout'
  | 'aborted'
  | 'invalid_response'

export class OrchestrationApiError extends Error {
  constructor(
    message: string,
    public readonly code: OrchestrationApiErrorCode,
    public readonly status: number,
    public readonly body: unknown = null,
    public readonly url?: string,
  ) {
    super(message)
    this.name = 'OrchestrationApiError'
  }
}

export interface RequestOptions {
  /** Caller-owned cancellation signal. Aborting surfaces an `aborted` error. */
  signal?: AbortSignal
  /** Per-request override for the client timeout (useful for slower LLM turns). */
  timeoutMs?: number
}

export interface OrchestrationApiOptions {
  /** Overrides the environment URL; validated with the same rules. */
  baseUrl?: string
  /** Injectable fetch implementation, primarily for tests. */
  fetchImpl?: typeof fetch
  /** Per-request timeout in milliseconds. */
  timeoutMs?: number
}

export interface OrchestrationApi {
  requirementsChat(
    payload: RequirementsChatRequest,
    options?: RequestOptions,
  ): Promise<RequirementsStateResponse>
  validateRequirements(
    payload: RequirementsValidateRequest,
    options?: RequestOptions,
  ): Promise<RequirementsStateResponse>
  createExecution(
    payload: CreateExecutionRequest,
    options?: RequestOptions,
  ): Promise<CreateExecutionResponse>
  getExecution(
    executionId: string,
    options?: RequestOptions,
  ): Promise<ExecutionState>
  getResults(
    executionId: string,
    options?: RequestOptions,
  ): Promise<ExecutionResults>
  getTrace(
    executionId: string,
    options?: RequestOptions,
  ): Promise<ExecutionTraceResponse>
  getCheckpoints(
    executionId: string,
    options?: RequestOptions,
  ): Promise<CheckpointsResponse>
  getRecoveryStatus(
    executionId: string,
    options?: RequestOptions,
  ): Promise<RecoveryStatusResponse>
  resumeExecution(
    executionId: string,
    payload: ResumeExecutionRequest,
    options?: RequestOptions,
  ): Promise<ResumeExecutionResponse>
  cancelExecution(
    executionId: string,
    options?: RequestOptions,
  ): Promise<CancelExecutionResponse>
  downloadStepArtifact(
    executionId: string,
    options?: RequestOptions,
  ): Promise<Blob>
  downloadGlbArtifact(
    executionId: string,
    options?: RequestOptions,
  ): Promise<Blob>
  getGeometry(
    executionId: string,
    options?: RequestOptions,
  ): Promise<CanonicalGeometryResponse>
  createApproval(
    executionId: string,
    payload: CreateApprovalRequest,
    options?: RequestOptions,
  ): Promise<Approval>
  listApprovals(
    executionId: string,
    options?: RequestOptions,
  ): Promise<ListApprovalsResponse>
  getApproval(
    approvalId: string,
    options?: RequestOptions,
  ): Promise<Approval>
  submitApprovalDecision(
    approvalId: string,
    payload: ApprovalDecisionRequest,
    options?: RequestOptions,
  ): Promise<ApprovalDecisionResponse>
  resumeApprovedAction(
    approvalId: string,
    payload: ResumeApprovedRequest,
    options?: RequestOptions,
  ): Promise<ResumeApprovedResponse>
}

const DEFAULT_TIMEOUT_MS = 30_000
const API_PREFIX = '/api/v1'

function resolveBaseUrl(baseUrl: string | undefined): string {
  if (baseUrl !== undefined) {
    return validateBaseUrl('orchestration base URL', baseUrl)
  }
  return getEnvironment().orchestrationApiUrl
}

function encodeSegment(value: string): string {
  return encodeURIComponent(value)
}

async function readErrorBody(response: Response): Promise<unknown> {
  let text: string
  try {
    text = await response.text()
  } catch {
    return null
  }
  if (!text) return null
  try {
    return JSON.parse(text) as unknown
  } catch {
    return text
  }
}

export function createOrchestrationApi(
  options: OrchestrationApiOptions = {},
): OrchestrationApi {
  const fetchImpl: typeof fetch =
    options.fetchImpl ?? ((input, init) => globalThis.fetch(input, init))
  const timeoutMs = options.timeoutMs ?? DEFAULT_TIMEOUT_MS

  async function request<T>(
    path: string,
    init: RequestInit,
    requestOptions?: RequestOptions,
  ): Promise<T> {
    const url = `${resolveBaseUrl(options.baseUrl)}${path}`
    const controller = new AbortController()
    let timedOut = false

    const requestTimeoutMs = requestOptions?.timeoutMs ?? timeoutMs
    const timeoutId = setTimeout(() => {
      timedOut = true
      controller.abort()
    }, requestTimeoutMs)

    const externalSignal = requestOptions?.signal
    const abortFromCaller = () => controller.abort()
    if (externalSignal) {
      if (externalSignal.aborted) controller.abort()
      else externalSignal.addEventListener('abort', abortFromCaller, { once: true })
    }

    try {
      const headers = new Headers(init.headers)
      if (!headers.has('Accept')) headers.set('Accept', 'application/json')
      if (!headers.has('Content-Type')) {
        headers.set('Content-Type', 'application/json')
      }

      const response = await fetchImpl(url, {
        ...init,
        signal: controller.signal,
        headers,
      })

      if (!response.ok) {
        const body = await readErrorBody(response)
        throw new OrchestrationApiError(
          `Orchestration API request failed (${response.status})`,
          'http',
          response.status,
          body,
          url,
        )
      }

      if (response.status === 204) {
        return undefined as T
      }

      const text = await response.text()
      if (!text) {
        return undefined as T
      }

      try {
        return JSON.parse(text) as T
      } catch {
        throw new OrchestrationApiError(
          'Orchestration API returned an invalid JSON response',
          'invalid_response',
          response.status,
          text,
          url,
        )
      }
    } catch (error) {
      if (error instanceof OrchestrationApiError) throw error

      if (error instanceof Error && error.name === 'AbortError') {
        if (timedOut) {
          throw new OrchestrationApiError(
            `Orchestration API request timed out after ${requestTimeoutMs} ms`,
            'timeout',
            504,
            null,
            url,
          )
        }
        throw new OrchestrationApiError(
          'Orchestration API request was aborted',
          'aborted',
          0,
          null,
          url,
        )
      }

      throw new OrchestrationApiError(
        error instanceof Error
          ? error.message
          : 'Unknown orchestration API error',
        'network',
        0,
        null,
        url,
      )
    } finally {
      clearTimeout(timeoutId)
      externalSignal?.removeEventListener('abort', abortFromCaller)
    }
  }

  const executionPath = (executionId: string) =>
    `${API_PREFIX}/executions/${encodeSegment(executionId)}`

  const approvalPath = (approvalId: string) =>
    `${API_PREFIX}/approvals/${encodeSegment(approvalId)}`

  async function fetchArtifact(
    path: string,
    accept: string,
    requestOptions?: RequestOptions,
  ): Promise<Blob> {
    const url = `${resolveBaseUrl(options.baseUrl)}${path}`
    const controller = new AbortController()
    let timedOut = false

    const timeoutId = setTimeout(() => {
      timedOut = true
      controller.abort()
    }, timeoutMs)

    const externalSignal = requestOptions?.signal
    const abortFromCaller = () => controller.abort()
    if (externalSignal) {
      if (externalSignal.aborted) controller.abort()
      else externalSignal.addEventListener('abort', abortFromCaller, { once: true })
    }

    try {
      const response = await fetchImpl(url, {
        signal: controller.signal,
        headers: { Accept: accept },
      })

      if (!response.ok) {
        const body = await readErrorBody(response)
        throw new OrchestrationApiError(
          `Orchestration API request failed (${response.status})`,
          'http',
          response.status,
          body,
          url,
        )
      }

      return await response.blob()
    } catch (error) {
      if (error instanceof OrchestrationApiError) throw error

      if (error instanceof Error && error.name === 'AbortError') {
        if (timedOut) {
          throw new OrchestrationApiError(
            `Orchestration API request timed out after ${timeoutMs} ms`,
            'timeout',
            504,
            null,
            url,
          )
        }
        throw new OrchestrationApiError(
          'Orchestration API request was aborted',
          'aborted',
          0,
          null,
          url,
        )
      }

      throw new OrchestrationApiError(
        error instanceof Error ? error.message : 'Unknown orchestration API error',
        'network',
        0,
        null,
        url,
      )
    } finally {
      clearTimeout(timeoutId)
      externalSignal?.removeEventListener('abort', abortFromCaller)
    }
  }

  const jsonInit = (
    method: 'GET' | 'POST',
    body?: unknown,
  ): RequestInit => ({
    method,
    ...(body === undefined ? {} : { body: JSON.stringify(body) }),
  })

  return {
    requirementsChat(payload, requestOptions) {
      return request<RequirementsStateResponse>(
        `${API_PREFIX}/requirements/chat`,
        jsonInit('POST', payload),
        requestOptions,
      )
    },
    validateRequirements(payload, requestOptions) {
      return request<RequirementsStateResponse>(
        `${API_PREFIX}/requirements/validate`,
        jsonInit('POST', payload),
        requestOptions,
      )
    },
    createExecution(payload, requestOptions) {
      return request<CreateExecutionResponse>(
        `${API_PREFIX}/executions`,
        jsonInit('POST', payload),
        requestOptions,
      )
    },
    getExecution(executionId, requestOptions) {
      return request<ExecutionState>(
        executionPath(executionId),
        jsonInit('GET'),
        requestOptions,
      )
    },
    getResults(executionId, requestOptions) {
      return request<ExecutionResults>(
        `${executionPath(executionId)}/results`,
        jsonInit('GET'),
        requestOptions,
      )
    },
    getTrace(executionId, requestOptions) {
      return request<ExecutionTraceResponse>(
        `${executionPath(executionId)}/trace`,
        jsonInit('GET'),
        requestOptions,
      )
    },
    getCheckpoints(executionId, requestOptions) {
      return request<CheckpointsResponse>(
        `${executionPath(executionId)}/checkpoints`,
        jsonInit('GET'),
        requestOptions,
      )
    },
    getRecoveryStatus(executionId, requestOptions) {
      return request<RecoveryStatusResponse>(
        `${executionPath(executionId)}/recovery`,
        jsonInit('GET'),
        requestOptions,
      )
    },
    resumeExecution(executionId, payload, requestOptions) {
      return request<ResumeExecutionResponse>(
        `${executionPath(executionId)}/resume`,
        jsonInit('POST', payload),
        requestOptions,
      )
    },
    cancelExecution(executionId, requestOptions) {
      return request<CancelExecutionResponse>(
        `${executionPath(executionId)}/cancel`,
        jsonInit('POST'),
        requestOptions,
      )
    },
    downloadStepArtifact(executionId, requestOptions) {
      return fetchArtifact(
        `${executionPath(executionId)}/artifacts/step`,
        'application/step, application/octet-stream',
        requestOptions,
      )
    },
    downloadGlbArtifact(executionId, requestOptions) {
      return fetchArtifact(
        `${executionPath(executionId)}/artifacts/glb`,
        'model/gltf-binary, application/octet-stream',
        requestOptions,
      )
    },
    getGeometry(executionId, requestOptions) {
      return request<CanonicalGeometryResponse>(
        `${executionPath(executionId)}/geometry`,
        jsonInit('GET'),
        requestOptions,
      )
    },
    createApproval(executionId, payload, requestOptions) {
      return request<Approval>(
        `${executionPath(executionId)}/approvals`,
        jsonInit('POST', payload),
        requestOptions,
      )
    },
    listApprovals(executionId, requestOptions) {
      return request<ListApprovalsResponse>(
        `${executionPath(executionId)}/approvals`,
        jsonInit('GET'),
        requestOptions,
      )
    },
    getApproval(approvalId, requestOptions) {
      return request<Approval>(
        approvalPath(approvalId),
        jsonInit('GET'),
        requestOptions,
      )
    },
    submitApprovalDecision(approvalId, payload, requestOptions) {
      return request<ApprovalDecisionResponse>(
        `${approvalPath(approvalId)}/decision`,
        jsonInit('POST', payload),
        requestOptions,
      )
    },
    resumeApprovedAction(approvalId, payload, requestOptions) {
      return request<ResumeApprovedResponse>(
        `${approvalPath(approvalId)}/resume`,
        jsonInit('POST', payload),
        requestOptions,
      )
    },
  }
}

/**
 * Default client bound to the configured environment. Features can opt into
 * this client without disrupting the existing mock store.
 */
export const orchestrationApi: OrchestrationApi = createOrchestrationApi()

/**
 * Download a Blob as a file in the browser.
 */
export function downloadBlob(blob: Blob, filename: string): void {
  const url = URL.createObjectURL(blob)
  const a = document.createElement('a')
  a.href = url
  a.download = filename
  document.body.appendChild(a)
  a.click()
  document.body.removeChild(a)
  URL.revokeObjectURL(url)
}
