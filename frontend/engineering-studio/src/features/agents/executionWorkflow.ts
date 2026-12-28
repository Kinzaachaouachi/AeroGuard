import type {
  Agent,
  AgentEvent,
  AgentEventLevel,
  AgentStatus,
  DesignProject,
  ProjectExecution,
} from '../../types'
import {
  OrchestrationApiError,
  type ExecutionState,
} from '../../services/orchestrationApi'
import {
  classifyExecutionStatus,
  latestExecution,
  type ExecutionStatusClass,
} from '../requirements/execution'
import { createBackendAgents } from './workflow'

type JsonRecord = Record<string, unknown>

export interface WorkflowTraceEntry {
  id: string
  node: string
  timestamp: string | null
  level: AgentEventLevel
  agentId: string
  agentName: string
  message: string
}

export interface WorkflowView {
  status: string
  statusLabel: string
  statusClass: ExecutionStatusClass
  terminal: boolean
  cancelable: boolean
  agents: Agent[]
  events: AgentEvent[]
  traceEntries: WorkflowTraceEntry[]
  completedAgentCount: number
  degradedAgentCount: number
  traceEventCount: number
  lastReportedAt: string | null
}

const STATUS_LABELS: Record<string, string> = {
  queued: 'Queued',
  running: 'Running',
  waiting_for_approval: 'Waiting for approval',
  waiting_for_tool: 'Waiting for tool',
  completed: 'Completed',
  failed: 'Failed',
  cancelled: 'Cancelled',
  reconciliation_required: 'Reconciliation required',
}

function asRecord(value: unknown): JsonRecord | null {
  if (typeof value !== 'object' || value === null || Array.isArray(value)) return null
  return value as JsonRecord
}

function asString(value: unknown): string | null {
  return typeof value === 'string' && value.trim() ? value : null
}

function asNumber(value: unknown): number | null {
  return typeof value === 'number' && Number.isFinite(value) ? value : null
}

function asBoolean(value: unknown): boolean | null {
  return typeof value === 'boolean' ? value : null
}

function asArray(value: unknown): unknown[] {
  return Array.isArray(value) ? value : []
}

/** Translate backend `EvidenceReference` records into the UI citation shape. */
function citationsFromEvidence(value: unknown): Agent['citations'] {
  return asArray(value).flatMap((item) => {
    const evidence = asRecord(item)
    if (!evidence) return []
    const pages = asArray(evidence.pages).filter(
      (page): page is number => typeof page === 'number' && Number.isFinite(page),
    )
    const citationId = asString(evidence.citation_id) ?? undefined
    const documentValue = evidence.document_id
    const documentId =
      typeof documentValue === 'string' || typeof documentValue === 'number'
        ? documentValue
        : undefined
    const filename = asString(evidence.filename) ?? undefined
    const quote = asString(evidence.excerpt) ?? asString(evidence.quote) ?? undefined
    const sourcePath =
      typeof evidence.source_path === 'string' || evidence.source_path === null
        ? evidence.source_path
        : undefined

    if (!citationId && documentId === undefined && !filename && !quote) return []
    return [
      {
        citationId,
        documentId,
        filename,
        pageStart: pages[0],
        pageEnd: pages.length > 0 ? pages[pages.length - 1] : undefined,
        quote,
        sourcePath,
      },
    ]
  })
}

function taskFor(state: ExecutionState | null, agentId: string): JsonRecord | null {
  if (!state) return null
  for (const item of asArray(state.agent_tasks)) {
    const task = asRecord(item)
    if (task && task.agent === agentId) return task
  }
  return null
}

function agentResultFor(state: ExecutionState | null, agentId: string): JsonRecord | null {
  if (!state) return null
  for (const item of asArray(state.agent_results)) {
    const result = asRecord(item)
    if (result && result.agent === agentId) return result
  }
  return null
}

function taskStatus(value: unknown): AgentStatus {
  switch (value) {
    case 'running':
      return 'running'
    case 'completed':
      return 'completed'
    case 'degraded':
      return 'degraded'
    case 'failed':
      return 'failed'
    default:
      return 'pending'
  }
}

function traceRecords(trace: Record<string, unknown>[]): JsonRecord[] {
  return trace
    .map((entry) => asRecord(entry))
    .filter((entry): entry is JsonRecord => entry !== null)
}

function lastTraceRecord(
  records: JsonRecord[],
  node: string,
): JsonRecord | null {
  let found: JsonRecord | null = null
  for (const record of records) {
    if (record.node === node) found = record
  }
  return found
}

function traceTime(records: JsonRecord[], node: string): string | undefined {
  return asString(lastTraceRecord(records, node)?.timestamp) ?? undefined
}

function taskActivity(agentName: string, status: AgentStatus): string {
  switch (status) {
    case 'running':
      return `${agentName} is reporting active work.`
    case 'completed':
      return `${agentName} reported completion.`
    case 'degraded':
      return `${agentName} completed in a degraded state.`
    case 'failed':
      return `${agentName} reported a failure.`
    default:
      return `${agentName} is queued in the backend plan.`
  }
}

function nodeIdentity(node: string): { agentId: string; agentName: string } {
  switch (node) {
    case 'requirements_extraction':
      return { agentId: 'requirements', agentName: 'Requirements Agent' }
    case 'completeness_review':
      return { agentId: 'validation', agentName: 'Validation Agent' }
    case 'geometry':
      return { agentId: 'geometry', agentName: 'Geometry Agent' }
    case 'aerodynamics':
      return { agentId: 'aerodynamics', agentName: 'Aerodynamics Agent' }
    case 'cfd_pipeline':
      return { agentId: 'aerodynamics', agentName: 'Aerodynamics Agent' }
    case 'validation':
      return { agentId: 'validation', agentName: 'Validation Agent' }
    case 'structures':
      return { agentId: 'structures', agentName: 'Structures Agent' }
    case 'fea_pipeline':
      return { agentId: 'structures', agentName: 'Structures Agent' }
    case 'materials':
      return { agentId: 'materials', agentName: 'Materials Agent' }
    case 'optimization':
      return { agentId: 'optimization', agentName: 'Optimization Agent' }
    case 'engineering_evaluation':
      return { agentId: 'workflow', agentName: 'Engineering Evaluation' }
    case 'engineering_coordination':
      return { agentId: 'workflow', agentName: 'Engineering Coordination' }
    case 'finalize':
      return { agentId: 'workflow', agentName: 'Orchestrator' }
    case 'requirements_workflow.failed':
      return { agentId: 'requirements', agentName: 'Requirements Agent' }
    case 'api.cancel':
      return { agentId: 'workflow', agentName: 'Orchestrator' }
    default:
      if (node.startsWith('approval.')) {
        return { agentId: 'workflow', agentName: 'Approval Service' }
      }
      return { agentId: 'workflow', agentName: 'Orchestration workflow' }
  }
}

function countLabel(value: number | null): string {
  return value === null ? 'a count that was not reported' : String(value)
}

/** Convert a backend trace entry into a safe, human-readable event. */
export function describeTraceEntry(record: JsonRecord): {
  message: string
  level: AgentEventLevel
} {
  const node = asString(record.node) ?? 'unknown'
  switch (node) {
    case 'requirements_extraction': {
      const explicit = asNumber(record.explicit_requirement_count)
      const numerical = asNumber(record.numerical_parameter_count)
      return {
        level: 'success',
        message: `Requirements extraction reported ${countLabel(explicit)} explicit requirements and ${countLabel(numerical)} numerical parameters.`,
      }
    }
    case 'completeness_review': {
      const sufficient = asBoolean(record.sufficiently_specified)
      const critical = asNumber(record.critical_gap_count)
      const inconsistencies = asNumber(record.inconsistency_count)
      return {
        level: sufficient === false ? 'warning' : 'success',
        message: `Completeness review reported sufficiently specified: ${
          sufficient === null ? 'not reported' : sufficient ? 'yes' : 'no'
        }; ${countLabel(critical)} critical gaps and ${countLabel(inconsistencies)} inconsistencies.`,
      }
    }
    case 'geometry': {
      const error = asString(record.error)
      if (error) {
        return { level: 'warning', message: `Geometry planning reported an error: ${error}` }
      }
      const status = asString(record.status) ?? 'not reported'
      return {
        level: status === 'failed' || status === 'degraded' ? 'warning' : 'success',
        message: `Geometry planning reported status ${status}; geometry ${asString(record.geometry_id) ?? 'not reported'}; engine ${asString(record.engine) ?? 'not reported'}; ${countLabel(asNumber(record.assumption_count))} assumptions; approval required ${asBoolean(record.approval_required) === true ? 'yes' : 'no'}.`,
      }
    }
    case 'validation': {
      const status = asString(record.agent_status) ?? 'not reported'
      const validationStatus = asString(record.validation_status) ?? 'not reported'
      return {
        level: status === 'failed' || status === 'degraded' ? 'warning' : 'success',
        message: `Validation Agent reported status ${status}; validation status ${validationStatus}; ${countLabel(asNumber(record.finding_count))} findings.`,
      }
    }
    case 'aerodynamics': {
      const status = asString(record.status) ?? 'not reported'
      const calculations = asNumber(record.calculation_count)
      const retrieval = asString(record.knowledge_retrieval_status) ?? 'not reported'
      return {
        level: status === 'failed' || status === 'degraded' ? 'warning' : 'success',
        message: `Aerodynamic assessment reported status ${status}; ${countLabel(calculations)} calculations; knowledge retrieval ${retrieval}.`,
      }
    }
    case 'structures': {
      const status = asString(record.status) ?? 'not reported'
      const calculations = asNumber(record.calculation_count)
      const retrieval = asString(record.knowledge_retrieval_status) ?? 'not reported'
      return {
        level: status === 'failed' || status === 'degraded' ? 'warning' : 'success',
        message: `Structural assessment reported status ${status}; ${countLabel(calculations)} calculations; knowledge retrieval ${retrieval}.`,
      }
    }
    case 'cfd_pipeline': {
      const error = asString(record.error)
      if (error) {
        return { level: 'warning', message: `CFD pipeline reported an error: ${error}` }
      }
      if (asBoolean(record.blocked)) {
        return {
          level: 'warning',
          message: `CFD pipeline did not run (${asString(record.reason) ?? 'blocked'}).`,
        }
      }
      return {
        level: 'success',
        message: `CFD pipeline reported FreeCAD ${asString(record.freecad_status) ?? 'unknown'}, Gmsh ${asString(record.gmsh_status) ?? 'unknown'}, OpenFOAM ${asString(record.openfoam_status) ?? 'unknown'}; convergence ${asString(record.openfoam_convergence) ?? 'not reported'} after ${countLabel(asNumber(record.openfoam_iterations))} iterations.`,
      }
    }
    case 'fea_pipeline': {
      const error = asString(record.error)
      if (error) {
        return { level: 'warning', message: `FEA pipeline reported an error: ${error}` }
      }
      if (asBoolean(record.blocked)) {
        return {
          level: 'warning',
          message: `FEA pipeline did not run (${asString(record.reason) ?? 'blocked'}).`,
        }
      }
      return {
        level: 'success',
        message: `FEA pipeline reported FreeCAD ${asString(record.freecad_status) ?? 'unknown'}, Gmsh ${asString(record.gmsh_status) ?? 'unknown'}, CalculiX ${asString(record.calculix_status) ?? 'unknown'}; convergence ${asString(record.calculix_convergence) ?? 'not reported'} on ${countLabel(asNumber(record.calculix_node_count))} nodes and ${countLabel(asNumber(record.calculix_element_count))} elements.`,
      }
    }
    case 'materials': {
      const status = asString(record.status) ?? 'not reported'
      const retrieval = asString(record.knowledge_retrieval_status) ?? 'not reported'
      return {
        level: status === 'failed' || status === 'degraded' ? 'warning' : 'success',
        message: `Material assessment reported status ${status}; ${countLabel(asNumber(record.candidate_count))} candidates; ${countLabel(asNumber(record.property_count))} properties; knowledge retrieval ${retrieval}.`,
      }
    }
    case 'optimization': {
      const error = asString(record.error)
      if (error) {
        return { level: 'warning', message: `Optimization reported an error: ${error}` }
      }
      if (asBoolean(record.skipped)) {
        return {
          level: 'warning',
          message: `Optimization was skipped (${asString(record.reason) ?? 'not reported'}).`,
        }
      }
      const status = asString(record.status) ?? 'not reported'
      const optimizationStatus = asString(record.optimization_status) ?? 'not reported'
      const retrieval = asString(record.knowledge_retrieval_status) ?? 'not reported'
      return {
        level: status === 'failed' || status === 'degraded' ? 'warning' : 'success',
        message: `Optimization reported status ${status}; comparison status ${optimizationStatus}; ${countLabel(asNumber(record.objective_count))} objectives; ${countLabel(asNumber(record.candidate_comparison_count))} comparisons; knowledge retrieval ${retrieval}.`,
      }
    }
    case 'engineering_evaluation': {
      const error = asString(record.error)
      if (error) {
        return { level: 'warning', message: `Engineering evaluation reported an error: ${error}` }
      }
      if (asBoolean(record.skipped)) {
        return {
          level: 'info',
          message: `Engineering evaluation was skipped (${asString(record.reason) ?? 'not reported'}).`,
        }
      }
      const overall = asString(record.overall_status) ?? 'not reported'
      return {
        level: overall === 'failed' ? 'warning' : 'success',
        message: `Engineering evaluation reported overall status ${overall}; ${countLabel(asNumber(record.passed_count))} passed, ${countLabel(asNumber(record.failed_count))} failed, ${countLabel(asNumber(record.indeterminate_count))} indeterminate.`,
      }
    }
    case 'engineering_coordination': {
      const error = asString(record.error)
      if (error) {
        return { level: 'warning', message: `Engineering coordination reported an error: ${error}` }
      }
      if (asBoolean(record.skipped)) {
        return {
          level: 'info',
          message: `Engineering coordination was skipped (${asString(record.reason) ?? 'not reported'}).`,
        }
      }
      const overall = asString(record.overall_status) ?? 'not reported'
      return {
        level: overall === 'failed' ? 'warning' : 'success',
        message: `Engineering coordination reported overall status ${overall}; ${countLabel(asArray(record.agents_consulted).length)} agents consulted; ${countLabel(asNumber(record.conflict_count))} conflicts.`,
      }
    }
    case 'finalize':
      return {
        level: 'success',
        message: 'The orchestration workflow finalized the execution.',
      }
    case 'requirements_workflow.failed': {
      const category = asString(record.category) ?? 'an unspecified stage'
      return {
        level: 'warning',
        message: `The requirements workflow failed during ${category}.`,
      }
    }
    case 'api.cancel':
      return {
        level: 'warning',
        message: 'The execution was cancelled through the orchestration API.',
      }
    case 'approval.requested':
      return { level: 'info', message: 'The backend recorded an approval request.' }
    case 'approval.decision':
      return { level: 'info', message: 'The backend recorded an approval decision.' }
    case 'approval.execute':
      return { level: 'info', message: 'The backend started an approved action.' }
    case 'approval.expired':
      return { level: 'warning', message: 'The backend recorded an expired approval.' }
    case 'approval.resume_failed':
      return { level: 'warning', message: 'The backend recorded a failed approval resume.' }
    case 'approval.outcome_unknown':
      return {
        level: 'warning',
        message: 'The backend recorded an approval outcome that requires reconciliation.',
      }
    default:
      return {
        level: 'info',
        message: `Orchestration node ${node} reported an event.`,
      }
  }
}

/**
 * Project backend trace entries into safe display events.
 *
 * Only recognition fields are exposed. Raw trace payloads may contain internal
 * state, so unknown fields are deliberately not rendered.
 */
export function mapWorkflowTrace(
  trace: Record<string, unknown>[],
): WorkflowTraceEntry[] {
  return traceRecords(trace).flatMap((record, index) => {
    const node = asString(record.node)
    if (!node) return []
    const timestamp = asString(record.timestamp)
    const identity = nodeIdentity(node)
    const description = describeTraceEntry(record)
    return [
      {
        id: `${node}-${timestamp ?? 'no-time'}-${index}`,
        node,
        timestamp,
        level: description.level,
        agentId: identity.agentId,
        agentName: identity.agentName,
        message: description.message,
      },
    ]
  })
}

function firstKnowledgeReference(state: ExecutionState | null): JsonRecord | null {
  if (!state) return null
  for (const item of asArray(state.knowledge_references)) {
    const reference = asRecord(item)
    if (reference) return reference
  }
  return null
}

function findingsFromTraceRecord(
  record: JsonRecord | null,
  fields: Array<{ key: string; label: string }>,
): string[] {
  if (!record) return []
  return fields.flatMap(({ key, label }) => {
    const value = record[key]
    if (typeof value === 'string' || typeof value === 'number' || typeof value === 'boolean') {
      return [`${label}: ${String(value)}`]
    }
    return []
  })
}

export function workflowStatusLabel(status: string): string {
  return STATUS_LABELS[status] ?? `Unknown backend status (${status})`
}

export function describeWorkflowError(error: unknown): string {
  if (error instanceof OrchestrationApiError) {
    if (error.status === 404) {
      return 'Execution not found on the orchestration backend. It may have been removed, or the stored association is stale.'
    }
    return error.message
  }
  return error instanceof Error ? error.message : 'Unknown orchestration API error'
}

/** Only pending backend statuses may be cancelled. */
export function canCancelWorkflow(status: string): boolean {
  return classifyExecutionStatus(status) === 'pending'
}

/** Mock mode keeps the simulation; hybrid and live use the orchestration API. */
export function usesRealExecution(mode: string): boolean {
  return mode !== 'mock'
}

export function resolveWorkflowExecution(
  project: DesignProject | undefined,
): ProjectExecution | undefined {
  return project ? latestExecution(project) : undefined
}

export function shouldObserveWorkflow(
  mode: string,
  execution: ProjectExecution | undefined,
): boolean {
  return usesRealExecution(mode) && Boolean(execution)
}

interface AgentPatch {
  status: AgentStatus
  activity: string
  findings?: string[]
  completedAt?: string
  output?: string
  providerProvenance?: Agent['providerProvenance']
  knowledgeRetrievalStatus?: Agent['knowledgeRetrievalStatus']
  citations?: Agent['citations']
}

function applyAgentPatch(agents: Agent[], agentId: string, patch: AgentPatch): void {
  const index = agents.findIndex((agent) => agent.id === agentId)
  if (index < 0) return
  const current = agents[index]
  agents[index] = {
    ...current,
    ...patch,
    findings: patch.findings ?? current.findings,
  }
}

/**
 * Build an honest workflow view from backend execution state and trace data.
 *
 * Nothing is inferred from the frontend agent catalogue: an agent is only
 * marked running/completed/failed when the backend reports it. Agents that
 * the coordinator did not select for an execution are marked not_requested;
 * agents that could not be reported are marked unavailable.
 */
export function buildWorkflowView(
  state: ExecutionState | null,
  trace: Record<string, unknown>[],
  execution?: ProjectExecution,
): WorkflowView {
  const status = state?.status ?? execution?.status ?? 'unknown'
  const statusClass = classifyExecutionStatus(status)
  const terminal = statusClass !== 'pending'
  const records = traceRecords(trace)
  const traceEntries = mapWorkflowTrace(trace)
  const agents = createBackendAgents()

  const requirementsTask = taskFor(state, 'requirements')

  /**
   * When the requirements step itself failed, downstream agents were never
   * scheduled by the backend. Marking them "unavailable" with a generic
   * "not reported" message is misleading, so surface the real cause. Agents
   * skipped by coordinator selection use "not_requested" instead.
   */
  const requirementsStepFailed =
    (requirementsTask && taskStatus(requirementsTask.status) === 'failed') ||
    records.some((record) => record.node === 'requirements_workflow.failed')
  const geometryTask = taskFor(state, 'geometry')
  const validationTask = taskFor(state, 'validation')
  const aerodynamicsTask = taskFor(state, 'aerodynamics')
  const structuresTask = taskFor(state, 'structures')

  const requirementsTrace = lastTraceRecord(records, 'requirements_extraction')
  const reviewTrace = lastTraceRecord(records, 'completeness_review')
  const extraction = state?.requirements_extraction ?? null
  const review = state?.completeness_review ?? null

  // Requirements Agent -----------------------------------------------------
  {
    let agentStatus: AgentStatus
    let activity: string
    if (requirementsTask) {
      agentStatus = taskStatus(requirementsTask.status)
      activity = taskActivity('Requirements Agent', agentStatus)
    } else if (extraction) {
      agentStatus = 'completed'
      activity = 'Requirements extraction completed.'
    } else if (terminal) {
      agentStatus = 'unavailable'
      activity = 'No requirements task was reported for this execution.'
    } else {
      agentStatus = 'pending'
      activity = 'Awaiting coordinator task assignment.'
    }

    const findings: string[] = []
    if (requirementsTrace) {
      findings.push(
        ...findingsFromTraceRecord(requirementsTrace, [
          { key: 'explicit_requirement_count', label: 'Explicit requirements reported' },
          { key: 'numerical_parameter_count', label: 'Numerical parameters reported' },
        ]),
      )
    }
    if (findings.length === 0 && extraction) {
      findings.push(
        `Explicit requirements reported: ${extraction.explicit_requirements.length}`,
        `Numerical parameters reported: ${extraction.numerical_parameters.length}`,
      )
    }

    // Knowledge retrieval is a shared service; surface its outcome on the
    // requirements agent, which issued the backend retrieval call.
    const knowledgeReference = firstKnowledgeReference(state)
    if (knowledgeReference) {
      const retrievalStatus = asString(knowledgeReference.retrieval_status)
      if (retrievalStatus) findings.push(`Retrieval status: ${retrievalStatus}`)
      const response = asRecord(knowledgeReference.response)
      if (response) {
        findings.push(`Evidence passages reported: ${asArray(response.passages).length}`)
        if (asBoolean(response.abstained) === true) {
          findings.push(
            `Retrieval abstained${asString(response.abstain_reason) ? `: ${asString(response.abstain_reason)}` : ''}.`,
          )
        }
      }
      const retrievalError = asString(knowledgeReference.error)
      if (retrievalError) findings.push(`Retrieval error: ${retrievalError}`)
    }

    const completedAt =
      agentStatus === 'failed'
        ? traceTime(records, 'requirements_workflow.failed') ??
          traceTime(records, 'requirements_extraction')
        : agentStatus === 'completed' || agentStatus === 'degraded'
          ? traceTime(records, 'requirements_extraction')
          : undefined

    applyAgentPatch(agents, 'requirements', {
      status: agentStatus,
      activity,
      findings,
      completedAt,
      providerProvenance: (agentResultFor(state, 'requirements') as JsonRecord | undefined)?.provider_provenance ?? undefined,
      knowledgeRetrievalStatus: (agentResultFor(state, 'requirements') as JsonRecord | undefined)?.knowledge_retrieval_status as Agent['knowledgeRetrievalStatus'],
      citations: citationsFromEvidence(agentResultFor(state, 'requirements')?.evidence),
    })
  }

  // Geometry Agent ---------------------------------------------------------
  {
    let agentStatus: AgentStatus
    let activity: string
    if (geometryTask) {
      agentStatus = taskStatus(geometryTask.status)
      activity = taskActivity('Geometry Agent', agentStatus)
    } else if (state?.geometry_result) {
      agentStatus = 'completed'
      activity = 'Geometry planning completed.'
    } else if (terminal) {
      agentStatus = requirementsStepFailed ? 'unavailable' : 'not_requested'
      activity = requirementsStepFailed
        ? 'Not run — the requirements step failed.'
        : 'Geometry planning was not requested for this execution.'
    } else {
      agentStatus = 'pending'
      activity = 'Awaiting the coordinator plan.'
    }

    const result = agentResultFor(state, 'geometry')
    const findings = findingsFromTraceRecord(lastTraceRecord(records, 'geometry'), [
      { key: 'geometry_id', label: 'Geometry reported' },
      { key: 'engine', label: 'Geometry engine' },
      { key: 'assumption_count', label: 'Assumptions reported' },
      { key: 'approval_required', label: 'Approval required' },
    ])

    applyAgentPatch(agents, 'geometry', {
      status: agentStatus,
      activity,
      findings,
      completedAt:
        agentStatus === 'completed' || agentStatus === 'degraded' || agentStatus === 'failed'
          ? traceTime(records, 'geometry')
          : undefined,
      providerProvenance: result?.provider_provenance as Agent['providerProvenance'],
      knowledgeRetrievalStatus: result?.knowledge_retrieval_status as Agent['knowledgeRetrievalStatus'],
      citations: citationsFromEvidence(result?.evidence),
    })
  }

  // Validation / completeness review --------------------------------------
  {
    let agentStatus: AgentStatus
    let activity: string
    if (validationTask) {
      agentStatus = taskStatus(validationTask.status)
      activity = taskActivity('Validation Agent', agentStatus)
    } else if (review) {
      agentStatus = 'completed'
      activity = 'Completeness review completed.'
    } else if (terminal) {
      agentStatus = 'unavailable'
      activity = requirementsStepFailed
        ? 'Not run — the requirements step failed.'
        : 'No completeness review was reported for this execution.'
    } else {
      agentStatus = 'pending'
      activity = 'Awaiting the requirements review step.'
    }

    const findings = findingsFromTraceRecord(reviewTrace, [
      { key: 'sufficiently_specified', label: 'Sufficiently specified' },
      { key: 'critical_gap_count', label: 'Critical gaps reported' },
      { key: 'inconsistency_count', label: 'Inconsistencies reported' },
    ])
    if (findings.length === 0 && review) {
      findings.push(
        `Sufficiently specified: ${review.sufficiently_specified ? 'yes' : 'no'}`,
        `Critical gaps reported: ${review.critical_missing_information.length}`,
        `Inconsistencies reported: ${review.inconsistencies.length}`,
      )
    }

    const completedAt =
      agentStatus === 'completed' || agentStatus === 'degraded' || agentStatus === 'failed'
        ? traceTime(records, 'completeness_review')
        : undefined

    applyAgentPatch(agents, 'validation', {
      status: agentStatus,
      activity,
      findings,
      completedAt,
      output: review ? review.summary : undefined,
      providerProvenance: (agentResultFor(state, 'validation') as JsonRecord | undefined)?.provider_provenance ?? undefined,
      knowledgeRetrievalStatus: (agentResultFor(state, 'validation') as JsonRecord | undefined)?.knowledge_retrieval_status as Agent['knowledgeRetrievalStatus'],
      citations: citationsFromEvidence(agentResultFor(state, 'validation')?.evidence),
    })
  }

  // Aerodynamics and Structures ------------------------------------------
  for (const [agentId, task, node, label] of [
    ['aerodynamics', aerodynamicsTask, 'aerodynamics', 'Aerodynamic assessment'],
    ['structures', structuresTask, 'structures', 'Structural assessment'],
  ] as const) {
    let agentStatus: AgentStatus
    let activity: string
    if (task) {
      agentStatus = taskStatus(task.status)
      activity = taskActivity(label, agentStatus)
    } else if (terminal) {
      agentStatus = requirementsStepFailed ? 'unavailable' : 'not_requested'
      activity = requirementsStepFailed
        ? 'Not run — the requirements step failed.'
        : `${label} was not requested for this execution.`
    } else {
      agentStatus = 'pending'
      activity = 'Awaiting the coordinator plan.'
    }

    const record = lastTraceRecord(records, node)
    const findings = findingsFromTraceRecord(record, [
      { key: 'status', label: 'Reported status' },
      { key: 'calculation_count', label: 'Calculations reported' },
      { key: 'knowledge_retrieval_status', label: 'Knowledge retrieval' },
    ])

    applyAgentPatch(agents, agentId, {
      status: agentStatus,
      activity,
      findings,
      completedAt:
        agentStatus === 'completed' || agentStatus === 'degraded' || agentStatus === 'failed'
          ? traceTime(records, node)
          : undefined,
      providerProvenance: (agentResultFor(state, agentId) as JsonRecord | undefined)?.provider_provenance ?? undefined,
      knowledgeRetrievalStatus: (agentResultFor(state, agentId) as JsonRecord | undefined)?.knowledge_retrieval_status as Agent['knowledgeRetrievalStatus'],
      citations: citationsFromEvidence(agentResultFor(state, agentId)?.evidence),
    })
  }

  // Materials and Optimization -------------------------------------------
  for (const spec of [
    {
      agentId: 'materials',
      node: 'materials',
      label: 'Material assessment',
      fields: [
        { key: 'status', label: 'Reported status' },
        { key: 'candidate_count', label: 'Candidates reported' },
        { key: 'property_count', label: 'Properties reported' },
        { key: 'knowledge_retrieval_status', label: 'Knowledge retrieval' },
      ],
    },
    {
      agentId: 'optimization',
      node: 'optimization',
      label: 'Optimization',
      fields: [
        { key: 'status', label: 'Reported status' },
        { key: 'optimization_status', label: 'Comparison status' },
        { key: 'objective_count', label: 'Objectives reported' },
        { key: 'candidate_comparison_count', label: 'Comparisons reported' },
        { key: 'knowledge_retrieval_status', label: 'Knowledge retrieval' },
      ],
    },
  ] as const) {
    const task = taskFor(state, spec.agentId)
    let agentStatus: AgentStatus
    let activity: string
    if (task) {
      agentStatus = taskStatus(task.status)
      activity = taskActivity(spec.label, agentStatus)
    } else if (terminal) {
      agentStatus = requirementsStepFailed ? 'unavailable' : 'not_requested'
      activity = requirementsStepFailed
        ? 'Not run — the requirements step failed.'
        : `${spec.label} was not requested for this execution.`
    } else {
      agentStatus = 'pending'
      activity = 'Awaiting the coordinator plan.'
    }

    const result = agentResultFor(state, spec.agentId)
    const findings = findingsFromTraceRecord(
      lastTraceRecord(records, spec.node),
      spec.fields.map((field) => ({ key: field.key, label: field.label })),
    )

    applyAgentPatch(agents, spec.agentId, {
      status: agentStatus,
      activity,
      findings,
      completedAt:
        agentStatus === 'completed' || agentStatus === 'degraded' || agentStatus === 'failed'
          ? traceTime(records, spec.node)
          : undefined,
      providerProvenance: result?.provider_provenance as Agent['providerProvenance'],
      knowledgeRetrievalStatus: result?.knowledge_retrieval_status as Agent['knowledgeRetrievalStatus'],
      citations: citationsFromEvidence(result?.evidence),
    })
  }

  const events: AgentEvent[] = traceEntries.map((entry) => ({
    id: entry.id,
    agentId: entry.agentId,
    agentName: entry.agentName,
    timestamp: entry.timestamp ?? '',
    level: entry.level,
    message: entry.message,
  }))

  const timestampCandidates = [
    asString(state?.timestamps?.updated),
    asString(state?.timestamps?.completed),
    ...traceEntries.map((entry) => entry.timestamp),
  ].filter(
    (value): value is string =>
      typeof value === 'string' &&
      value.trim().length > 0 &&
      !Number.isNaN(new Date(value).getTime()),
  )

  const lastReportedAt =
    timestampCandidates.length > 0
      ? timestampCandidates.reduce((latest, candidate) =>
          new Date(candidate).getTime() > new Date(latest).getTime() ? candidate : latest,
        )
      : null

  return {
    status,
    statusLabel: workflowStatusLabel(status),
    statusClass,
    terminal,
    cancelable: canCancelWorkflow(status),
    agents,
    events,
    traceEntries,
    completedAgentCount: agents.filter((agent) => agent.status === 'completed').length,
    degradedAgentCount: agents.filter((agent) => agent.status === 'degraded').length,
    traceEventCount: traceEntries.length,
    lastReportedAt,
  }
}
