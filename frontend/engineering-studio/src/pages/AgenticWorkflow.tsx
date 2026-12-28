import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { useNavigate, useParams } from 'react-router-dom'
import {
  Activity,
  ArrowRight,
  ChevronDown,
  ChevronRight,
  FileText,
  Loader2,
  Radio,
  RefreshCw,
  RotateCcw,
  Terminal,
  XCircle,
} from 'lucide-react'
import { useApp } from '../app/store'
import { useWorkflowExecution } from '../hooks/useWorkflowExecution'
import { buildWorkflowTicks, createInitialAgents, AGENT_DEFINITIONS } from '../features/agents/workflow'
import {
  buildWorkflowView,
  resolveWorkflowExecution,
  usesRealExecution,
  workflowStatusLabel,
  type WorkflowView,
} from '../features/agents/executionWorkflow'
import {
  attachExecution,
  confirmRequirements,
  RequirementsSubmissionError,
} from '../features/requirements/execution'
import { orchestrationApi } from '../services/orchestrationApi'
import { cn, formatTime } from '../utils'
import {
  AgentStatusIcon,
  CheckLine,
  InfoRow,
  Modal,
  PageHeader,
  Panel,
  ProgressBar,
  SimulatedBadge,
} from '../components/ui'
import { emptyRequirements, summarizeRequirements } from '../features/requirements/requirements'
import { RequirementsExecutionPanel } from '../features/requirements/RequirementsExecutionPanel'
import type { Agent, AgentEvent, AgentStatus } from '../types'

function agentStatusLabel(status: AgentStatus): string {
  switch (status) {
    case 'completed':
      return 'Completed'
    case 'running':
      return 'Running'
    case 'failed':
      return 'Failed'
    case 'degraded':
      return 'Degraded'
    case 'not_requested':
      return 'Not requested'
    case 'unavailable':
      return 'Unavailable'
    default:
      return 'Pending'
  }
}

function agentBadgeClass(status: AgentStatus): string {
  switch (status) {
    case 'completed':
      return 'badge-green'
    case 'running':
      return 'badge-blue'
    case 'failed':
      return 'badge border-danger-500/25 bg-danger-500/10 text-danger-400'
    case 'degraded':
      return 'badge border-warn-400/25 bg-warn-400/10 text-warn-400'
    case 'not_requested':
      return 'badge border-white/10 bg-white/[0.03] text-slate-500'
    case 'unavailable':
      return 'badge border-white/10 bg-white/[0.03] text-slate-500'
    default:
      return 'badge-neutral'
  }
}

function workflowBadgeClass(statusClass: WorkflowView['statusClass']): string {
  switch (statusClass) {
    case 'completed':
      return 'badge border-success-500/25 bg-success-500/10 text-success-400'
    case 'pending':
      return 'badge border-electric-500/25 bg-electric-500/10 text-electric-400'
    case 'failed':
      return 'badge border-danger-500/25 bg-danger-500/10 text-danger-400'
    case 'cancelled':
      return 'badge border-white/10 bg-white/[0.04] text-slate-300'
    default:
      return 'badge border-warn-400/25 bg-warn-400/10 text-warn-400'
  }
}

function timelineDotClass(status: AgentStatus | undefined): string {
  switch (status) {
    case 'completed':
      return 'border-success-400 bg-success-400'
    case 'running':
      return 'border-electric-400 bg-electric-400 animate-pulse-dot'
    case 'failed':
      return 'border-danger-400 bg-danger-400'
    case 'degraded':
      return 'border-warn-400 bg-warn-400'
    case 'not_requested':
      return 'border-slate-800 bg-navy-900'
    case 'unavailable':
      return 'border-slate-800 bg-navy-900'
    default:
      return 'border-slate-700 bg-navy-900'
  }
}

function reportedTime(agent: Agent | undefined, isMock: boolean): string {
  if (!agent) return isMock ? 'queued' : 'not reported'
  if (agent.completedAt) {
    return isMock ? `completed ${formatTime(agent.completedAt)}` : `reported ${formatTime(agent.completedAt)}`
  }
  if (agent.startedAt) return `started ${formatTime(agent.startedAt)}`
  if (agent.status === 'running') return 'in progress'
  if (agent.status === 'not_requested') return 'not requested'
  if (agent.status === 'unavailable') return 'not available'
  if (agent.status === 'pending') return 'queued'
  return 'not reported'
}

function AgentCard({ agent, index, isExpanded, onToggle, isMock }: { agent: Agent; index: number; isExpanded: boolean; onToggle: (id: string) => void; isMock: boolean }) {
  const missingTime = isMock ? '—' : 'Not reported'
  const retrievalStatusTone =
    agent.knowledgeRetrievalStatus === 'succeeded' ? 'text-success-400' :
    agent.knowledgeRetrievalStatus === 'failed' ? 'text-danger-400' :
    'text-slate-500'
  return (
    <div key={agent.id} className={cn('panel overflow-hidden transition-colors', agent.status === 'running' && 'border-electric-500/40 shadow-glow')}>
      <button onClick={() => onToggle(agent.id)} className="flex w-full items-center gap-3 px-4 py-2.5 text-left">
        <span className="flex h-8 w-8 shrink-0 items-center justify-center rounded-md border border-white/[0.08] bg-white/[0.03] font-mono text-[10px] text-slate-400">
          {String(index + 1).padStart(2, '0')}
        </span>
        <div className="min-w-0 flex-1">
          <div className="flex flex-wrap items-center gap-2">
            <p className="text-[13px] font-medium text-slate-100">{agent.name}</p>
            <span className={cn('badge', agentBadgeClass(agent.status))}>
              {agentStatusLabel(agent.status)}
            </span>
          </div>
          <p className="mt-0.5 truncate text-[11px] text-slate-500">
            {agent.status === 'pending' ? agent.description : agent.activity}
          </p>
        </div>
        <AgentStatusIcon status={agent.status} />
        {isExpanded ? <ChevronDown className="h-4 w-4 text-slate-600" /> : <ChevronRight className="h-4 w-4 text-slate-600" />}
      </button>
      {isExpanded && (
        <div className="animate-fade-in border-t border-white/[0.06] px-4 py-3">
          <div className="grid gap-2 sm:grid-cols-2">
            <DetailLine label="Started" value={agent.startedAt ? formatTime(agent.startedAt) : missingTime} />
            <DetailLine label="Completed" value={agent.completedAt ? formatTime(agent.completedAt) : missingTime} />
          </div>
          {agent.findings.length > 0 && (
            <div className="mt-3">
              <p className="eyebrow mb-2">{isMock ? 'Findings' : 'Reported findings'}</p>
              <ul className="space-y-1.5">
                {agent.findings.map((finding, findingIndex) => (
                  <li key={findingIndex} className="flex gap-2 text-[11px] text-slate-400">
                    <ChevronRight className="mt-0.5 h-3 w-3 shrink-0 text-electric-400" />
                    {finding}
                  </li>
                ))}
              </ul>
            </div>
          )}
          {agent.output && (
            <div className="mt-3 rounded-md border border-white/[0.06] bg-navy-950/60 p-3">
              <p className="eyebrow mb-1.5">Agent output</p>
              <p className="text-[11px] leading-relaxed text-slate-400">{agent.output}</p>
            </div>
          )}
          {agent.status === 'pending' && (
            <p className="mt-2 text-[11px] text-slate-600">This agent has not started yet.</p>
          )}
          {agent.status === 'not_requested' && (
            <p className="mt-2 text-[11px] text-slate-600">
              The coordinator did not select this agent for the current execution.
            </p>
          )}
          {agent.status === 'unavailable' && (
            <p className="mt-2 text-[11px] text-slate-600">
              No execution data was reported for this agent in the current orchestration
              backend.
            </p>
          )}
          {agent.providerProvenance && (
            <div className="mt-3 rounded-lg border border-white/[0.06] bg-white/[0.02] p-3">
              <p className="eyebrow mb-2">Provider provenance</p>
              <InfoRow label="Provider" value={agent.providerProvenance.provider ?? 'unknown'} />
              <InfoRow label="Model" value={agent.providerProvenance.model ?? 'not recorded'} />
              <InfoRow label="Fallback used" value={String(agent.providerProvenance.fallbackUsed ?? false)} />
              <InfoRow label="Timestamp" value={agent.providerProvenance.timestamp ?? 'not recorded'} />
            </div>
          )}
          {agent.knowledgeRetrievalStatus && (
            <div className="mt-3 rounded-lg border border-white/[0.06] bg-white/[0.02] p-3">
              <div className="mb-2 flex items-center justify-between">
                <p className="eyebrow">Knowledge retrieval</p>
                <span className={cn('text-[10px] font-mono', retrievalStatusTone)}>
                  {agent.knowledgeRetrievalStatus}
                </span>
              </div>
              {agent.citations && agent.citations.length > 0 && (
                <div className="mt-2">
                  <p className="eyebrow mb-2">Citations ({agent.citations.length})</p>
                  {agent.citations.map((citation, citationIndex) => (
                    <div key={citation.citationId ?? citationIndex} className="rounded border border-white/[0.05] bg-navy-950/40 p-2">
                      <p className="flex items-center gap-1.5 text-[10px] font-medium text-slate-400">
                        <FileText className="h-3 w-3" />
                        {citation.filename || 'Knowledge source'}
                        {citation.pageStart !== undefined && citation.pageEnd !== undefined && (
                          <span className="font-mono text-slate-600">p. {citation.pageStart}–{citation.pageEnd}</span>
                        )}
                        {citation.citationId && (
                          <span className="ml-auto font-mono text-slate-600">{citation.citationId}</span>
                        )}
                      </p>
                      {citation.quote && (
                        <p className="mt-1 text-[11px] leading-relaxed text-slate-500">{citation.quote}</p>
                      )}
                    </div>
                  ))}
                </div>
              )}
            </div>
          )}
        </div>
      )}
    </div>
  )
}

export default function AgenticWorkflow() {
  const { projectId } = useParams()
  const navigate = useNavigate()
  const { getProject, updateProject, showToast } = useApp()
  const project = getProject(projectId)
  const mode = 'live' as const
  const isMock = !usesRealExecution(mode)
  const [expanded, setExpanded] = useState<string[]>(['requirements'])
  const [showRequirements, setShowRequirements] = useState(false)
  const [refinedBrief, setRefinedBrief] = useState('')
  const [submissionErrors, setSubmissionErrors] = useState<string[]>([])
  const completedHandled = useRef(false)

  const observation = useWorkflowExecution(project, mode)
  const association = resolveWorkflowExecution(project)
  const workflowView = useMemo(() => {
    const backendTrace = observation.trace.length > 0 ? observation.trace : observation.state?.trace ?? []
    return buildWorkflowView(
      observation.state,
      backendTrace,
      observation.execution ?? association,
    )
  }, [association, observation.execution, observation.state, observation.trace])

  const liveCompleted = !isMock && workflowView.statusClass === 'completed'
  const geometryResult = observation.state?.geometry_result
  const geometryNeedsRefinement = Boolean(
    geometryResult && ['failed', 'degraded', 'needs_clarification'].includes(geometryResult.status),
  )
  const advancedExecution = useRef<string | undefined>(undefined)

  // Persist the completed stage so Projects/Dashboard open the report directly
  // instead of sending the user back to the finished workflow.
  useEffect(() => {
    if (!liveCompleted || !project) return
    const executionId = association?.executionId ?? project.id
    if (advancedExecution.current === executionId) return
    advancedExecution.current = executionId
    if (project.stage !== 'results' || project.status !== 'Results Ready') {
      updateProject(project.id, { stage: 'results', status: 'Results Ready' })
    }
  }, [association?.executionId, liveCompleted, project, updateProject])

  const total = buildWorkflowTicks(project?.requirements ?? emptyRequirements()).length
  const step = project?.workflowStep ?? 0
  const percent = Math.min(100, Math.round((step / total) * 100))
  const complete = isMock && project?.stage === 'results'
  const agents = isMock ? project?.agents ?? [] : workflowView.agents
  const events = isMock ? project?.events ?? [] : workflowView.events
  const currentAgent = agents.find((agent) => agent.status === 'running')

  useEffect(() => {
    if (!isMock || !complete || !project || completedHandled.current) return
    completedHandled.current = true
    showToast('Workflow complete', 'Engineering results are ready for review.', 'success')
    const timer = window.setTimeout(() => navigate(`/results/${project.id}`), 2400)
    return () => window.clearTimeout(timer)
  }, [complete, isMock, navigate, project, showToast])

  const handleRetry = useCallback(
    async (answers: Record<string, string>) => {
      if (!project) return
      const answerText = Object.entries(answers)
        .filter(([, value]) => value.trim())
        .map(([question, answer]) => `Q: ${question}\nA: ${answer}`)
        .join('\n\n')

      if (!answerText.trim()) {
        showToast('Clarification required', 'Please provide answers before retrying.', 'warning')
        return
      }

      setSubmissionErrors([])

      try {
        updateProject(project.id, (current) => ({
          ...current,
          requirements: {
            ...current.requirements,
            description: `${current.requirements.description}\n\nClarification answers:\n${answerText}`.trim(),
          },
        }))

        const updated = getProject(project.id)
        if (!updated) return

        const result = await confirmRequirements(updated, mode, { api: orchestrationApi })
        updateProject(project.id, (current) =>
          attachExecution(
            {
              ...current,
              requirements: { ...current.requirements, confirmedAt: new Date().toISOString() },
              name: current.name.trim() || `${current.requirements.componentType || 'Aircraft'} design`,
              componentType: current.requirements.componentType || 'Aircraft component',
            },
            result.execution,
          ),
        )
        showToast(
          'Requirements resubmitted',
          'The Requirements Agent is reviewing your clarification answers.',
          'success',
        )
      } catch (error) {
        if (error instanceof RequirementsSubmissionError) {
          setSubmissionErrors(error.issues.map((issue) => issue.message))
        } else {
          const message = error instanceof Error ? error.message : 'Resubmission failed.'
          setSubmissionErrors([message])
          showToast('Resubmission failed', message, 'warning')
        }
      }
    },
    [project, mode, updateProject, getProject, showToast],
  )

  const handleRefine = useCallback(() => {
    if (!project) return
    setRefinedBrief(project.requirements.description ?? '')
    setShowRequirements(true)
  }, [project])

  const submitRefinedBrief = useCallback(async () => {
    if (!project || !refinedBrief.trim()) return
    const updatedProject = {
      ...project,
      requirements: { ...project.requirements, description: refinedBrief.trim() },
    }
    updateProject(project.id, updatedProject)
    setShowRequirements(false)
    setSubmissionErrors([])
    try {
      const result = await confirmRequirements(updatedProject, mode, { api: orchestrationApi })
      updateProject(project.id, (current) => attachExecution(current, result.execution))
      showToast('Requirements resubmitted', 'The updated brief and its existing parameters were sent for review.', 'success')
    } catch (error) {
      const message = error instanceof Error ? error.message : 'Resubmission failed.'
      setSubmissionErrors([message])
      showToast('Resubmission failed', message, 'warning')
    }
  }, [project, refinedBrief, mode, updateProject, showToast])

  if (!project) {
    return (
      <div className="panel p-10 text-center">
        <p className="text-sm text-slate-400">Project not found.</p>
        <button onClick={() => navigate('/projects')} className="btn-primary mt-4">Back to projects</button>
      </div>
    )
  }

  const restart = () => {
    completedHandled.current = false
    updateProject(project.id, {
      stage: 'workflow',
      status: 'Optimizing',
      workflowStep: 0,
      agents: createInitialAgents(),
      events: [],
      results: undefined,
      model: undefined,
    })
    setExpanded(['requirements'])
    showToast('Workflow restarted', 'All agents reset to pending.', 'info')
  }

  const toggle = (id: string) =>
    setExpanded((current) => (current.includes(id) ? current.filter((item) => item !== id) : [...current, id]))

  const modeLabel = mode === 'live' ? 'Live' : 'Hybrid'
  const workflowHeadline = isMock
    ? complete
      ? 'Workflow complete'
      : currentAgent
        ? `${currentAgent.name} running`
        : 'Initializing agents'
    : association
      ? workflowStatusLabel(workflowView.status)
      : 'No execution associated'

  return (
    <div className="animate-fade-in">
      <PageHeader
        eyebrow={isMock ? 'Live simulation' : 'Orchestration execution'}
        title="Agentic Workflow"
        description={
          isMock
            ? `Multi-agent engineering pipeline for ${project.name}. Every event below is simulated.`
            : association
              ? `Backend execution ${association.executionId} for ${project.name}. Status, trace and agent activity are read from the orchestration service.`
              : `No orchestration execution is associated with ${project.name}. Submit requirements from New Design in ${mode} mode to create one.`
        }
        actions={
          isMock ? (
            <>
              <SimulatedBadge />
              <button onClick={() => setShowRequirements(true)} className="btn-ghost">
                <FileText className="h-4 w-4" />
                View requirements
              </button>
              {complete ? (
                <button onClick={() => navigate(`/results/${project.id}`)} className="btn-solid">
                  View results
                  <ArrowRight className="h-4 w-4" />
                </button>
              ) : (
                <button onClick={restart} className="btn-ghost" title="Restart workflow">
                  <RotateCcw className="h-4 w-4" />
                  Restart
                </button>
              )}
            </>
          ) : (
            <>
              <span className={workflowBadgeClass(workflowView.statusClass)}>
                {workflowView.statusClass === 'pending' ? <Loader2 className="h-3 w-3 animate-spin" /> : null}
                {association ? workflowView.statusLabel : 'Not submitted'}
              </span>
              <button
                onClick={observation.refresh}
                disabled={!association || observation.refreshing}
                className="btn-ghost"
              >
                <RefreshCw className={"h-4 w-4" + (observation.refreshing ? ' animate-spin' : '')} />
                Refresh
              </button>
              {association && workflowView.cancelable && !observation.error && (
                <button
                  onClick={() => void observation.cancel()}
                  disabled={observation.cancelling}
                  className="btn-ghost"
                  title="Ask the backend to cancel this execution"
                >
                  {observation.cancelling ? (
                    <Loader2 className="h-4 w-4 animate-spin" />
                  ) : (
                    <XCircle className="h-4 w-4" />
                  )}
                  {observation.cancelling ? <Loader2 className="h-4 w-4 animate-spin" /> : <XCircle className="h-4 w-4" />}
                  {observation.cancelling ? 'Cancelling…' : 'Cancel execution'}
                </button>
              )}
              <button onClick={() => setShowRequirements(true)} className="btn-ghost">
                <FileText className="h-4 w-4" />
                View requirements
              </button>
              {liveCompleted && (
                <button onClick={() => navigate(`/results/${project.id}`)} className="btn-solid">
                  <ArrowRight className="h-4 w-4" />
                  View results
                </button>
              )}
            </>
          )
        }
      />

      {liveCompleted && (
        <Panel className="mb-4" bodyClassName="p-3">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <CheckLine tone="pass">
              The engineering workflow completed. Open the results report to review the
              engineering report, then proceed to 3D modeling.
            </CheckLine>
            <button onClick={() => navigate(`/results/${project.id}`)} className="btn-solid btn-sm">
              Open results
              <ArrowRight className="h-3.5 w-3.5" />
            </button>
          </div>
        </Panel>
      )}

      {!isMock && !association && (
        <Panel className="mb-4" bodyClassName="p-3">
          <CheckLine tone="warning">
            This project has no stored execution association. No workflow was started and no
            simulated progress was substituted. Submit the requirements from New Design while the
            frontend is in {mode} mode.
          </CheckLine>
        </Panel>
      )}

      {!isMock && observation.error && (
        <Panel className="mb-4" bodyClassName="p-3">
          <div className="flex flex-col gap-3 sm:flex-row sm:items-start sm:justify-between">
            <div>
              <p className="eyebrow mb-2 text-danger-400">Backend observation error</p>
              <CheckLine tone="fail">{observation.error}</CheckLine>
              <p className="mt-2 text-[11px] text-slate-500">
                The page stopped polling. Existing execution data is not replaced with simulated
                activity. Retry when the orchestrator is reachable.
              </p>
            </div>
            <button onClick={observation.refresh} className="btn-ghost btn-sm">
              <RefreshCw className="h-3.5 w-3.5" />
              Retry
            </button>
          </div>
        </Panel>
      )}

      {!isMock && observation.cancelError && (
        <Panel className="mb-4" bodyClassName="p-3">
          <p className="eyebrow mb-2 text-danger-400">Cancellation rejected</p>
          <CheckLine tone="fail">{observation.cancelError}</CheckLine>
        </Panel>
      )}

      {!isMock && observation.cancelNotice && (
        <Panel className="mb-4" bodyClassName="p-3">
          <CheckLine tone="warning">{observation.cancelNotice}</CheckLine>
        </Panel>
      )}

      {geometryNeedsRefinement && geometryResult && (
        <Panel
          className="mb-4"
          title="Geometry needs refinement"
          subtitle="The Geometry Agent returned the inputs and checks that need attention."
          bodyClassName="space-y-3 p-3"
        >
          {(geometryResult.error || (geometryResult.issues?.length ?? 0) > 0) && (
            <div className="space-y-1.5">
              {geometryResult.error && <CheckLine tone="fail">{geometryResult.error}</CheckLine>}
              {geometryResult.issues?.map((issue) => <CheckLine key={issue} tone="warning">{issue}</CheckLine>)}
            </div>
          )}
          {observation.state?.geometry_specification && (
            <details className="rounded-lg border border-white/[0.06] p-3">
              <summary className="cursor-pointer text-[11px] font-medium text-slate-300">Geometry parameters submitted</summary>
              <pre className="mt-2 overflow-x-auto whitespace-pre-wrap font-mono text-[10px] leading-relaxed text-slate-400">
                {JSON.stringify(observation.state.geometry_specification, null, 2)}
              </pre>
            </details>
          )}
          <button onClick={handleRefine} className="btn-solid btn-sm">
            <RefreshCw className="h-3.5 w-3.5" />
            Refine requirements here
          </button>
        </Panel>
      )}

      <Panel className="mb-4" bodyClassName="p-3">
        <div className="flex flex-wrap items-center gap-x-8 gap-y-4">
          <div className="min-w-[220px] flex-1">
            <div className="mb-2 flex items-center justify-between gap-3">
              <span className="flex items-center gap-2 text-xs font-medium text-slate-200">
                <Activity className="h-3.5 w-3.5 text-electric-400" />
                {workflowHeadline}
              </span>
              <span className="font-mono text-xs text-slate-400">
                {isMock ? `${Math.min(step, total)} / ${total}` : `${workflowView.traceEventCount} trace events`}
              </span>
            </div>
            {isMock ? (
              <ProgressBar value={percent} tone={complete ? 'green' : 'blue'} />
            ) : association ? (
              <div className="flex flex-wrap items-center gap-2 text-[11px] text-slate-500">
                <span className="badge border-white/10 bg-white/[0.03] font-mono text-slate-300">
                  {workflowView.status}
                </span>
                <span>
                  {observation.observing
                    ? 'Observing the backend'
                    : workflowView.terminal
                      ? 'Terminal state reached; polling stopped'
                      : 'Not currently polling'}
                </span>
                {workflowView.lastReportedAt && (
                  <span className="text-slate-600">
                    Backend timestamp {formatTime(workflowView.lastReportedAt)}
                  </span>
                )}
              </div>
            ) : (
              <p className="text-[11px] text-slate-500">
                Status and progress are unavailable until an execution is associated with this
                project.
              </p>
            )}
          </div>
          <div className="flex items-center gap-6">
            <div>
              <p className="eyebrow mb-1">Stage</p>
              <p className="font-mono text-xs text-slate-200">
                {isMock
                  ? complete
                    ? 'Results ready'
                    : `Step ${Math.min(step + 1, total)}`
                  : workflowView.statusLabel}
              </p>
            </div>
            <div>
              <p className="eyebrow mb-1">{isMock ? 'Agents done' : 'Agents completed'}</p>
              <p className="font-mono text-xs text-slate-200">
                {isMock
                  ? `${project.agents.filter((agent) => agent.status === 'completed').length} / ${project.agents.length}`
                  : `${workflowView.completedAgentCount}${workflowView.degradedAgentCount > 0 ? ` · ${workflowView.degradedAgentCount} degraded` : ''}`}
              </p>
            </div>
            <div>
              <p className="eyebrow mb-1">Mode</p>
              <p className={cn('font-mono text-xs', isMock ? 'text-cyanx-400' : 'text-success-400')}>
                {isMock ? 'Simulated' : modeLabel}
              </p>
            </div>
          </div>
        </div>
      </Panel>

      <div className="grid gap-4 xl:grid-cols-[minmax(0,1fr)_380px]">
        <div className="space-y-3">
          <div className="flex items-center justify-between px-1">
            <h2 className="panel-title">Specialized agents</h2>
            <span className="text-[11px] text-slate-500">
              {isMock ? 'Click an agent to inspect findings' : 'Only backend-reported activity is shown'}
            </span>
          </div>
          {agents.map((agent, index) => (
            <AgentCard
              key={agent.id}
              agent={agent}
              index={index}
              isExpanded={expanded.includes(agent.id)}
              onToggle={toggle}
              isMock={isMock}
            />
          ))}
        </div>

        <div className="space-y-4 xl:sticky xl:top-[80px] xl:self-start">
          <Panel
            title="Agent communications"
            subtitle={isMock ? 'Simulated inter-agent event stream' : 'Backend execution trace (read-only)'}
            actions={<Radio className="h-4 w-4 text-electric-400" />}
            bodyClassName="p-0"
          >
            {!isMock && observation.traceError && (
              <div className="border-b border-warn-400/20 bg-warn-400/[0.05] px-4 py-3">
                <CheckLine tone="warning">
                  Trace retrieval failed: {observation.traceError}
                </CheckLine>
              </div>
            )}
            <div className="max-h-[320px] min-h-[160px] overflow-y-auto px-4 py-3">
              {events.length === 0 ? (
                <div className="flex h-40 flex-col items-center justify-center gap-2 text-center">
                  <Terminal className="h-5 w-5 text-slate-600" />
                  <p className="text-xs text-slate-500">
                    {isMock
                      ? 'Waiting for the first agent event…'
                      : association
                        ? 'No trace events have been reported by the backend yet.'
                        : 'No execution is associated with this project.'}
                  </p>
                </div>
              ) : (
                <div className="space-y-3">
                  {[...events].reverse().map((event) => (
                    <EventLine key={event.id} event={event} />
                  ))}
                </div>
              )}
            </div>
          </Panel>

          <Panel
            title="Execution timeline"
            subtitle={isMock ? 'Ordered agent activity' : 'Agent state reported by orchestration'}
          >
            <div className="space-y-0">
              {AGENT_DEFINITIONS.map((definition, index) => {
                const agent = agents.find((item) => item.id === definition.id)
                const state = agent?.status
                return (
                  <div key={definition.id} className="flex gap-3">
                    <div className="flex flex-col items-center">
                      <span className={cn('mt-1 h-2.5 w-2.5 shrink-0 rounded-full border-2', timelineDotClass(state))} />
                      {index < AGENT_DEFINITIONS.length - 1 && (
                        <span className={cn('w-px flex-1', state === 'completed' ? 'bg-success-500/40' : 'bg-white/[0.07]')} />
                      )}
                    </div>
                    <div className="pb-2">
                      <p className={cn('text-[11px] font-medium', state === 'pending' || state === 'not_requested' || state === 'unavailable' ? 'text-slate-600' : state === 'failed' ? 'text-danger-400' : state === 'degraded' ? 'text-warn-400' : 'text-slate-300')}>
                        {definition.name}
                      </p>
                      <p className="mt-0.5 font-mono text-[9px] text-slate-600">
                        {isMock
                          ? `${agent?.startedAt ? formatTime(agent.startedAt) : 'queued'}${agent?.completedAt ? ` → ${formatTime(agent.completedAt)}` : ''}`
                          : reportedTime(agent, isMock)}
                      </p>
                    </div>
                  </div>
                )}
              )}
            </div>
          </Panel>
        </div>
      </div>

      {!isMock && association && (
        <div className="mt-4">
          {submissionErrors.length > 0 && (
            <Panel className="mb-4" bodyClassName="p-3">
              <div className="rounded-lg border border-danger-500/25 bg-danger-500/[0.06] p-3">
                <p className="eyebrow mb-2 text-danger-400">Resubmission blocked</p>
                <div className="space-y-1.5">
                  {submissionErrors.map((error) => (
                    <CheckLine key={error} tone="fail">{error}</CheckLine>
                  ))}
                </div>
              </div>
            </Panel>
          )}
          <RequirementsExecutionPanel
            project={project}
            onRefine={handleRefine}
            onRetry={handleRetry}
          />
        </div>
      )}

      <Modal open={showRequirements} onClose={() => setShowRequirements(false)} title="Refine requirements" subtitle={`${project.name} · Existing parameters are preserved when you resubmit.`}>
        <div className="space-y-3">
          <pre className="whitespace-pre-wrap font-mono text-xs leading-relaxed text-slate-300">{summarizeRequirements(project.requirements)}</pre>
          <label className="block text-xs text-slate-400" htmlFor="workflow-refined-brief">Updated design brief</label>
          <textarea id="workflow-refined-brief" className="field min-h-32 w-full resize-y text-xs" value={refinedBrief} onChange={(event) => setRefinedBrief(event.target.value)} />
          <div className="flex justify-end gap-2">
            <button className="btn-ghost btn-sm" onClick={() => setShowRequirements(false)}>Cancel</button>
            <button className="btn-solid btn-sm" onClick={() => void submitRefinedBrief()} disabled={!refinedBrief.trim()}>Save and resubmit</button>
          </div>
        </div>
      </Modal>
    </div>
  )
}

function DetailLine({ label, value }: { label: string; value: string }) {
  return (
    <div className="flex items-center justify-between rounded-md border border-white/[0.05] bg-white/[0.02] px-2.5 py-1.5">
      <span className="text-[10px] text-slate-500">{label}</span>
      <span className="font-mono text-[10px] text-slate-300">{value}</span>
    </div>
  )
}

function EventLine({ event }: { event: AgentEvent }) {
  const dot =
    event.level === 'success'
      ? 'bg-success-400'
      : event.level === 'warning'
        ? 'bg-warn-400'
        : event.level === 'agent'
          ? 'bg-electric-400'
          : 'bg-cyanx-400'
  return (
    <div className="animate-fade-in flex gap-3">
      <div className="flex flex-col items-center">
        <span className={cn('mt-1.5 h-1.5 w-1.5 shrink-0 rounded-full', dot)} />
        <span className="mt-1 w-px flex-1 bg-white/[0.06]" />
      </div>
      <div className="min-w-0 flex-1 pb-1">
        <div className="flex items-center gap-2">
          <span className="font-mono text-[9px] text-slate-600">
            {event.timestamp ? formatTime(event.timestamp) : 'time not reported'}
          </span>
          <span className="truncate text-[10px] font-medium text-electric-400/80">{event.agentName}</span>
        </div>
        <p className="mt-0.5 text-[11px] leading-relaxed text-slate-400">{event.message}</p>
      </div>
    </div>
  )
}
