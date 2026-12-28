import { useState } from 'react'
import {
  AlertTriangle,
  BookOpen,
  CheckCircle2,
  Clock3,
  FileSearch,
  Loader2,
  RefreshCw,
  XCircle,
} from 'lucide-react'
import { CheckLine, InfoRow, Panel } from '../../components/ui'
import { latestExecution } from './execution'
import { mapRequirementsAssessment } from './assessment'
import { formatTime } from '../../utils'
import type { DesignProject, ProjectExecution, RequirementsAssessment } from '../../types'

function isPending(execution: ProjectExecution): boolean {
  if (execution.error) return false
  return ['queued', 'running', 'waiting_for_approval', 'waiting_for_tool'].includes(
    execution.status,
  )
}

function statusBadge(execution: ProjectExecution, assessment?: RequirementsAssessment) {
  if (execution.error) {
    return { label: 'Attention', className: 'badge border-danger-500/25 bg-danger-500/10 text-danger-400' }
  }
  if (isPending(execution)) {
    return { label: 'Processing', className: 'badge border-electric-500/25 bg-electric-500/10 text-electric-400' }
  }
  if (execution.status === 'completed') {
    if (assessment?.sufficientlySpecified === false) {
      return { label: 'Clarification required', className: 'badge border-warn-400/25 bg-warn-400/10 text-warn-400' }
    }
    return { label: 'Completed', className: 'badge border-success-500/25 bg-success-500/10 text-success-400' }
  }
  if (execution.status === 'cancelled') {
    return { label: 'Cancelled', className: 'badge border-white/10 bg-white/[0.04] text-slate-300' }
  }
  return { label: 'Failed', className: 'badge border-danger-500/25 bg-danger-500/10 text-danger-400' }
}

function ListBlock({
  title,
  items,
  empty = 'None reported',
  tone = 'neutral',
}: {
  title: string
  items: string[]
  empty?: string
  tone?: 'neutral' | 'warning' | 'danger'
}) {
  const toneClass =
    tone === 'danger' ? 'text-danger-400' : tone === 'warning' ? 'text-warn-400' : 'text-slate-300'

  return (
    <div className="rounded-lg border border-white/[0.06] bg-white/[0.02] p-3">
      <p className="eyebrow mb-2">{title}</p>
      {items.length > 0 ? (
        <ul className="space-y-1.5">
          {items.map((item, index) => (
            <li key={`${item}-${index}`} className={`flex items-start gap-2 text-[11px] leading-relaxed ${toneClass}`}>
              <span className="mt-1 h-1 w-1 shrink-0 rounded-full bg-current opacity-70" />
              <span>{item}</span>
            </li>
          ))}
        </ul>
      ) : (
        <p className="text-[11px] text-slate-600">{empty}</p>
      )}
    </div>
  )
}

function AssessmentView({
  assessment,
  execution,
  project,
  answers,
  onAnswerChange,
}: {
  assessment: RequirementsAssessment
  execution: ProjectExecution
  project: DesignProject
  answers: Record<string, string>
  onAnswerChange: (question: string, value: string) => void
}) {
  const knowledgeTone =
    assessment.knowledgeRetrievalStatus === 'succeeded'
      ? 'pass'
      : assessment.knowledgeRetrievalStatus === 'failed'
        ? 'fail'
        : 'warning'

  return (
    <div className="space-y-4">
      {assessment.sufficientlySpecified === true && (
        <div className="rounded-lg border border-success-500/25 bg-success-500/[0.06] p-3">
          <CheckLine tone="pass">
            The Requirements Agent marked this brief as sufficiently specified for the next
            requirements-analysis step. This is not engineering validation.
          </CheckLine>
        </div>
      )}
      {assessment.sufficientlySpecified === false && (
        <div className="rounded-lg border border-warn-400/25 bg-warn-400/[0.06] p-3">
          <CheckLine tone="warning">
            The Requirements Agent requested clarification. Review the gaps below, refine the
            brief and submit a new execution.
          </CheckLine>
        </div>
      )}
      {assessment.degraded && (
        <div className="rounded-lg border border-warn-400/25 bg-warn-400/[0.06] p-3">
          <CheckLine tone="warning">
            The backend reported a degraded execution. Review the retrieval status and errors
            below before treating the assessment as complete.
          </CheckLine>
        </div>
      )}

      <div className="grid gap-3 sm:grid-cols-2">
        <div className="rounded-lg border border-white/[0.06] p-3">
          <InfoRow label="Component" value={project.requirements.componentType || project.componentType || 'Not reported'} />
          <InfoRow label="Design objective" value={assessment.designObjective ?? 'Not reported'} />
          <InfoRow
            label="Sufficiently specified"
            value={
              assessment.sufficientlySpecified === null
                ? 'Not reported'
                : assessment.sufficientlySpecified
                  ? 'Yes'
                  : 'No — clarification required'
            }
          />
          <InfoRow label="Readiness" value={assessment.readiness ?? 'Not reported'} />
          <InfoRow label="Completeness status" value={assessment.completenessStatus ?? 'Not reported'} />
          <InfoRow label="Agent status" value={assessment.agentStatus ?? 'Not reported'} />
        </div>
        <div className="rounded-lg border border-white/[0.06] p-3">
          <InfoRow label="Execution" value={<span className="font-mono text-[10px]">{execution.executionId}</span>} />
          <InfoRow label="Submitted" value={formatTime(execution.submittedAt)} />
          <InfoRow label="Last checked" value={execution.lastPolledAt ? formatTime(execution.lastPolledAt) : 'Not yet'} />
          <InfoRow
            label="Knowledge retrieval"
            value={assessment.knowledgeRetrievalStatus ?? 'Not reported'}
          />
          <InfoRow label="Evidence passages" value={assessment.evidence.length} />
        </div>
      </div>

      {assessment.reviewSummary && (
        <div className="rounded-lg border border-white/[0.06] bg-navy-950/50 p-3">
          <p className="eyebrow mb-2">Completeness summary</p>
          <p className="whitespace-pre-wrap text-xs leading-relaxed text-slate-300">
            {assessment.reviewSummary}
          </p>
        </div>
      )}

      <div className="grid gap-3 sm:grid-cols-2">
        <ListBlock title="Extracted requirements" items={assessment.explicitRequirements} />
        <ListBlock
          title="Critical missing information"
          items={assessment.criticalMissingInformation}
          empty="No critical gaps reported"
          tone="warning"
        />
        <ListBlock
          title="Optional missing information"
          items={assessment.optionalMissingInformation}
          empty="No optional gaps reported"
        />
        <ListBlock
          title="Inconsistencies"
          items={assessment.reviewInconsistencies}
          empty="No inconsistencies reported"
          tone="danger"
        />
        {assessment.reviewClarificationQuestions.length > 0 && (
          <div className="rounded-lg border border-warn-400/25 bg-warn-400/[0.06] p-3">
            <p className="eyebrow mb-2">Clarification questions</p>
            <p className="mt-1 mb-3 text-[11px] text-slate-500">
              Answer each question below, then retry the Requirements Agent from this page.
            </p>
            <div className="space-y-3">
              {assessment.reviewClarificationQuestions.map((question, index) => (
                <div key={index} className="space-y-1">
                  <p className="text-[11px] text-slate-400">{question}</p>
                  <textarea
                    value={answers[question] ?? ''}
                    onChange={(event) => onAnswerChange(question, event.target.value)}
                    rows={2}
                    className="field resize-none text-xs"
                    placeholder="Your answer…"
                  />
                </div>
              ))}
            </div>
          </div>
        )}
        <ListBlock title="Assumptions" items={assessment.assumptions} />
        <ListBlock title="Constraints and limitations" items={assessment.constraintsAndLimitations} />
        <ListBlock title="Available specifications" items={assessment.availableSpecifications} />
        <ListBlock title="Ambiguities" items={assessment.ambiguities} empty="No ambiguities reported" />
        <ListBlock title="Combined missing information" items={assessment.missingInformation} />
      </div>

      {assessment.numericalParameters.length > 0 && (
        <div className="rounded-lg border border-white/[0.06] p-3">
          <p className="eyebrow mb-2">Numerical parameters extracted from the brief</p>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-[11px]">
              <thead className="text-slate-500">
                <tr>
                  <th className="pb-1 pr-3 font-medium">Parameter</th>
                  <th className="pb-1 pr-3 font-medium">Value</th>
                  <th className="pb-1 pr-3 font-medium">Unit</th>
                  <th className="pb-1 font-medium">Source</th>
                </tr>
              </thead>
              <tbody className="text-slate-300">
                {assessment.numericalParameters.map((parameter, index) => (
                  <tr key={`${parameter.name}-${index}`} className="border-t border-white/[0.05]">
                    <td className="py-1.5 pr-3">{parameter.name}</td>
                    <td className="py-1.5 pr-3 font-mono">{parameter.value}</td>
                    <td className="py-1.5 pr-3 font-mono text-slate-500">{parameter.unit ?? '—'}</td>
                    <td className="py-1.5 text-slate-500">{parameter.sourceText ?? 'Not reported'}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      <div className="rounded-lg border border-white/[0.06] p-3">
        <div className="mb-2 flex items-center justify-between gap-2">
          <p className="eyebrow">Knowledge retrieval</p>
          <CheckLine tone={knowledgeTone}>
            {assessment.knowledgeRetrievalStatus ?? 'Not reported'}
          </CheckLine>
        </div>
        {assessment.evidence.length > 0 ? (
          <div className="space-y-2">
            {assessment.evidence.map((evidence, index) => (
              <div key={`${evidence.citationId ?? evidence.filename ?? 'evidence'}-${index}`} className="rounded border border-white/[0.05] bg-navy-950/40 p-2">
                <p className="flex items-center gap-1.5 text-[10px] font-medium text-slate-400">
                  <BookOpen className="h-3 w-3" />
                  {evidence.filename ?? 'Retrieved evidence'}
                  {evidence.pages.length > 0 && (
                    <span className="font-mono text-slate-600">
                      p. {evidence.pages.join('–')}
                    </span>
                  )}
                  {evidence.citationId && (
                    <span className="ml-auto font-mono text-slate-600">{evidence.citationId}</span>
                  )}
                </p>
                {evidence.excerpt && (
                  <p className="mt-1 text-[11px] leading-relaxed text-slate-500">{evidence.excerpt}</p>
                )}
              </div>
            ))}
          </div>
        ) : (
          <p className="flex items-center gap-2 text-[11px] text-slate-600">
            <FileSearch className="h-3.5 w-3.5" />
            No evidence passages were returned.
          </p>
        )}
      </div>

      {(assessment.limitations.length > 0 || assessment.recommendedNextAction || assessment.analysisScope) && (
        <div className="rounded-lg border border-white/[0.06] p-3">
          <p className="eyebrow mb-2">Scope and limitations</p>
          {assessment.analysisScope && (
            <p className="text-[11px] leading-relaxed text-slate-400">{assessment.analysisScope}</p>
          )}
          <div className="mt-2 space-y-1.5">
            {assessment.limitations.map((limitation) => (
              <p key={limitation} className="text-[11px] text-slate-500">• {limitation}</p>
            ))}
          </div>
          {assessment.recommendedNextAction && (
            <p className="mt-2 text-[11px] text-electric-400">
              Recommended next action: {assessment.recommendedNextAction}
            </p>
          )}
        </div>
      )}

      {assessment.errors.length > 0 && (
        <div className="rounded-lg border border-danger-500/20 bg-danger-500/[0.05] p-3">
          <p className="eyebrow mb-2 text-danger-400">Reported errors</p>
          <div className="space-y-1.5">
            {assessment.errors.map((error) => (
              <p key={error} className="text-[11px] text-danger-400">{error}</p>
            ))}
          </div>
        </div>
      )}
    </div>
  )
}

export function RequirementsExecutionPanel({
  project,
  onRefine,
  onRetry,
}: {
  project: DesignProject
  onRefine: () => void
  onRetry?: (answers: Record<string, string>) => void
}) {
  const execution = latestExecution(project)
  if (!execution) {
    return (
      <Panel title="Requirements Agent" subtitle="Orchestration execution feedback">
        <p className="text-xs text-slate-500">
          No requirements execution has been submitted for this project yet.
        </p>
      </Panel>
    )
  }

  const assessment = execution.finalResult
    ? mapRequirementsAssessment(execution.finalResult, {
        executionId: execution.executionId,
        status: execution.status,
        retrievedAt: execution.lastPolledAt,
      })
    : undefined
  const badge = statusBadge(execution, assessment)
  const pending = isPending(execution)
  const terminal = !pending

  const [clarificationAnswers, setClarificationAnswers] = useState<Record<string, string>>({})

  const handleAnswerChange = (question: string, value: string) => {
    setClarificationAnswers((current) => ({ ...current, [question]: value }))
  }

  const handleRetry = () => {
    onRetry?.(clarificationAnswers)
  }

  return (
    <div className="space-y-4">
      <Panel
        title="Requirements Agent"
        subtitle="Actual orchestration execution and completeness assessment"
        actions={
          <span className={badge.className}>
            {pending ? <Loader2 className="h-3 w-3 animate-spin" /> : <Clock3 className="h-3 w-3" />}
            {badge.label}
          </span>
        }
      >
        <div className="space-y-4">
          <div className="grid gap-2 sm:grid-cols-3">
            <InfoRow label="Execution ID" value={<span className="font-mono text-[10px]">{execution.executionId}</span>} />
            <InfoRow label="Submitted" value={formatTime(execution.submittedAt)} />
            <InfoRow label="Last checked" value={execution.lastPolledAt ? formatTime(execution.lastPolledAt) : 'Waiting'} />
          </div>

          {pending && (
            <div className="rounded-lg border border-electric-500/20 bg-electric-500/[0.05] p-4">
              <div className="flex items-start gap-3">
                <Loader2 className="mt-0.5 h-4 w-4 animate-spin text-electric-400" />
                <div>
                  <p className="text-xs font-medium text-slate-200">
                    The Requirements Agent is processing this brief.
                  </p>
                  <p className="mt-1 text-[11px] leading-relaxed text-slate-500">
                    Backend status: <span className="font-mono">{execution.status}</span>. The
                    frontend polls every few seconds. Progress is saved in this project, so
                    polling resumes if you leave and return.
                  </p>
                </div>
              </div>
            </div>
          )}

          {execution.error && (
            <div className="rounded-lg border border-danger-500/25 bg-danger-500/[0.06] p-3">
              <CheckLine tone="fail">{execution.error}</CheckLine>
              {execution.traceNodes && execution.traceNodes.length > 0 && (
                <p className="mt-2 font-mono text-[10px] text-slate-500">
                  Trace nodes: {execution.traceNodes.join(' → ')}
                </p>
              )}
              <p className="mt-2 text-[11px] text-slate-500">
                No simulated result was substituted. Refine the brief or resubmit to create a new
                execution.
              </p>
            </div>
          )}

          {execution.resultWarning && (
            <div className="rounded-lg border border-warn-400/20 bg-warn-400/[0.05] p-3">
              <CheckLine tone="warning">{execution.resultWarning}</CheckLine>
            </div>
          )}

          {assessment && (
            <AssessmentView
              assessment={assessment}
              execution={execution}
              project={project}
              answers={clarificationAnswers}
              onAnswerChange={handleAnswerChange}
            />
          )}

          {!assessment && !execution.error && execution.status === 'completed' && (
            <div className="rounded-lg border border-warn-400/20 bg-warn-400/[0.05] p-3">
              <CheckLine tone="warning">
                The execution completed but returned no requirements report. No fields were
                inferred.
              </CheckLine>
            </div>
          )}

          {!assessment && !execution.error && pending && (
            <p className="text-[11px] text-slate-600">
              Waiting for the backend to return the extraction and completeness review.
            </p>
          )}

          {terminal && (
            <div className="flex flex-wrap gap-2 border-t border-white/[0.06] pt-3">
              {onRetry ? (
                assessment?.sufficientlySpecified === false ? (
                  <button onClick={handleRetry} className="btn-solid btn-sm">
                    <RefreshCw className="h-3.5 w-3.5" />
                    Retry with answers
                  </button>
                ) : execution.error ? (
                  <button onClick={handleRetry} className="btn-solid btn-sm">
                    <RefreshCw className="h-3.5 w-3.5" />
                    Retry submission
                  </button>
                ) : null
              ) : null}
              <button onClick={onRefine} className="btn-ghost btn-sm">
                <RefreshCw className="h-3.5 w-3.5" />
                Refine requirements
              </button>
            </div>
          )}
        </div>
      </Panel>

      {!pending && !execution.error && execution.status === 'failed' && (
        <Panel title="Execution failed" subtitle="No engineering results were produced">
          <CheckLine tone="fail">
            The backend reported a failed execution. Review the error details above and resubmit
            after correcting the requirements.
          </CheckLine>
        </Panel>
      )}

      {!pending && execution.status === 'cancelled' && (
        <Panel title="Execution cancelled" subtitle="The requirements run did not complete">
          <div className="flex items-center gap-2 text-xs text-slate-400">
            <XCircle className="h-4 w-4 text-slate-500" />
            This execution was cancelled. Refine the brief and submit again.
          </div>
        </Panel>
      )}

      {!pending && !execution.error && execution.status === 'completed' && !assessment && (
        <div className="flex items-center gap-2 text-[11px] text-slate-600">
          <AlertTriangle className="h-3.5 w-3.5" />
          The backend did not return a report for this execution.
        </div>
      )}

      {!pending && assessment?.sufficientlySpecified === true && (
        <div className="flex items-center gap-2 text-[11px] text-success-400">
          <CheckCircle2 className="h-3.5 w-3.5" />
          Requirements feedback is available. Later engineering stages are not connected in this
          phase.
        </div>
      )}
    </div>
  )
}
