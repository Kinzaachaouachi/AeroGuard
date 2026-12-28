import {
  useCallback,
  useEffect,
  useRef,
  useState,
  type ChangeEvent,
  type FormEvent,
} from 'react'
import {
  AlertTriangle,
  ArrowRight,
  Bot,
  CheckCircle2,
  Clock3,
  Eye,
  EyeOff,
  FileText,
  ImagePlus,
  Loader2,
  RefreshCw,
  Send,
  ShieldCheck,
  Sparkles,
  Trash2,
  UploadCloud,
  XCircle,
} from 'lucide-react'
import { useNavigate } from 'react-router-dom'
import { useApp } from '../app/store'
import type { ApiMode } from '../config/env'
import { CheckLine, PageHeader, Panel, ProgressBar } from '../components/ui'
import { attachExecution, confirmRequirements, RequirementsSubmissionError, canSubmitRequirements } from '../features/requirements/execution'
import {
  REQUIREMENT_FIELD_GROUPS,
  REQUIREMENT_FIELD_LABELS,
  REQUIREMENT_FIELD_UNITS,
  REQUIREMENT_PROVENANCE_LABELS,
  REQUIREMENT_VALIDATION_LABELS,
  RequirementsApprovalError,
  applyRequirementsState,
  approveRequirementsVersion,
  buildRequirementsChatRequest,
  buildRequirementsValidateRequest,
  canApproveRequirements,
  designModeOf,
  getRequirementFieldValue,
  invalidateRequirementsApproval,
  isApprovalCurrent,
  isNumericRequirementField,
  linkApprovalExecution,
  requirementConflictsForField,
  requirementFieldState,
  requirementIssuesForField,
  shortSpecHash,
  updateConversationMessage,
  updateDesignMode,
  updateProjectRequirementsField,
} from '../features/requirements/conversation'
import { COMPONENT_TYPES, MATERIAL_OPTIONS, completeness, emptyRequirements } from '../features/requirements/requirements'
import { importedDraftRequirements, importedProjectSummary, parseRequirementsJson } from '../features/requirements/requirementsJson'
import { RequirementsExecutionPanel } from '../features/requirements/RequirementsExecutionPanel'
import { useRequirementsExecution } from '../hooks/useRequirementsExecution'
import { orchestrationApi, OrchestrationApiError } from '../services/orchestrationApi'
import type {
  ConversationMessage,
  DesignMode,
  DesignProject,
  DesignRequirements,
  ReferenceImage,
  RequirementFieldKey,
  RequirementFieldProvenance,
  RequirementFieldState,
  RequirementFieldValidation,
  RequirementsStateResponse,
} from '../types'
import { cn, formatTime, makeId } from '../utils'

const CHAT_TIMEOUT_MS = 90_000
const VALIDATION_DEBOUNCE_MS = 450

type ValidationUiState = 'idle' | 'validating' | 'error'

function asRecord(value: unknown): Record<string, unknown> {
  return value && typeof value === 'object' && !Array.isArray(value)
    ? (value as Record<string, unknown>)
    : {}
}

/**
 * Extract a user-safe backend error message. Structured LLM/validation errors
 * carry `detail.safe_description`; FastAPI 422 payloads are summarized too.
 */
export function describeRequirementsError(error: unknown): string {
  if (error instanceof RequirementsSubmissionError) {
    return error.issues.map((issue) => issue.message).join(' ')
  }
  if (error instanceof RequirementsApprovalError) return error.message
  if (error instanceof OrchestrationApiError) {
    const body = asRecord(error.body)
    const detail = body.detail ?? body
    if (typeof detail === 'string' && detail.trim()) return detail
    const detailRecord = asRecord(detail)
    if (typeof detailRecord.safe_description === 'string' && detailRecord.safe_description.trim()) {
      const unresolved = Array.isArray(detailRecord.unresolved_issues)
        ? detailRecord.unresolved_issues.filter((item): item is string => typeof item === 'string')
        : []
      return unresolved.length > 0
        ? `${detailRecord.safe_description} ${unresolved.join(' ')}`
        : detailRecord.safe_description
    }
    if (typeof detailRecord.message === 'string' && detailRecord.message.trim()) {
      return detailRecord.message
    }
    if (Array.isArray(detail)) {
      const messages = detail
        .map((item) => {
          const record = asRecord(item)
          const msg = record.msg
          const loc = Array.isArray(record.loc) ? record.loc.join('.') : ''
          return typeof msg === 'string' ? `${loc ? `${loc}: ` : ''}${msg}` : ''
        })
        .filter(Boolean)
      if (messages.length > 0) return messages.join(' ')
    }
    if (error.code === 'timeout') {
      return 'The Requirements service timed out. Check that the backend and configured LLM are running, then retry.'
    }
    if (error.code === 'network') {
      return 'Could not reach the Requirements service. Check the backend connection, then retry.'
    }
    if (error.code === 'invalid_response') {
      return 'The Requirements service returned an unreadable response. No changes were applied.'
    }
    return `The Requirements service rejected the request (HTTP ${error.status}). No changes were applied unless confirmed by the backend.`
  }
  if (error instanceof Error && error.message.trim()) return error.message
  return 'The request failed. No changes were applied.'
}

function backendErrorCode(error: unknown): string | null {
  if (!(error instanceof OrchestrationApiError)) return null
  const body = asRecord(error.body)
  const detail = asRecord(body.detail ?? body)
  return typeof detail.error_code === 'string' ? detail.error_code : null
}

function provenanceBadgeClass(provenance: RequirementFieldProvenance): string {
  switch (provenance) {
    case 'user_provided':
      return 'border-electric-500/30 bg-electric-500/10 text-electric-400'
    case 'ai_proposed':
      return 'border-cyanx-500/30 bg-cyanx-500/10 text-cyanx-400'
    case 'assumed':
      return 'border-warn-400/30 bg-warn-400/10 text-warn-400'
    case 'derived':
      return 'border-white/15 bg-white/[0.06] text-slate-300'
    default:
      return 'border-white/[0.08] bg-transparent text-slate-500'
  }
}

function validationBadgeClass(validation: RequirementFieldValidation): string {
  switch (validation) {
    case 'validated':
      return 'border-success-500/30 bg-success-500/10 text-success-400'
    case 'invalid':
      return 'border-danger-500/30 bg-danger-500/10 text-danger-400'
    default:
      return 'border-white/[0.08] bg-transparent text-slate-500'
  }
}

export default function NewDesign() {
  const navigate = useNavigate()
  const {
    projects,
    activeProjectId,
    getProject,
    createProject,
    updateProject,
    setActiveProject,
    showToast,
  } = useApp()
  const initialized = useRef(false)
  const submittingRef = useRef(false)
  const chatBusyRef = useRef(false)
  const projectRef = useRef<DesignProject | undefined>(undefined)
  const validationTimer = useRef<number | null>(null)
  const validationToken = useRef(0)
  const pendingAutoValidateId = useRef<string | null>(null)
  const importInput = useRef<HTMLInputElement>(null)
  const scrollRef = useRef<HTMLDivElement>(null)
  const composerRef = useRef<HTMLTextAreaElement>(null)
  const specPanelRef = useRef<HTMLDivElement>(null)
  const revealSpecRef = useRef(false)

  const [input, setInput] = useState('')
  const [chatBusy, setChatBusy] = useState(false)
  const [chatError, setChatError] = useState<string | null>(null)
  const [validationState, setValidationState] = useState<ValidationUiState>('idle')
  const [validationError, setValidationError] = useState<string | null>(null)
  const [confirmedSpecHash, setConfirmedSpecHash] = useState<string | null>(null)
  const [launching, setLaunching] = useState(false)
  const [submissionErrors, setSubmissionErrors] = useState<string[]>([])
  const [submissionNotice, setSubmissionNotice] = useState<string | null>(null)
  const [specCollapsed, setSpecCollapsed] = useState(false)
  const [importedRequest, setImportedRequest] = useState<ReturnType<typeof parseRequirementsJson> | null>(null)
  const [importError, setImportError] = useState<string | null>(null)
  const mode: ApiMode = 'live'

  // The specification panel is rendered full-width inside the page flow; when
  // it is shown again from the header toggle, bring it into view so the toggle
  // has visible feedback even if the user is scrolled to the top of the page.
  useEffect(() => {
    if (specCollapsed || !revealSpecRef.current) return
    revealSpecRef.current = false
    specPanelRef.current?.scrollIntoView?.({ behavior: 'smooth', block: 'nearest' })
  }, [specCollapsed])

  useEffect(() => {
    if (initialized.current) return
    initialized.current = true
    const active = projects.find((project) => project.id === activeProjectId && project.stage === 'requirements')
    if (!active) {
      const latestDraft = projects
        .filter((project) => project.stage === 'requirements')
        .sort((a, b) => +new Date(b.updatedAt) - +new Date(a.updatedAt))[0]
      if (latestDraft) {
        setActiveProject(latestDraft.id)
        navigate('/design', { replace: true })
        return
      }
      createProject()
      navigate('/design', { replace: true })
    }
  }, [activeProjectId, createProject, navigate, projects, setActiveProject])

  const project = getProject(activeProjectId ?? undefined)
  const requirements = project?.requirements ?? emptyRequirements()
  projectRef.current = project
  const projectId = project?.id

  useRequirementsExecution(project, mode)

  const cancelPendingValidation = useCallback(() => {
    if (validationTimer.current !== null) {
      window.clearTimeout(validationTimer.current)
      validationTimer.current = null
    }
    validationToken.current += 1
  }, [])

  useEffect(() => {
    cancelPendingValidation()
    setInput('')
    setChatError(null)
    setValidationState('idle')
    setValidationError(null)
    setConfirmedSpecHash(null)
    setSubmissionErrors([])
    setSubmissionNotice(null)
    setImportedRequest(null)
    setImportError(null)
    return cancelPendingValidation
  }, [projectId, cancelPendingValidation])

  // An assistant turn that was in flight when the page was refreshed cannot
  // complete. Surface it as failed with an explicit retry instead of leaving a
  // permanent spinner or pretending the assistant replied.
  useEffect(() => {
    if (!projectId) return
    const live = projectRef.current
    if (!live || live.id !== projectId || chatBusyRef.current) return
    const last = live.conversation[live.conversation.length - 1]
    if (!last || last.role !== 'user' || last.status !== 'sending') return
    const message =
      'The previous assistant reply was interrupted before completion. Retry this message; the interrupted turn made no confirmed changes.'
    updateProject(projectId, (current) => {
      const latest = current.conversation[current.conversation.length - 1]
      if (!latest || latest.role !== 'user' || latest.status !== 'sending') {
        return current
      }
      return {
        ...current,
        conversation: updateConversationMessage(current.conversation, latest.id, {
          status: 'failed',
        }),
        requirements: { ...current.requirements, lastAssistantError: message },
      }
    })
    setChatError((current) => current ?? message)
  }, [projectId, project?.conversation, updateProject])

  useEffect(() => {
    const element = scrollRef.current
    if (element && typeof element.scrollTo === 'function') {
      element.scrollTo({ top: element.scrollHeight, behavior: 'smooth' })
    }
  }, [project?.conversation.length, chatBusy])

  const runValidation = useCallback(
    async (target: DesignProject, token: number) => {
      setValidationState('validating')
      setValidationError(null)
      try {
        const response = await orchestrationApi.validateRequirements(
          buildRequirementsValidateRequest(target),
        )
        if (token !== validationToken.current) return
        updateProject(target.id, (current) => applyRequirementsState(current, response))
        setValidationState('idle')
      } catch (error) {
        if (token !== validationToken.current) return
        setValidationState('error')
        setValidationError(describeRequirementsError(error))
      }
    },
    [updateProject],
  )

  useEffect(() => {
    if (!projectId || pendingAutoValidateId.current !== projectId) return
    pendingAutoValidateId.current = null
    const target = projectRef.current
    if (!target || target.id !== projectId) return
    validationToken.current += 1
    void runValidation(target, validationToken.current)
  }, [projectId, runValidation])

  const queueValidation = useCallback(
    (delay = VALIDATION_DEBOUNCE_MS) => {
      if (validationTimer.current !== null) {
        window.clearTimeout(validationTimer.current)
      }
      validationToken.current += 1
      const token = validationToken.current
      setValidationState('validating')
      setValidationError(null)
      validationTimer.current = window.setTimeout(() => {
        validationTimer.current = null
        const target = projectRef.current
        if (!target) return
        void runValidation(target, token)
      }, delay)
    },
    [runValidation],
  )

  const runChatTurn = useCallback(
    async (targetProject: DesignProject, messageId: string) => {
      chatBusyRef.current = true
      setChatBusy(true)
      setChatError(null)
      setSubmissionErrors([])
      setSubmissionNotice(null)
      updateProject(targetProject.id, (current) => ({
        ...current,
        requirements: { ...current.requirements, lastAssistantError: null },
      }))

      try {
        const response: RequirementsStateResponse = await orchestrationApi.requirementsChat(
          buildRequirementsChatRequest(targetProject, targetProject.conversation),
          { timeoutMs: CHAT_TIMEOUT_MS },
        )
        const assistantContent = (response.assistant_message ?? '').trim()
        const changedFields = response.applied_updates.map((update) => update.field)
        updateProject(targetProject.id, (current) => {
          const applied = applyRequirementsState(current, response)
          const conversation = applied.conversation.map((message) =>
            message.id === messageId ? { ...message, status: 'sent' as const } : message,
          )
          if (!assistantContent) return { ...applied, conversation }
          const assistantMessage: ConversationMessage = {
            id: makeId('msg'),
            role: 'assistant',
            content: assistantContent,
            timestamp: new Date().toISOString(),
            providerProvenance: response.provider_provenance ?? null,
            specHash: response.spec_hash,
            clarificationQuestions: response.clarification_questions,
            changedFields,
          }
          return { ...applied, conversation: [...conversation, assistantMessage] }
        })
        setValidationState('idle')
        setValidationError(null)
      } catch (error) {
        const message = describeRequirementsError(error)
        setChatError(message)
        updateProject(targetProject.id, (current) => ({
          ...current,
          conversation: updateConversationMessage(current.conversation, messageId, {
            status: 'failed',
          }),
          requirements: { ...current.requirements, lastAssistantError: message },
        }))
        showToast('Assistant request failed', message, 'warning')
      } finally {
        chatBusyRef.current = false
        setChatBusy(false)
      }
    },
    [showToast, updateProject],
  )

  if (!project) return null

  const currentMode = designModeOf(requirements)
  const percent = completeness(requirements)
  const approvalCurrent = isApprovalCurrent(requirements)
  const approvalCheck = canApproveRequirements(requirements)
  const submitCheck = canSubmitRequirements(project)
  const confirmedForCurrent =
    approvalCurrent ||
    (Boolean(requirements.specHash) && confirmedSpecHash === requirements.specHash)
  const launchingBlocked = launching || chatBusy
  const launchAllowed =
    approvalCheck.allowed &&
    submitCheck.allowed &&
    confirmedForCurrent &&
    validationState !== 'validating' &&
    !launchingBlocked
  const approvalSummary = requirements.approvalSummary
  const assistantError = chatError ?? requirements.lastAssistantError ?? null
  const lastMessage = project.conversation[project.conversation.length - 1]
  const canRetry =
    Boolean(lastMessage && lastMessage.role === 'user' && lastMessage.status === 'failed') &&
    !launchingBlocked

  const onModeChange = (nextMode: DesignMode) => {
    if (currentMode === nextMode || launchingBlocked) return
    setConfirmedSpecHash(null)
    setSubmissionErrors([])
    setSubmissionNotice(null)
    updateProject(project.id, (current) => ({
      ...current,
      requirements: updateDesignMode(current.requirements, nextMode),
    }))
    queueValidation()
  }

  const onFieldChange = (key: RequirementFieldKey, rawValue: string | number) => {
    if (launchingBlocked) return
    setConfirmedSpecHash(null)
    setSubmissionErrors([])
    setSubmissionNotice(null)
    updateProject(project.id, (current) =>
      updateProjectRequirementsField(current, key, rawValue),
    )
    queueValidation()
  }

  const onValidateNow = () => {
    if (launchingBlocked) return
    if (validationTimer.current !== null) {
      window.clearTimeout(validationTimer.current)
      validationTimer.current = null
    }
    validationToken.current += 1
    const token = validationToken.current
    void runValidation(project, token)
  }

  const sendMessage = (text: string) => {
    const value = text.trim()
    if (!value || chatBusyRef.current || launching || !project) return
    cancelPendingValidation()
    setValidationState('idle')
    setValidationError(null)
    setConfirmedSpecHash(null)
    setChatError(null)
    const userMessage: ConversationMessage = {
      id: makeId('msg'),
      role: 'user',
      content: value,
      timestamp: new Date().toISOString(),
      status: 'sending',
    }
    const nextProject: DesignProject = {
      ...project,
      conversation: [...project.conversation, userMessage],
    }
    updateProject(project.id, (current) => ({
      ...current,
      conversation: [...current.conversation, userMessage],
    }))
    setInput('')
    void runChatTurn(nextProject, userMessage.id)
  }

  const retryLastMessage = () => {
    if (!project || chatBusyRef.current || launching || !lastMessage) return
    if (lastMessage.role !== 'user' || lastMessage.id === undefined) return
    cancelPendingValidation()
    setValidationState('idle')
    setValidationError(null)
    setConfirmedSpecHash(null)
    setChatError(null)
    const conversation = updateConversationMessage(project.conversation, lastMessage.id, {
      status: 'sending',
      timestamp: new Date().toISOString(),
    })
    const nextProject: DesignProject = { ...project, conversation }
    updateProject(project.id, (current) => ({
      ...current,
      conversation: updateConversationMessage(current.conversation, lastMessage.id, {
        status: 'sending',
        timestamp: new Date().toISOString(),
      }),
      requirements: { ...current.requirements, lastAssistantError: null },
    }))
    setChatError(null)
    void runChatTurn(nextProject, lastMessage.id)
  }

  const onSubmitMessage = (event: FormEvent) => {
    event.preventDefault()
    sendMessage(input)
  }

  const onConfirmToggle = (checked: boolean) => {
    if (approvalCurrent) return
    setConfirmedSpecHash(checked ? requirements.specHash ?? null : null)
  }

  const onApproveAndLaunch = async () => {
    if (submittingRef.current || !project) return
    const currentProject = projectRef.current ?? project
    if (chatBusyRef.current || validationState === 'validating') return
    if (!isApprovalCurrent(currentProject.requirements) && confirmedSpecHash !== currentProject.requirements.specHash) {
      return
    }
    const readyCheck = canApproveRequirements(currentProject.requirements)
    if (!readyCheck.allowed) {
      setSubmissionErrors([readyCheck.reason ?? 'The requirements are not ready for approval.'])
      return
    }
    const submitCheckNow = canSubmitRequirements(currentProject)
    if (!submitCheckNow.allowed) {
      setSubmissionErrors([submitCheckNow.reason ?? 'An execution is already in progress.'])
      return
    }

    submittingRef.current = true
    setLaunching(true)
    setSubmissionErrors([])
    setSubmissionNotice(null)
    try {
      let projectForSubmit = currentProject
      if (!isApprovalCurrent(projectForSubmit.requirements)) {
        const approved = approveRequirementsVersion(projectForSubmit, new Date())
        projectForSubmit = approved
        updateProject(projectForSubmit.id, (current) => ({
          ...current,
          requirements: approved.requirements,
        }))
      }
      const result = await confirmRequirements(projectForSubmit, mode, {
        api: orchestrationApi,
      })
      const confirmedAt = new Date().toISOString()
      updateProject(projectForSubmit.id, (current) => {
        const withExecution = attachExecution(
          {
            ...current,
            name:
              current.name.trim() ||
              `${current.requirements.componentType || 'Aircraft'} design`,
            componentType:
              current.requirements.componentType || 'Aircraft component',
            requirements: {
              ...current.requirements,
              confirmedAt,
            },
            stage: 'workflow',
            status: 'Optimizing',
          },
          result.execution,
        )
        return linkApprovalExecution(withExecution, result.execution.executionId)
      })
      setSubmissionNotice(
        `Approved version submitted as execution ${result.execution.executionId}. Opening the live workflow…`,
      )
      showToast(
        'Approval recorded — workflow launched',
        `Execution ${result.execution.executionId} was submitted to the orchestration backend.`,
        'success',
      )
      setActiveProject(projectForSubmit.id)
      navigate(`/workflow/${projectForSubmit.id}`)
    } catch (error) {
      if (error instanceof RequirementsSubmissionError) {
        setSubmissionErrors(error.issues.map((issue) => issue.message))
      } else {
        const message = describeRequirementsError(error)
        setSubmissionErrors([message])
        showToast('Workflow launch failed', message, 'warning')
        // If the backend rejected the approval version or snapshot, the local
        // approval is stale. Drop it and immediately re-validate so the UI
        // cannot keep presenting a rejected version as approved.
        const rejection = backendErrorCode(error)
        if (
          error instanceof OrchestrationApiError &&
          error.status === 409 &&
          (rejection === 'approval_version_mismatch' ||
            rejection === 'approval_snapshot_invalid' ||
            rejection === 'requirements_not_ready')
        ) {
          cancelPendingValidation()
          setConfirmedSpecHash(null)
          const invalidatedProject: DesignProject = {
            ...currentProject,
            requirements: invalidateRequirementsApproval(currentProject.requirements, {
              clearSpecHash: true,
            }),
          }
          updateProject(currentProject.id, (current) => ({
            ...current,
            requirements: invalidateRequirementsApproval(current.requirements, {
              clearSpecHash: true,
            }),
          }))
          projectRef.current = invalidatedProject
          validationToken.current += 1
          const token = validationToken.current
          setValidationState('validating')
          setValidationError(null)
          void runValidation(invalidatedProject, token)
        }
      }
    } finally {
      submittingRef.current = false
      setLaunching(false)
    }
  }

  const onRequirementsFile = async (event: ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0]
    event.target.value = ''
    setImportedRequest(null)
    setImportError(null)
    if (!file) return
    try {
      const request = parseRequirementsJson(await file.text())
      setImportedRequest(request)
      showToast(
        'Requirements JSON loaded',
        `${file.name} can be loaded as a draft for review and explicit approval.`,
        'success',
      )
    } catch (error) {
      setImportError(
        error instanceof Error ? error.message : 'Could not read the requirements file.',
      )
    }
  }

  const loadImportedDraft = () => {
    if (!importedRequest) return
    const summary = importedProjectSummary(importedRequest)
    const imported = importedDraftRequirements(importedRequest)
    const draft = createProject()
    const draftProject: DesignProject = {
      ...draft,
      name: imported.name || summary.name,
      componentType: imported.requirements.componentType,
      stage: 'requirements',
      status: 'Requirements',
      requirements: imported.requirements,
      conversation: [],
      executions: [],
      activeExecutionId: undefined,
      agents: draft.agents.map((agent) => ({
        ...agent,
        status: 'pending',
        activity: 'Queued',
        findings: [],
        output: undefined,
      })),
      events: [],
      workflowStep: 0,
      results: undefined,
      model: undefined,
    }
    updateProject(draft.id, draftProject)
    setActiveProject(draft.id)
    setImportedRequest(null)
    setImportError(null)
    setConfirmedSpecHash(null)
    showToast(
      'Imported as an unapproved draft',
      'Review the fields, wait for validation, then explicitly approve this exact version before launching.',
      'success',
    )
    cancelPendingValidation()
    pendingAutoValidateId.current = draft.id
  }

  return (
    <div className="animate-fade-in">
      <PageHeader
        eyebrow="Design creation"
        title="New Design"
        description="Describe the component in conversation while an AI assistant builds a validated, provenance-tagged engineering requirements specification. You approve the exact version before anything launches."
        actions={
          <div className="flex flex-wrap items-end gap-2">
            <label className="block">
              <span className="field-label">Project name</span>
              <input
                className="field w-56"
                value={project.name}
                placeholder="e.g. Wing Rib — Section A12"
                disabled={launching}
                onChange={(event) => updateProject(project.id, { name: event.target.value })}
              />
            </label>
            <input
              ref={importInput}
              className="hidden"
              type="file"
              accept="application/json,.json"
              onChange={(event) => void onRequirementsFile(event)}
            />
            <button
              className="btn-ghost h-[34px]"
              onClick={() => importInput.current?.click()}
              disabled={launchingBlocked}
            >
              <UploadCloud className="h-4 w-4" />
              Import requirements.json
            </button>
            <button
              className="btn-ghost h-[34px]"
              onClick={() => {
                revealSpecRef.current = specCollapsed
                setSpecCollapsed((value) => !value)
              }}
              aria-expanded={!specCollapsed}
              aria-controls="requirements-spec-panel"
            >
              {specCollapsed ? <Eye className="h-4 w-4" /> : <EyeOff className="h-4 w-4" />}
              {specCollapsed ? 'Show specification' : 'Hide specification'}
            </button>
          </div>
        }
      />

      {(importError || importedRequest) && (
        <Panel
          className="mb-4"
          title="Imported requirements (draft)"
          subtitle="Imported files never bypass validation or explicit approval"
          bodyClassName="space-y-3 p-3"
        >
          {importError && (
            <p role="alert" className="text-xs text-danger-400">
              {importError}
            </p>
          )}
          {importedRequest && (
            <>
              <p className="text-xs text-slate-300">
                {importedProjectSummary(importedRequest).name} · {importedRequest.user_request}
              </p>
              <p className="text-[11px] leading-relaxed text-slate-500">
                This creates a new draft project populated from the file. Any imported approval is
                ignored: review, wait for backend validation, and explicitly approve the exact
                specification version before launching the workflow.
              </p>
              <button className="btn-solid" onClick={loadImportedDraft} disabled={launchingBlocked}>
                <FileText className="h-4 w-4" />
                Load as unapproved draft
              </button>
            </>
          )}
        </Panel>
      )}

      <div className="mb-4 space-y-3">
        <ModeSelector
          mode={currentMode}
          disabled={launchingBlocked}
          onChange={onModeChange}
        />
        <div className="flex flex-wrap items-center gap-3 rounded-lg border border-white/[0.06] bg-navy-950/50 px-3 py-2">
          <div className="flex items-center gap-2">
            <span className="text-[11px] text-slate-500">Specification completeness</span>
            <ProgressBar
              value={percent}
              tone={approvalSummary?.unresolved_issues.length ? 'blue' : 'green'}
              className="w-28"
            />
            <span className="font-mono text-[11px] text-slate-400">{percent}%</span>
          </div>
          <div className="ml-auto flex flex-wrap items-center gap-2 text-[11px]">
            {requirements.specHash ? (
              <span className="badge border-success-500/25 bg-success-500/10 text-success-400">
                <CheckCircle2 className="h-3 w-3" />
                Validated v{shortSpecHash(requirements.specHash)}
              </span>
            ) : validationState === 'validating' ? (
              <span className="badge border-electric-500/25 bg-electric-500/10 text-electric-400">
                <Loader2 className="h-3 w-3 animate-spin" />
                Validating…
              </span>
            ) : (
              <span className="badge-neutral">Not yet validated</span>
            )}
            {approvalCurrent ? (
              <span className="badge border-success-500/25 bg-success-500/10 text-success-400">
                <ShieldCheck className="h-3 w-3" />
                Exact version approved
              </span>
            ) : requirements.approvals && requirements.approvals.length > 0 ? (
              <span className="badge border-warn-400/25 bg-warn-400/10 text-warn-400">
                <AlertTriangle className="h-3 w-3" />
                Previous approval superseded
              </span>
            ) : null}
          </div>
        </div>
      </div>

      <div className="min-w-0 space-y-4">
        <Panel
          title="Requirements assistant"
          subtitle="Backend-interpreted conversation; the specification updates only after deterministic validation"
          actions={
            <span className="badge border-white/10 bg-white/[0.04] text-slate-300">
              {currentMode === 'strict' ? 'Strict mode' : 'Creative mode'}
            </span>
          }
          className="flex flex-col"
          bodyClassName="flex min-h-0 flex-col p-0"
        >
          <div
            ref={scrollRef}
            className="h-[420px] min-h-0 flex-1 space-y-4 overflow-y-auto px-4 py-4 xl:h-[calc(100vh-25rem)] xl:min-h-[340px]"
            aria-live="polite"
          >
            {project.conversation.length === 0 && (
              <div className="space-y-4">
                <div className="rounded-lg border border-white/[0.07] bg-white/[0.02] p-4">
                  <p className="flex items-center gap-2 text-xs font-medium text-slate-200">
                    <Bot className="h-4 w-4 text-electric-400" />
                    Describe your design requirement
                  </p>
                  <p className="mt-2 text-xs leading-relaxed text-slate-400">
                    Tell me the component, purpose, envelope dimensions, operating conditions,
                    material preference, loads, and constraints you know. In strict mode I only
                    record values you explicitly state. In creative mode I can propose labelled
                    options and preliminary values for your review.
                  </p>
                  <div className="mt-3 flex flex-wrap gap-2">
                    {[
                      'Design a wing rib carrying 2.5 kN with a 150 mm envelope length.',
                      'I need a spar beam for a small UAV; ask me for the missing requirements.',
                    ].map((suggestion) => (
                      <button
                        key={suggestion}
                        className="rounded-md border border-white/[0.08] bg-white/[0.03] px-2 py-1 text-left text-[10px] text-slate-400 transition-colors hover:border-electric-500/40 hover:text-electric-400"
                        disabled={launchingBlocked}
                        onClick={() => sendMessage(suggestion)}
                      >
                        {suggestion}
                      </button>
                    ))}
                  </div>
                </div>
              </div>
            )}
            {project.conversation.map((message, index) => (
              <ChatBubble
                key={message.id}
                message={message}
                busy={chatBusy}
                canRetry={
                  canRetry &&
                  index === project.conversation.length - 1 &&
                  message.role === 'user' &&
                  message.status === 'failed'
                }
                onRetry={retryLastMessage}
                onQuickReply={sendMessage}
              />
            ))}
            {chatBusy && (
              <div className="flex animate-fade-in items-end gap-2.5" aria-label="Assistant is responding">
                <AssistantAvatar />
                <div className="rounded-lg border border-white/[0.07] bg-white/[0.03] px-3.5 py-2.5 text-xs text-slate-400">
                  <span className="flex items-center gap-2">
                    <Loader2 className="h-3.5 w-3.5 animate-spin text-electric-400" />
                    Interpreting your message with the configured backend LLM…
                  </span>
                </div>
              </div>
            )}
          </div>

          {assistantError && (
            <div className="border-t border-danger-500/20 bg-danger-500/[0.05] px-4 py-3">
              <div className="flex items-start gap-2">
                <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0 text-danger-400" />
                <div className="min-w-0 flex-1">
                  <p className="text-[11px] font-medium text-danger-400">
                    Assistant request did not complete
                  </p>
                  <p className="mt-1 text-[11px] leading-relaxed text-slate-400">
                    {assistantError}
                  </p>
                </div>
                {canRetry && (
                  <button
                    type="button"
                    className="btn-ghost btn-sm shrink-0"
                    onClick={retryLastMessage}
                    disabled={launchingBlocked}
                  >
                    <RefreshCw className="h-3.5 w-3.5" />
                    Retry
                  </button>
                )}
              </div>
            </div>
          )}

          <form onSubmit={onSubmitMessage} className="border-t border-white/[0.07] p-3">
            <div className="flex items-end gap-2">
              <textarea
                ref={composerRef}
                value={input}
                maxLength={4000}
                onChange={(event) => setInput(event.target.value)}
                onKeyDown={(event) => {
                  if (event.key === 'Enter' && !event.shiftKey) {
                    event.preventDefault()
                    sendMessage(input)
                  }
                }}
                rows={2}
                disabled={launching}
                placeholder={
                  currentMode === 'strict'
                    ? 'State requirements explicitly. Missing values will be asked, never invented…'
                    : 'Describe the component; the assistant may propose labelled options for you to review…'
                }
                className="field max-h-32 resize-none"
              />
              <button
                type="submit"
                disabled={!input.trim() || chatBusy || launching}
                className="btn-solid h-[52px] w-12 shrink-0 px-0"
                aria-label="Send message"
              >
                {chatBusy ? (
                  <Loader2 className="h-4 w-4 animate-spin" />
                ) : (
                  <Send className="h-4 w-4" />
                )}
              </button>
            </div>
            <p className="mt-2 text-[10px] leading-relaxed text-slate-600">
              Enter sends · Shift+Enter adds a new line. Replies come from the configured backend
              LLM; failures and invalid outputs are reported without fabricating a reply.
            </p>
          </form>
        </Panel>

        {!specCollapsed && (
          <div
            id="requirements-spec-panel"
            ref={specPanelRef}
            className="min-w-0 scroll-mt-24"
          >
            <SpecificationPanel
              project={project}
              requirements={requirements}
              validationState={validationState}
              validationError={validationError}
              disabled={launchingBlocked}
              onFieldChange={onFieldChange}
              onValidate={onValidateNow}
            />
          </div>
        )}

        <ApprovalPanel
          project={project}
          requirements={requirements}
          approvalCurrent={approvalCurrent}
          approvalCheck={approvalCheck}
          submitCheck={submitCheck}
          confirmed={confirmedForCurrent}
          confirmationEnabled={Boolean(requirements.specHash) && approvalCheck.allowed}
          onConfirmedChange={onConfirmToggle}
          launchAllowed={launchAllowed}
          launching={launching}
          chatBusy={chatBusy}
          validationState={validationState}
          validationError={validationError}
          submissionErrors={submissionErrors}
          submissionNotice={submissionNotice}
          approvalSummary={approvalSummary}
          onLaunch={() => void onApproveAndLaunch()}
          onValidate={onValidateNow}
          onOpenWorkflow={() => navigate(`/workflow/${project.id}`)}
        />

        {(project.executions?.length ?? 0) > 0 && (
          <RequirementsExecutionPanel
            project={project}
            onRefine={() => {
              setSpecCollapsed(false)
              composerRef.current?.focus()
            }}
          />
        )}
      </div>
    </div>
  )
}

function ModeSelector({
  mode,
  disabled,
  onChange,
}: {
  mode: DesignMode
  disabled: boolean
  onChange: (mode: DesignMode) => void
}) {
  return (
    <div>
      <div className="grid gap-2 sm:grid-cols-2" role="group" aria-label="Design mode">
        {(
          [
            {
              id: 'strict' as const,
              title: 'Strict mode',
              icon: ShieldCheck,
              description:
                'Never invents missing values. Asks prioritized questions, preserves explicit values, and flags conflicts, unsupported or infeasible requests.',
            },
            {
              id: 'creative' as const,
              title: 'Creative mode',
              icon: Sparkles,
              description:
                'May propose labelled materials, geometry, preliminary dimensions, and alternatives with reasoning. Proposals are unverified until you approve.',
            },
          ]
        ).map((item) => {
          const active = mode === item.id
          return (
            <button
              key={item.id}
              type="button"
              aria-pressed={active}
              disabled={disabled}
              onClick={() => onChange(item.id)}
              className={cn(
                'flex items-start gap-3 rounded-xl border p-3 text-left transition-colors disabled:cursor-not-allowed disabled:opacity-60',
                active
                  ? 'border-electric-500/50 bg-electric-500/[0.10] shadow-[inset_0_0_0_1px_rgba(43,140,255,0.18)]'
                  : 'border-white/[0.07] bg-navy-950/40 hover:border-white/20 hover:bg-white/[0.03]',
              )}
            >
              <span
                className={cn(
                  'mt-0.5 flex h-7 w-7 shrink-0 items-center justify-center rounded-md border',
                  active
                    ? 'border-electric-500/50 bg-electric-500/15 text-electric-400'
                    : 'border-white/10 bg-white/[0.03] text-slate-500',
                )}
              >
                <item.icon className="h-4 w-4" />
              </span>
              <span className="min-w-0">
                <span className="flex items-center gap-2 text-xs font-semibold text-slate-200">
                  {item.title}
                  {active && (
                    <span className="badge border-electric-500/30 bg-electric-500/10 text-electric-400">
                      Active
                    </span>
                  )}
                </span>
                <span className="mt-1 block text-[11px] leading-relaxed text-slate-500">
                  {item.description}
                </span>
              </span>
            </button>
          )
        })}
      </div>
      <p className="mt-1.5 text-[10px] text-slate-600">
        Mode is saved with the project and sent to the backend. Changing mode invalidates prior
        validation and approval and re-validates the current specification.
      </p>
    </div>
  )
}

function ChatBubble({
  message,
  busy,
  canRetry,
  onRetry,
  onQuickReply,
}: {
  message: ConversationMessage
  busy: boolean
  canRetry: boolean
  onRetry: () => void
  onQuickReply: (text: string) => void
}) {
  const isAssistant = message.role === 'assistant'
  const provenance = message.providerProvenance
  const providerLabel =
    provenance && typeof provenance.provider === 'string'
      ? `${provenance.provider}${typeof provenance.model === 'string' ? ` / ${provenance.model}` : ''}`
      : null
  const failed = message.status === 'failed'
  const sending = message.status === 'sending'

  return (
    <div className={cn('flex animate-fade-in items-end gap-2.5', !isAssistant && 'flex-row-reverse')}>
      {isAssistant ? (
        <AssistantAvatar />
      ) : (
        <div className="flex h-7 w-7 shrink-0 items-center justify-center rounded-full border border-white/10 bg-white/[0.05] text-[10px] font-semibold text-slate-300">
          AK
        </div>
      )}
      <div className={cn('max-w-[86%]', !isAssistant && 'flex flex-col items-end')}>
        <div
          className={cn(
            'whitespace-pre-wrap break-words rounded-lg border px-3.5 py-2.5 text-xs leading-relaxed',
            isAssistant
              ? 'border-white/[0.07] bg-white/[0.03] text-slate-300'
              : failed
                ? 'border-danger-500/35 bg-danger-500/[0.08] text-slate-200'
                : 'border-electric-500/25 bg-electric-500/[0.12] text-slate-100',
          )}
        >
          {message.content}
        </div>
        <span className="mt-1 flex flex-wrap items-center gap-1.5 font-mono text-[9px] text-slate-600">
          <Clock3 className="h-2.5 w-2.5" />
          {formatTime(message.timestamp)}
          {message.role === 'user' && sending && <span>· sending…</span>}
          {message.role === 'user' && failed && (
            <span className="font-sans text-danger-400">· not delivered</span>
          )}
          {isAssistant && providerLabel && <span>· {providerLabel}</span>}
          {isAssistant && message.specHash && <span>· spec {shortSpecHash(message.specHash)}</span>}
        </span>
        {isAssistant && message.changedFields && message.changedFields.length > 0 && (
          <p className="mt-1 text-[9px] text-slate-500">
            Validated fields: {message.changedFields.join(', ')}
          </p>
        )}
        {isAssistant && message.quickReplies && message.quickReplies.length > 0 && (
          <div className="mt-2 flex flex-wrap gap-1.5">
            {message.quickReplies.map((reply) => (
              <button
                key={reply}
                type="button"
                disabled={busy}
                onClick={() => onQuickReply(reply)}
                className="rounded-md border border-white/[0.08] bg-white/[0.03] px-2 py-1 text-[10px] text-slate-400 transition-colors hover:border-electric-500/40 hover:text-electric-400 disabled:opacity-50"
              >
                {reply}
              </button>
            ))}
          </div>
        )}
        {message.role === 'user' && failed && canRetry && (
          <button
            type="button"
            onClick={onRetry}
            disabled={busy}
            className="btn-ghost btn-sm mt-1.5"
          >
            <RefreshCw className="h-3 w-3" />
            Retry this message
          </button>
        )}
      </div>
    </div>
  )
}

function AssistantAvatar() {
  return (
    <div className="flex h-7 w-7 shrink-0 items-center justify-center rounded-full border border-electric-500/30 bg-electric-500/15">
      <Bot className="h-3.5 w-3.5 text-electric-400" />
    </div>
  )
}

function SpecificationPanel({
  project,
  requirements,
  validationState,
  validationError,
  disabled,
  onFieldChange,
  onValidate,
}: {
  project: DesignProject
  requirements: DesignRequirements
  validationState: ValidationUiState
  validationError: string | null
  disabled: boolean
  onFieldChange: (key: RequirementFieldKey, value: string | number) => void
  onValidate: () => void
}) {
  const questions = requirements.clarificationQuestions ?? []
  const missingCritical = requirements.missingCriticalFields ?? []
  const issues = requirements.validationIssues ?? []

  return (
    <Panel
      title="Live specification"
      subtitle="Canonical requirements JSON with provenance and validation"
      actions={
        <button
          type="button"
          className="btn-ghost btn-sm"
          onClick={onValidate}
          disabled={disabled || validationState === 'validating'}
        >
          {validationState === 'validating' ? (
            <Loader2 className="h-3.5 w-3.5 animate-spin" />
          ) : (
            <RefreshCw className="h-3.5 w-3.5" />
          )}
          Validate
        </button>
      }
      bodyClassName="space-y-4 p-3"
    >
      <div className="space-y-2 rounded-lg border border-white/[0.06] bg-navy-950/50 p-3">
        <div className="flex flex-wrap items-center gap-2">
          <span className="badge border-white/10 bg-white/[0.04] text-slate-300">
            {designModeOf(requirements) === 'strict' ? 'Strict' : 'Creative'}
          </span>
          {requirements.specHash ? (
            <span
              className="badge border-success-500/25 bg-success-500/10 font-mono text-success-400"
              title={requirements.specHash}
            >
              v{shortSpecHash(requirements.specHash)}
            </span>
          ) : (
            <span className="badge-neutral">No validated version</span>
          )}
          {requirements.readyForApproval ? (
            <span className="badge border-success-500/25 bg-success-500/10 text-success-400">
              Ready for approval
            </span>
          ) : (
            <span className="badge border-warn-400/25 bg-warn-400/10 text-warn-400">
              Not ready
            </span>
          )}
          {validationState === 'validating' && (
            <span className="badge border-electric-500/25 bg-electric-500/10 text-electric-400">
              <Loader2 className="h-3 w-3 animate-spin" />
              Validating
            </span>
          )}
          {validationState === 'error' && (
            <span className="badge border-danger-500/25 bg-danger-500/10 text-danger-400">
              <XCircle className="h-3 w-3" />
              Validation failed
            </span>
          )}
        </div>
        {requirements.lastValidatedAt && (
          <p className="text-[10px] text-slate-500">
            Last backend validation: {formatTime(requirements.lastValidatedAt)}
          </p>
        )}
        {validationError && (
          <p role="alert" className="text-[11px] leading-relaxed text-danger-400">
            {validationError}
          </p>
        )}
        {missingCritical.length > 0 && (
          <p className="text-[11px] leading-relaxed text-warn-400">
            Missing required information:{' '}
            {missingCritical
              .map((key) => REQUIREMENT_FIELD_LABELS[key as RequirementFieldKey] ?? key)
              .join(', ')}
            .
          </p>
        )}
        {issues.length > 0 && (
          <ul className="space-y-1">
            {issues.map((issue, index) => (
              <li
                key={`${issue.field ?? 'general'}-${issue.code}-${index}`}
                className={cn(
                  'text-[10px] leading-relaxed',
                  issue.severity === 'error' ? 'text-danger-400' : 'text-warn-400',
                )}
              >
                {issue.message}
              </li>
            ))}
          </ul>
        )}
        <p className="text-[10px] leading-relaxed text-slate-600">
          Manual edits are recorded as user-provided, invalidate the previous version and approval,
          and are re-validated by the backend. Conflicts and warnings are never silently overwritten.
        </p>
      </div>

      {questions.length > 0 && (
        <div className="rounded-lg border border-electric-500/20 bg-electric-500/[0.05] p-3">
          <p className="eyebrow mb-2">Clarification questions</p>
          <ol className="grid gap-1.5 md:grid-cols-2">
            {questions.map((question) => (
              <li key={`${question.field ?? 'general'}-${question.question}`} className="flex items-start gap-2 text-[11px] leading-relaxed text-slate-300">
                <span className="mt-0.5 badge shrink-0 border-electric-500/25 bg-electric-500/10 px-1 py-0 font-mono text-[9px] text-electric-400">
                  P{question.priority}
                </span>
                <span>
                  {question.field && (
                    <span className="mr-1 text-slate-500">
                      {REQUIREMENT_FIELD_LABELS[question.field as RequirementFieldKey] ?? question.field}:
                    </span>
                  )}
                  {question.question}
                </span>
              </li>
            ))}
          </ol>
        </div>
      )}

      <datalist id="requirement-component-types">
        {COMPONENT_TYPES.map((type) => (
          <option key={type} value={type} />
        ))}
      </datalist>
      <datalist id="requirement-materials">
        {MATERIAL_OPTIONS.map((material) => (
          <option key={material} value={material} />
        ))}
      </datalist>

      <div className="columns-1 gap-4 md:columns-2 xl:columns-3">
        {REQUIREMENT_FIELD_GROUPS.map((group) => (
          <section key={group.id} className="mb-4 break-inside-avoid space-y-2.5">
            <h3 className="text-[10px] font-semibold uppercase tracking-[0.16em] text-slate-500">
              {group.title}
            </h3>
            <div
              className={cn(
                'grid gap-3',
                (group.id === 'envelope' || group.id === 'material-loads') && 'md:grid-cols-2',
              )}
            >
              {group.fields.map((field) => (
                <SpecField
                  key={field.key}
                  fieldKey={field.key}
                  value={getRequirementFieldValue(requirements, field.key)}
                  state={requirementFieldState(requirements, field.key)}
                  issues={requirementIssuesForField(requirements, field.key)}
                  conflicts={requirementConflictsForField(requirements, field.key)}
                  multiline={field.multiline}
                  numeric={field.numeric}
                  disabled={disabled}
                  className={
                    field.key === 'material_preference' ? 'md:col-span-2' : undefined
                  }
                  onChange={(value) => onFieldChange(field.key, value)}
                />
              ))}
            </div>
          </section>
        ))}

        <div className="mb-4 break-inside-avoid">
          <ImageUploader project={project} />
        </div>
      </div>
    </Panel>
  )
}

function SpecField({
  fieldKey,
  value,
  state,
  issues,
  conflicts,
  multiline,
  numeric,
  disabled,
  className,
  onChange,
}: {
  fieldKey: RequirementFieldKey
  value: string | number
  state: RequirementFieldState
  issues: DesignRequirements['validationIssues']
  conflicts: DesignRequirements['conflicts']
  multiline?: boolean
  numeric?: boolean
  disabled: boolean
  className?: string
  onChange: (value: string | number) => void
}) {
  const label = REQUIREMENT_FIELD_LABELS[fieldKey]
  const unit = REQUIREMENT_FIELD_UNITS[fieldKey]
  const numericValue = typeof value === 'number' ? value : 0
  const textValue = typeof value === 'number' ? String(value) : value
  const inputId = `requirement-field-${fieldKey.replace('.', '-')}`
  const isNumeric = numeric ?? isNumericRequirementField(fieldKey)
  const listId =
    fieldKey === 'component_type'
      ? 'requirement-component-types'
      : fieldKey === 'material_preference'
        ? 'requirement-materials'
        : undefined
  const showNote =
    Boolean(state.note) &&
    (state.provenance === 'ai_proposed' ||
      state.provenance === 'assumed' ||
      state.provenance === 'derived')

  return (
    <div
      className={cn(
        'min-w-0 rounded-lg border border-white/[0.05] bg-white/[0.015] p-2.5',
        className,
      )}
    >
      <div className="mb-1.5 flex flex-wrap items-center justify-between gap-1.5">
        <label htmlFor={inputId} className="text-[11px] font-medium text-slate-300">
          {label}
        </label>
        <span className="flex flex-wrap items-center gap-1">
          <span
            className={cn(
              'badge border px-1.5 py-0 text-[9px]',
              provenanceBadgeClass(state.provenance),
            )}
          >
            {REQUIREMENT_PROVENANCE_LABELS[state.provenance]}
          </span>
          <span
            className={cn(
              'badge border px-1.5 py-0 text-[9px]',
              validationBadgeClass(state.validation),
            )}
          >
            {REQUIREMENT_VALIDATION_LABELS[state.validation]}
          </span>
        </span>
      </div>

      {isNumeric ? (
        <div className="relative">
          <input
            id={inputId}
            type="number"
            step="any"
            disabled={disabled}
            className={cn(
              'field font-mono text-xs',
              unit && 'pr-8',
              state.validation === 'invalid' && 'border-danger-500/50',
            )}
            value={numericValue === 0 ? '' : numericValue}
            placeholder="Not specified"
            onChange={(event) =>
              onChange(event.target.value === '' ? 0 : Number(event.target.value))
            }
          />
          {unit && (
            <span className="pointer-events-none absolute right-2.5 top-1/2 -translate-y-1/2 font-mono text-[10px] text-slate-500">
              {unit}
            </span>
          )}
        </div>
      ) : multiline ? (
        <textarea
          id={inputId}
          rows={2}
          disabled={disabled}
          className={cn(
            'field resize-y text-xs leading-relaxed',
            state.validation === 'invalid' && 'border-danger-500/50',
          )}
          value={textValue}
          placeholder="Not specified"
          onChange={(event) => onChange(event.target.value)}
        />
      ) : (
        <input
          id={inputId}
          list={listId}
          disabled={disabled}
          className={cn(
            'field text-xs',
            state.validation === 'invalid' && 'border-danger-500/50',
          )}
          value={textValue}
          placeholder={
            fieldKey === 'component_type'
              ? 'Select or type a supported component type'
              : fieldKey === 'material_preference'
                ? 'Select or type a material preference'
                : 'Not specified'
          }
          onChange={(event) => onChange(event.target.value)}
        />
      )}

      {(state.provenance === 'ai_proposed' || state.provenance === 'assumed') && (
        <p className="mt-1.5 text-[10px] leading-relaxed text-warn-400/90">
          {state.provenance === 'ai_proposed'
            ? 'AI-proposed value — unverified until you approve this exact version.'
            : 'Assumed value — not provided by you; confirm or edit before approval.'}
        </p>
      )}
      {showNote && state.note && (
        <p className="mt-1 text-[10px] leading-relaxed text-slate-500">
          Reasoning: {state.note}
        </p>
      )}
      {conflicts && conflicts.length > 0 && (
        <div className="mt-1.5 space-y-1 rounded border border-warn-400/25 bg-warn-400/[0.06] p-1.5">
          {conflicts.map((conflict, index) => (
            <p key={`${conflict.message}-${index}`} className="text-[10px] leading-relaxed text-warn-400">
              Conflict: {conflict.message}
            </p>
          ))}
        </div>
      )}
      {issues && issues.length > 0 && (
        <div className="mt-1.5 space-y-1">
          {issues.map((issue, index) => (
            <p
              key={`${issue.code}-${index}`}
              className={cn(
                'text-[10px] leading-relaxed',
                issue.severity === 'error' ? 'text-danger-400' : 'text-warn-400',
              )}
            >
              {issue.message}
            </p>
          ))}
        </div>
      )}
    </div>
  )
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
            <li
              key={`${item}-${index}`}
              className={cn('flex items-start gap-2 text-[11px] leading-relaxed', toneClass)}
            >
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

function formatNullable(value: string | number | null | undefined, unit = ''): string {
  if (value === null || value === undefined || value === '') return 'Not specified'
  return `${value}${unit ? ` ${unit}` : ''}`
}

function ApprovalPanel({
  project,
  requirements,
  approvalCurrent,
  approvalCheck,
  submitCheck,
  confirmed,
  confirmationEnabled,
  onConfirmedChange,
  launchAllowed,
  launching,
  chatBusy,
  validationState,
  validationError,
  submissionErrors,
  submissionNotice,
  approvalSummary,
  onLaunch,
  onValidate,
  onOpenWorkflow,
}: {
  project: DesignProject
  requirements: DesignRequirements
  approvalCurrent: boolean
  approvalCheck: { allowed: boolean; reason?: string }
  submitCheck: { allowed: boolean; reason?: string }
  confirmed: boolean
  confirmationEnabled: boolean
  onConfirmedChange: (checked: boolean) => void
  launchAllowed: boolean
  launching: boolean
  chatBusy: boolean
  validationState: ValidationUiState
  validationError: string | null
  submissionErrors: string[]
  submissionNotice: string | null
  approvalSummary: DesignRequirements['approvalSummary']
  onLaunch: () => void
  onValidate: () => void
  onOpenWorkflow: () => void
}) {
  const approvals = requirements.approvals ?? []
  const hasExecutions = (project.executions?.length ?? 0) > 0

  return (
    <Panel
      title="Review & approve exact version"
      subtitle="Nothing launches until you explicitly approve this validated specification"
      actions={
        requirements.specHash ? (
          <span
            className="badge border-white/10 bg-white/[0.04] font-mono text-slate-300"
            title={requirements.specHash}
          >
            {shortSpecHash(requirements.specHash)}
          </span>
        ) : undefined
      }
      bodyClassName="space-y-4 p-3"
    >
      {!approvalSummary ? (
        <div className="rounded-lg border border-white/[0.06] bg-white/[0.02] p-3">
          <p className="text-xs text-slate-400">
            Continue the conversation or edit fields, then validate to generate the approval
            summary and exact specification version.
          </p>
          <button type="button" className="btn-ghost btn-sm mt-2" onClick={onValidate} disabled={chatBusy || launching || validationState === 'validating'}>
            {validationState === 'validating' ? (
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
            ) : (
              <RefreshCw className="h-3.5 w-3.5" />
            )}
            Validate current specification
          </button>
          {validationError && <p className="mt-2 text-[11px] text-danger-400">{validationError}</p>}
        </div>
      ) : (
        <>
          <div className="grid gap-2 sm:grid-cols-2">
            <div className="rounded-lg border border-white/[0.06] p-3">
              <InfoRow label="Component type" value={approvalSummary.component_type ?? 'Not specified'} />
              <InfoRow label="Design objective" value={approvalSummary.design_objective ?? 'Not specified'} />
              <InfoRow label="Dimensions" value={approvalSummary.dimensions_text} />
              <InfoRow label="Material preference" value={approvalSummary.material_preference ?? 'Not specified'} />
              <InfoRow label="Operating conditions" value={approvalSummary.operating_conditions ?? 'Not specified'} />
            </div>
            <div className="rounded-lg border border-white/[0.06] p-3">
              <InfoRow label="Applied load" value={formatNullable(approvalSummary.applied_load_kn, 'kN')} />
              <InfoRow label="Max allowable stress" value={formatNullable(approvalSummary.max_allowable_stress_mpa, 'MPa')} />
              <InfoRow label="Max weight" value={formatNullable(approvalSummary.max_weight_kg, 'kg')} />
              <InfoRow label="Performance requirements" value={approvalSummary.performance_requirements ?? 'Not specified'} />
              <InfoRow label="Manufacturing constraints" value={approvalSummary.manufacturing_constraints ?? 'Not specified'} />
              <InfoRow label="Other constraints" value={approvalSummary.other_constraints ?? 'Not specified'} />
              <InfoRow label="Mode" value={approvalSummary.mode === 'strict' ? 'Strict' : 'Creative'} />
            </div>
          </div>

          {approvalSummary.unresolved_issues.length > 0 && (
            <ListBlock
              title="Unresolved issues"
              items={approvalSummary.unresolved_issues}
              tone="danger"
            />
          )}

          {approvalSummary.ai_proposed_fields.length > 0 && (
            <div className="rounded-lg border border-warn-400/25 bg-warn-400/[0.05] p-3">
              <p className="eyebrow mb-2 text-warn-400">AI-proposed values — unverified</p>
              <ul className="space-y-2">
                {approvalSummary.ai_proposed_fields.map((item) => (
                  <li key={item.field} className="text-[11px] leading-relaxed text-slate-300">
                    <span className="font-medium text-slate-200">{item.label}:</span> {item.value}
                    {item.reasoning && (
                      <span className="mt-0.5 block text-[10px] text-slate-500">
                        Reasoning: {item.reasoning}
                      </span>
                    )}
                  </li>
                ))}
              </ul>
            </div>
          )}

          <div className="grid gap-3 sm:grid-cols-2">
            <ListBlock
              title="Assumptions"
              items={approvalSummary.assumptions}
              empty="No assumptions recorded"
              tone="warning"
            />
            <ListBlock
              title="Limitations"
              items={approvalSummary.limitations}
              empty="None reported"
            />
          </div>

          {approvalSummary.missing_optional_fields.length > 0 && (
            <p className="text-[10px] leading-relaxed text-slate-500">
              Optional fields not provided:{' '}
              {approvalSummary.missing_optional_fields
                .map((key) => REQUIREMENT_FIELD_LABELS[key as RequirementFieldKey] ?? key)
                .join(', ')}
              .
            </p>
          )}
        </>
      )}

      {requirements.conflicts && requirements.conflicts.length > 0 && (
        <ListBlock
          title="Detected conflicts"
          items={requirements.conflicts.map((conflict) => conflict.message)}
          tone="warning"
        />
      )}

      <div className="rounded-lg border border-electric-500/20 bg-electric-500/[0.05] p-3">
        <p className="text-xs leading-relaxed text-slate-300">
          Approval binds to the exact validated specification version{' '}
          <span className="font-mono text-electric-400" title={requirements.specHash}>
            {requirements.specHash ?? 'not validated'}
          </span>
          . Any change to a field, mode, or model-validated state invalidates this approval and
          requires reviewing and approving the new version. Approval submits the existing
          Orchestration workflow; no engineering results are fabricated here.
        </p>
      </div>

      <div className="space-y-3">
        <label
          className={cn(
            'flex items-start gap-3',
            confirmationEnabled && !launching && !chatBusy ? 'cursor-pointer' : 'cursor-not-allowed opacity-70',
          )}
        >
          <input
            type="checkbox"
            checked={confirmed}
            disabled={!confirmationEnabled || approvalCurrent || launching || chatBusy}
            onChange={(event) => onConfirmedChange(event.target.checked)}
            className="mt-0.5 h-4 w-4 accent-[#2b8cff]"
          />
          <span className="text-xs leading-relaxed text-slate-300">
            {approvalCurrent
              ? `I approved this exact specification version${requirements.approvedAt ? ` at ${formatTime(requirements.approvedAt)}` : ''}.`
              : 'I have reviewed the specification, assumptions, AI-proposed values, unresolved issues, and limitations, and I approve this exact version.'}
          </span>
        </label>

        {!approvalCurrent && !approvalCheck.allowed && approvalCheck.reason && (
          <p className="text-[11px] leading-relaxed text-warn-400">{approvalCheck.reason}</p>
        )}
        {!submitCheck.allowed && submitCheck.reason && (
          <p className="text-[11px] leading-relaxed text-warn-400">{submitCheck.reason}</p>
        )}
        {validationState === 'validating' && (
          <p className="flex items-center gap-2 text-[11px] text-electric-400">
            <Loader2 className="h-3.5 w-3.5 animate-spin" />
            Waiting for backend validation of the current edit before approval is possible.
          </p>
        )}
        {validationState === 'error' && validationError && (
          <div className="rounded-lg border border-danger-500/25 bg-danger-500/[0.06] p-3">
            <CheckLine tone="fail">{validationError}</CheckLine>
          </div>
        )}

        {submissionErrors.length > 0 && (
          <div className="rounded-lg border border-danger-500/25 bg-danger-500/[0.06] p-3" role="alert">
            <p className="eyebrow mb-2 text-danger-400">Workflow launch blocked</p>
            <div className="space-y-1.5">
              {submissionErrors.map((error) => (
                <CheckLine key={error} tone="fail">
                  {error}
                </CheckLine>
              ))}
            </div>
            {approvalCurrent && (
              <p className="mt-2 text-[10px] text-slate-500">
                This exact version remains approved. Fix the connection or backend issue and retry
                launching without silently starting a duplicate execution.
              </p>
            )}
          </div>
        )}
        {submissionNotice && (
          <div className="rounded-lg border border-success-500/25 bg-success-500/[0.06] p-3">
            <CheckLine tone="pass">{submissionNotice}</CheckLine>
          </div>
        )}

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={onLaunch}
            disabled={!launchAllowed}
            className="btn-solid"
          >
            {launching ? (
              <Loader2 className="h-4 w-4 animate-spin" />
            ) : approvalCurrent ? (
              <ArrowRight className="h-4 w-4" />
            ) : (
              <ShieldCheck className="h-4 w-4" />
            )}
            {launching
              ? 'Submitting approved version…'
              : approvalCurrent
                ? 'Launch approved workflow'
                : 'Approve version & launch'}
            {!launching && approvalCurrent && <ArrowRight className="h-4 w-4" />}
          </button>
          {hasExecutions && (
            <button type="button" onClick={onOpenWorkflow} className="btn-ghost">
              Open live workflow
              <ArrowRight className="h-3.5 w-3.5" />
            </button>
          )}
        </div>
        <p className="text-[10px] leading-relaxed text-slate-600">
          On launch, the approved canonical snapshot and spec hash are submitted through the
          existing execution API. The backend verifies the hash, rebuilds the workflow design
          specification from the approved snapshot, and rejects stale or incomplete versions.
        </p>
      </div>

      {approvals.length > 0 && (
        <div className="rounded-lg border border-white/[0.06] p-3">
          <p className="eyebrow mb-2">Persisted approval versions</p>
          <ul className="space-y-1.5">
            {approvals.map((approval) => {
              const current =
                approvalCurrent &&
                approval.specHash === requirements.approvedSpecHash &&
                approval.mode === requirements.approvedMode
              return (
                <li
                  key={`${approval.specHash}-${approval.mode}`}
                  className="flex flex-wrap items-center justify-between gap-2 text-[10px] text-slate-400"
                >
                  <span className="font-mono" title={approval.specHash}>
                    {shortSpecHash(approval.specHash)} · {approval.mode}
                  </span>
                  <span>
                    approved {formatTime(approval.approvedAt)}
                    {approval.executionId ? ` · execution ${approval.executionId}` : ''}
                  </span>
                  <span
                    className={cn(
                      'badge px-1.5 py-0 text-[9px]',
                      current
                        ? 'border-success-500/25 bg-success-500/10 text-success-400'
                        : 'border-warn-400/25 bg-warn-400/10 text-warn-400',
                    )}
                  >
                    {current ? 'Current' : 'Superseded / invalidated'}
                  </span>
                </li>
              )
            })}
          </ul>
        </div>
      )}
    </Panel>
  )
}

function InfoRow({ label, value }: { label: string; value: string }) {
  return (
    <div className="flex items-start justify-between gap-3 border-b border-white/[0.05] py-1.5 last:border-0">
      <span className="shrink-0 text-[11px] text-slate-500">{label}</span>
      <span className="break-words text-right text-[11px] font-medium text-slate-200">{value}</span>
    </div>
  )
}

function ImageUploader({ project }: { project: DesignProject }) {
  const { updateProject, showToast } = useApp()
  const inputRef = useRef<HTMLInputElement>(null)
  const images = project.requirements.images

  const resizeImage = (file: File): Promise<ReferenceImage> =>
    new Promise((resolve, reject) => {
      const reader = new FileReader()
      reader.onerror = () => reject(new Error('read failed'))
      reader.onload = () => {
        const image = new Image()
        image.onerror = () => reject(new Error('decode failed'))
        image.onload = () => {
          const scale = Math.min(1, 520 / Math.max(image.width, image.height))
          const canvas = document.createElement('canvas')
          canvas.width = Math.round(image.width * scale)
          canvas.height = Math.round(image.height * scale)
          const context = canvas.getContext('2d')
          context?.drawImage(image, 0, 0, canvas.width, canvas.height)
          resolve({
            id: makeId('img'),
            name: file.name,
            size: file.size,
            dataUrl: canvas.toDataURL('image/jpeg', 0.72),
          })
        }
        image.src = String(reader.result)
      }
      reader.readAsDataURL(file)
    })

  const onFiles = async (event: ChangeEvent<HTMLInputElement>) => {
    const files = Array.from(event.target.files ?? [])
    if (files.length === 0) return
    const remaining = 6 - images.length
    if (remaining <= 0) {
      showToast('Image limit reached', 'Remove an image before adding another.', 'warning')
      event.target.value = ''
      return
    }
    try {
      const processed = await Promise.all(files.slice(0, remaining).map(resizeImage))
      updateProject(project.id, (current) => ({
        ...current,
        requirements: {
          ...current.requirements,
          images: [...current.requirements.images, ...processed],
        },
      }))
      showToast(
        `${processed.length} image${processed.length === 1 ? '' : 's'} attached`,
        'Images will be sent with your next message. The configured LLM must support vision to inspect them.',
        'success',
      )
    } catch {
      showToast('Could not read image', 'Try a different file format.', 'warning')
    }
    event.target.value = ''
  }

  return (
    <div>
      <h3 className="mb-2 flex items-center gap-1.5 text-[10px] font-semibold uppercase tracking-[0.16em] text-slate-500">
        <ImagePlus className="h-3 w-3" />
        Reference images
      </h3>
      <input
        ref={inputRef}
        type="file"
        accept="image/*"
        multiple
        className="hidden"
        onChange={(event) => void onFiles(event)}
      />
      <button
        type="button"
        onClick={() => inputRef.current?.click()}
        className="flex w-full flex-col items-center gap-1.5 rounded-lg border border-dashed border-white/[0.14] bg-white/[0.02] px-3 py-4 text-center transition-colors hover:border-electric-500/50 hover:bg-electric-500/[0.04]"
      >
        <UploadCloud className="h-4 w-4 text-electric-400" />
        <span className="text-[11px] font-medium text-slate-300">Attach references</span>
        <span className="text-[9px] text-slate-500">Sketches, drawings or photos · up to 6 · vision-capable LLM required</span>
      </button>
      {images.length > 0 ? (
        <div className="mt-2 grid grid-cols-3 gap-2">
          {images.map((image) => (
            <div
              key={image.id}
              className="group relative overflow-hidden rounded-md border border-white/[0.08] bg-navy-950"
            >
              <img src={image.dataUrl} alt={image.name} className="h-14 w-full object-cover" />
              <button
                type="button"
                onClick={() =>
                  updateProject(project.id, (current) => ({
                    ...current,
                    requirements: {
                      ...current.requirements,
                      images: current.requirements.images.filter(
                        (item) => item.id !== image.id,
                      ),
                    },
                  }))
                }
                className="absolute right-1 top-1 rounded bg-navy-950/80 p-1 text-slate-400 opacity-0 transition-opacity hover:text-danger-400 group-hover:opacity-100"
                aria-label={`Remove ${image.name}`}
              >
                <Trash2 className="h-3 w-3" />
              </button>
              <p className="truncate px-1.5 py-1 text-[9px] text-slate-500">{image.name}</p>
            </div>
          ))}
        </div>
      ) : (
        <p className="mt-1.5 text-[10px] text-slate-600">No reference images attached.</p>
      )}
    </div>
  )
}
