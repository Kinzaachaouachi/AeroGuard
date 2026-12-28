import type {
  CanonicalDimensionsSpec,
  CanonicalRequirementsSpec,
  ConversationMessage,
  DesignMode,
  DesignProject,
  DesignRequirements,
  RequirementClarificationQuestion,
  RequirementConflict,
  RequirementFieldKey,
  RequirementFieldProvenance,
  RequirementFieldState,
  RequirementFieldValidation,
  RequirementValidationIssue,
  RequirementsApprovalRecord,
  RequirementsChatRequest,
  RequirementsStateResponse,
  RequirementsValidateRequest,
} from '../../types'

export const REQUIREMENT_FIELD_KEYS: RequirementFieldKey[] = [
  'component_type',
  'design_objective',
  'dimensions.length',
  'dimensions.width',
  'dimensions.thickness',
  'dimensions.span',
  'dimensions.height',
  'dimensions.flange_width',
  'dimensions.web_thickness',
  'dimensions.flange_thickness',
  'operating_conditions',
  'material_preference',
  'applied_load',
  'max_allowable_stress',
  'max_weight',
  'performance_requirements',
  'manufacturing_constraints',
  'other_constraints',
]

export const CRITICAL_REQUIREMENT_FIELDS: RequirementFieldKey[] = [
  'component_type',
  'design_objective',
  'dimensions.length',
  'dimensions.width',
  'operating_conditions',
  'material_preference',
  'applied_load',
  'max_allowable_stress',
]

export const REQUIREMENT_FIELD_LABELS: Record<RequirementFieldKey, string> = {
  component_type: 'Component type',
  design_objective: 'Design objective',
  'dimensions.length': 'Envelope length',
  'dimensions.width': 'Envelope width',
  'dimensions.thickness': 'Envelope thickness',
  'dimensions.span': 'Envelope span',
  'dimensions.height': 'Section height',
  'dimensions.flange_width': 'Flange width',
  'dimensions.web_thickness': 'Web thickness',
  'dimensions.flange_thickness': 'Flange thickness',
  operating_conditions: 'Operating conditions',
  material_preference: 'Material preference',
  applied_load: 'Applied load',
  max_allowable_stress: 'Maximum allowable stress',
  max_weight: 'Maximum weight',
  performance_requirements: 'Performance requirements',
  manufacturing_constraints: 'Manufacturing constraints',
  other_constraints: 'Other constraints',
}

export const REQUIREMENT_FIELD_UNITS: Partial<Record<RequirementFieldKey, string>> = {
  'dimensions.length': 'mm',
  'dimensions.width': 'mm',
  'dimensions.thickness': 'mm',
  'dimensions.span': 'mm',
  'dimensions.height': 'mm',
  'dimensions.flange_width': 'mm',
  'dimensions.web_thickness': 'mm',
  'dimensions.flange_thickness': 'mm',
  applied_load: 'kN',
  max_allowable_stress: 'MPa',
  max_weight: 'kg',
}

export const REQUIREMENT_PROVENANCE_LABELS: Record<RequirementFieldProvenance, string> = {
  user_provided: 'User provided',
  ai_proposed: 'AI proposed',
  assumed: 'Assumed',
  derived: 'Derived',
  missing: 'Missing',
}

export const REQUIREMENT_VALIDATION_LABELS: Record<RequirementFieldValidation, string> = {
  validated: 'Validated',
  invalid: 'Invalid',
  unvalidated: 'Unvalidated',
}

export interface RequirementFieldGroup {
  id: string
  title: string
  fields: Array<{ key: RequirementFieldKey; multiline?: boolean; numeric?: boolean }>
}

export const REQUIREMENT_FIELD_GROUPS: RequirementFieldGroup[] = [
  {
    id: 'identity',
    title: 'Component & objective',
    fields: [
      { key: 'component_type' },
      { key: 'design_objective', multiline: true },
    ],
  },
  {
    id: 'envelope',
    title: 'Geometry envelope',
    fields: [
      { key: 'dimensions.length', numeric: true },
      { key: 'dimensions.width', numeric: true },
      { key: 'dimensions.thickness', numeric: true },
      { key: 'dimensions.span', numeric: true },
      { key: 'dimensions.height', numeric: true },
      { key: 'dimensions.flange_width', numeric: true },
      { key: 'dimensions.web_thickness', numeric: true },
      { key: 'dimensions.flange_thickness', numeric: true },
    ],
  },
  {
    id: 'conditions',
    title: 'Operating conditions',
    fields: [{ key: 'operating_conditions', multiline: true }],
  },
  {
    id: 'material-loads',
    title: 'Material, loads & limits',
    fields: [
      { key: 'material_preference' },
      { key: 'applied_load', numeric: true },
      { key: 'max_allowable_stress', numeric: true },
      { key: 'max_weight', numeric: true },
    ],
  },
  {
    id: 'constraints',
    title: 'Performance & constraints',
    fields: [
      { key: 'performance_requirements', multiline: true },
      { key: 'manufacturing_constraints', multiline: true },
      { key: 'other_constraints', multiline: true },
    ],
  },
]

const NUMERIC_FIELDS: ReadonlySet<RequirementFieldKey> = new Set([
  'dimensions.length',
  'dimensions.width',
  'dimensions.thickness',
  'dimensions.span',
  'dimensions.height',
  'dimensions.flange_width',
  'dimensions.web_thickness',
  'dimensions.flange_thickness',
  'applied_load',
  'max_allowable_stress',
  'max_weight',
])

export function isNumericRequirementField(key: RequirementFieldKey): boolean {
  return NUMERIC_FIELDS.has(key)
}

export function designModeOf(requirements: DesignRequirements): DesignMode {
  return requirements.designMode === 'creative' ? 'creative' : 'strict'
}

export function emptyCanonicalDimensions(): CanonicalDimensionsSpec {
  return {
    length_mm: null,
    width_mm: null,
    thickness_mm: null,
    span_mm: null,
    height_mm: null,
    flange_width_mm: null,
    web_thickness_mm: null,
    flange_thickness_mm: null,
  }
}

export function emptyCanonicalSpecification(): CanonicalRequirementsSpec {
  return {
    component_type: null,
    design_objective: null,
    dimensions: emptyCanonicalDimensions(),
    operating_conditions: null,
    material_preference: null,
    applied_load_kn: null,
    max_allowable_stress_mpa: null,
    max_weight_kg: null,
    performance_requirements: null,
    manufacturing_constraints: null,
    other_constraints: null,
  }
}

function textOrNull(value: string): string | null {
  const trimmed = value.trim()
  return trimmed ? trimmed : null
}

/**
 * Frontend form convention uses 0 for an unspecified numeric field (and empty
 * string for text). Convert those to JSON null, but preserve negative values
 * so backend validation can flag out-of-range entries instead of hiding them.
 */
function numericOrNull(value: number): number | null {
  if (!Number.isFinite(value) || value === 0) return null
  return value
}

function parseNumericInput(value: string | number): number {
  if (typeof value === 'number') return Number.isFinite(value) ? value : 0
  const trimmed = value.trim()
  if (!trimmed) return 0
  const parsed = Number(trimmed)
  return Number.isFinite(parsed) ? parsed : 0
}

export function canonicalSpecificationFromRequirements(
  requirements: DesignRequirements,
): CanonicalRequirementsSpec {
  const dims = requirements.dimensions
  return {
    component_type: textOrNull(requirements.componentType),
    design_objective: textOrNull(requirements.objectives),
    dimensions: {
      length_mm: numericOrNull(dims.length),
      width_mm: numericOrNull(dims.width),
      thickness_mm: numericOrNull(dims.thickness),
      span_mm: numericOrNull(dims.span),
      height_mm: numericOrNull(dims.height ?? 0),
      flange_width_mm: numericOrNull(dims.flangeWidth ?? 0),
      web_thickness_mm: numericOrNull(dims.webThickness ?? 0),
      flange_thickness_mm: numericOrNull(dims.flangeThickness ?? 0),
    },
    operating_conditions: textOrNull(requirements.operatingConditions),
    material_preference: textOrNull(requirements.materialPreference),
    applied_load_kn: numericOrNull(requirements.appliedLoad),
    max_allowable_stress_mpa: numericOrNull(requirements.maxAllowableStress),
    max_weight_kg: numericOrNull(requirements.maxWeight),
    performance_requirements: textOrNull(requirements.performanceRequirements),
    manufacturing_constraints: textOrNull(requirements.manufacturingConstraints),
    other_constraints: textOrNull(requirements.constraints),
  }
}

export function getRequirementFieldValue(
  requirements: DesignRequirements,
  key: RequirementFieldKey,
): string | number {
  switch (key) {
    case 'component_type':
      return requirements.componentType
    case 'design_objective':
      return requirements.objectives
    case 'dimensions.length':
      return requirements.dimensions.length
    case 'dimensions.width':
      return requirements.dimensions.width
    case 'dimensions.thickness':
      return requirements.dimensions.thickness
    case 'dimensions.span':
      return requirements.dimensions.span
    case 'dimensions.height':
      return requirements.dimensions.height ?? 0
    case 'dimensions.flange_width':
      return requirements.dimensions.flangeWidth ?? 0
    case 'dimensions.web_thickness':
      return requirements.dimensions.webThickness ?? 0
    case 'dimensions.flange_thickness':
      return requirements.dimensions.flangeThickness ?? 0
    case 'operating_conditions':
      return requirements.operatingConditions
    case 'material_preference':
      return requirements.materialPreference
    case 'applied_load':
      return requirements.appliedLoad
    case 'max_allowable_stress':
      return requirements.maxAllowableStress
    case 'max_weight':
      return requirements.maxWeight
    case 'performance_requirements':
      return requirements.performanceRequirements
    case 'manufacturing_constraints':
      return requirements.manufacturingConstraints
    case 'other_constraints':
      return requirements.constraints
  }
}

function setRequirementFieldValue(
  requirements: DesignRequirements,
  key: RequirementFieldKey,
  value: string | number,
): DesignRequirements {
  switch (key) {
    case 'component_type':
      return { ...requirements, componentType: String(value) }
    case 'design_objective':
      return { ...requirements, objectives: String(value) }
    case 'dimensions.length':
      return {
        ...requirements,
        dimensions: { ...requirements.dimensions, length: Number(value) },
      }
    case 'dimensions.width':
      return {
        ...requirements,
        dimensions: { ...requirements.dimensions, width: Number(value) },
      }
    case 'dimensions.thickness':
      return {
        ...requirements,
        dimensions: { ...requirements.dimensions, thickness: Number(value) },
      }
    case 'dimensions.span':
      return {
        ...requirements,
        dimensions: { ...requirements.dimensions, span: Number(value) },
      }
    case 'dimensions.height':
      return {
        ...requirements,
        dimensions: { ...requirements.dimensions, height: Number(value) },
      }
    case 'dimensions.flange_width':
      return {
        ...requirements,
        dimensions: { ...requirements.dimensions, flangeWidth: Number(value) },
      }
    case 'dimensions.web_thickness':
      return {
        ...requirements,
        dimensions: { ...requirements.dimensions, webThickness: Number(value) },
      }
    case 'dimensions.flange_thickness':
      return {
        ...requirements,
        dimensions: { ...requirements.dimensions, flangeThickness: Number(value) },
      }
    case 'operating_conditions':
      return { ...requirements, operatingConditions: String(value) }
    case 'material_preference':
      return { ...requirements, materialPreference: String(value) }
    case 'applied_load':
      return { ...requirements, appliedLoad: Number(value) }
    case 'max_allowable_stress':
      return { ...requirements, maxAllowableStress: Number(value) }
    case 'max_weight':
      return { ...requirements, maxWeight: Number(value) }
    case 'performance_requirements':
      return { ...requirements, performanceRequirements: String(value) }
    case 'manufacturing_constraints':
      return { ...requirements, manufacturingConstraints: String(value) }
    case 'other_constraints':
      return { ...requirements, constraints: String(value) }
  }
}

export function requirementFieldHasValue(
  requirements: DesignRequirements,
  key: RequirementFieldKey,
): boolean {
  const value = getRequirementFieldValue(requirements, key)
  if (typeof value === 'number') return Number.isFinite(value) && value !== 0
  return value.trim().length > 0
}

export function normalizedFieldStates(
  requirements: DesignRequirements,
): Partial<Record<RequirementFieldKey, RequirementFieldState>> {
  const stored = requirements.fieldStates ?? {}
  const states: Partial<Record<RequirementFieldKey, RequirementFieldState>> = {}
  for (const key of REQUIREMENT_FIELD_KEYS) {
    const existing = stored[key]
    if (existing) {
      states[key] = {
        provenance: existing.provenance,
        validation: existing.validation,
        note: existing.note ?? null,
      }
      continue
    }
    states[key] = {
      provenance: requirementFieldHasValue(requirements, key) ? 'user_provided' : 'missing',
      validation: 'unvalidated',
      note: null,
    }
  }
  return states
}

export function requirementFieldState(
  requirements: DesignRequirements,
  key: RequirementFieldKey,
): RequirementFieldState {
  return (
    normalizedFieldStates(requirements)[key] ?? {
      provenance: 'missing',
      validation: 'unvalidated',
      note: null,
    }
  )
}

export function requirementsFromCanonicalSpecification(
  specification: CanonicalRequirementsSpec,
  current: DesignRequirements,
): DesignRequirements {
  return {
    ...current,
    componentType: specification.component_type ?? '',
    objectives: specification.design_objective ?? '',
    dimensions: {
      length: specification.dimensions.length_mm ?? 0,
      width: specification.dimensions.width_mm ?? 0,
      thickness: specification.dimensions.thickness_mm ?? 0,
      span: specification.dimensions.span_mm ?? 0,
      height: specification.dimensions.height_mm ?? 0,
      flangeWidth: specification.dimensions.flange_width_mm ?? 0,
      webThickness: specification.dimensions.web_thickness_mm ?? 0,
      flangeThickness: specification.dimensions.flange_thickness_mm ?? 0,
    },
    operatingConditions: specification.operating_conditions ?? '',
    materialPreference: specification.material_preference ?? '',
    appliedLoad: specification.applied_load_kn ?? 0,
    maxAllowableStress: specification.max_allowable_stress_mpa ?? 0,
    maxWeight: specification.max_weight_kg ?? 0,
    performanceRequirements: specification.performance_requirements ?? '',
    manufacturingConstraints: specification.manufacturing_constraints ?? '',
    constraints: specification.other_constraints ?? '',
    canonicalSpec: specification,
  }
}

/**
 * Apply a manual specification edit. The edit is explicitly attributed to the
 * user, invalidates the backend validation version/hash and any active
 * approval, and waits for the backend validation endpoint to re-validate it.
 */
export function updateRequirementsField(
  requirements: DesignRequirements,
  key: RequirementFieldKey,
  rawValue: string | number,
): DesignRequirements {
  const value = isNumericRequirementField(key)
    ? parseNumericInput(rawValue)
    : String(rawValue)

  const patched = setRequirementFieldValue(requirements, key, value)
  const hasValue =
    typeof value === 'number'
      ? Number.isFinite(value) && value !== 0
      : value.trim().length > 0
  const fieldStates = {
    ...(requirements.fieldStates ?? {}),
    [key]: {
      provenance: hasValue ? ('user_provided' as const) : ('missing' as const),
      validation: 'unvalidated' as const,
      note: null,
    },
  }
  const withStates: DesignRequirements = { ...patched, fieldStates }
  return {
    ...withStates,
    fieldStates: normalizedFieldStates(withStates),
    canonicalSpec: canonicalSpecificationFromRequirements(withStates),
    specHash: undefined,
    approvedSpecHash: undefined,
    approvedAt: undefined,
    approvedMode: undefined,
    readyForApproval: false,
    validationIssues: [],
    conflicts: [],
    clarificationQuestions: [],
    missingCriticalFields: [],
    missingOptionalFields: [],
    approvalSummary: undefined,
    lastValidatedAt: undefined,
    lastAssistantError: null,
  }
}

export function updateProjectRequirementsField(
  project: DesignProject,
  key: RequirementFieldKey,
  rawValue: string | number,
): DesignProject {
  const requirements = updateRequirementsField(project.requirements, key, rawValue)
  return {
    ...project,
    componentType:
      key === 'component_type' ? requirements.componentType : project.componentType,
    requirements,
  }
}

/**
 * Changing the mode changes the specification's semantics and canonical hash,
 * so any prior validation version or approval is invalidated.
 */
export function updateDesignMode(
  requirements: DesignRequirements,
  mode: DesignMode,
): DesignRequirements {
  if (designModeOf(requirements) === mode) return requirements
  return {
    ...requirements,
    designMode: mode,
    specHash: undefined,
    approvedSpecHash: undefined,
    approvedAt: undefined,
    approvedMode: undefined,
    readyForApproval: false,
    validationIssues: [],
    conflicts: [],
    clarificationQuestions: [],
    missingCriticalFields: [],
    missingOptionalFields: [],
    approvalSummary: undefined,
    lastValidatedAt: undefined,
    lastAssistantError: null,
  }
}

/**
 * Apply a validated backend requirements state to the project. The backend is
 * the source of truth for canonical values, provenance, validation, conflicts,
 * clarification questions, approval summary and the exact spec hash.
 */
export function applyRequirementsState(
  project: DesignProject,
  response: RequirementsStateResponse,
  now: Date = new Date(),
): DesignProject {
  const previous = project.requirements
  const previousMode = previous.approvedMode ?? designModeOf(previous)
  const approvalStillCurrent =
    Boolean(previous.approvedSpecHash) &&
    previous.approvedSpecHash === response.spec_hash &&
    previousMode === response.mode

  const base = requirementsFromCanonicalSpecification(response.specification, previous)
  const withState: DesignRequirements = {
    ...base,
    designMode: response.mode,
    fieldStates: response.field_states ?? {},
    specHash: response.spec_hash,
    approvedSpecHash: approvalStillCurrent ? previous.approvedSpecHash : undefined,
    approvedAt: approvalStillCurrent ? previous.approvedAt : undefined,
    approvedMode: approvalStillCurrent ? previous.approvedMode : undefined,
    validationIssues: response.validation_issues,
    conflicts: response.conflicts,
    clarificationQuestions: response.clarification_questions,
    missingCriticalFields: response.missing_critical_fields,
    missingOptionalFields: response.missing_optional_fields,
    approvalSummary: response.approval_summary,
    readyForApproval: response.ready_for_approval,
    lastValidatedAt: now.toISOString(),
    lastAssistantError: null,
  }
  const requirements: DesignRequirements = {
    ...withState,
    fieldStates: normalizedFieldStates(withState),
  }

  return {
    ...project,
    componentType: requirements.componentType,
    requirements,
  }
}

export class RequirementsApprovalError extends Error {
  constructor(message: string) {
    super(message)
    this.name = 'RequirementsApprovalError'
  }
}

export function canApproveRequirements(requirements: DesignRequirements): {
  allowed: boolean
  reason?: string
} {
  if (!requirements.specHash) {
    return {
      allowed: false,
      reason: 'Validate the current requirements before approving this version.',
    }
  }
  if (requirements.readyForApproval !== true) {
    return {
      allowed: false,
      reason:
        'Resolve missing required fields, conflicts, and validation errors before approving.',
    }
  }
  return { allowed: true }
}

export function isApprovalCurrent(requirements: DesignRequirements): boolean {
  if (!requirements.specHash || !requirements.approvedSpecHash) return false
  if (requirements.approvedSpecHash !== requirements.specHash) return false
  const approvedMode = requirements.approvedMode ?? designModeOf(requirements)
  return approvedMode === designModeOf(requirements)
}

/**
 * Drop the active approval when the backend rejects the submitted version or
 * snapshot. Approval history is kept for audit, but the current specification
 * must be re-validated (and explicitly re-approved) before another launch.
 */
export function invalidateRequirementsApproval(
  requirements: DesignRequirements,
  options: { clearSpecHash?: boolean } = {},
): DesignRequirements {
  return {
    ...requirements,
    specHash: options.clearSpecHash ? undefined : requirements.specHash,
    approvedSpecHash: undefined,
    approvedAt: undefined,
    approvedMode: undefined,
    readyForApproval: false,
  }
}

/**
 * Record explicit user approval for the exact currently validated spec hash.
 * Never auto-approves and never approves an unvalidated local edit.
 */
export function approveRequirementsVersion(
  project: DesignProject,
  now: Date = new Date(),
): DesignProject {
  const requirements = project.requirements
  const check = canApproveRequirements(requirements)
  if (!check.allowed) {
    throw new RequirementsApprovalError(
      check.reason ?? 'Requirements are not ready for approval.',
    )
  }
  const specHash = requirements.specHash as string
  const mode = designModeOf(requirements)
  const approvedAt = now.toISOString()
  const approvals: RequirementsApprovalRecord[] = [...(requirements.approvals ?? [])]
  const existingIndex = approvals.findIndex(
    (item) => item.specHash === specHash && item.mode === mode,
  )
  if (existingIndex >= 0) {
    approvals[existingIndex] = { ...approvals[existingIndex], approvedAt }
  } else {
    approvals.push({ specHash, mode, approvedAt })
  }
  return {
    ...project,
    requirements: {
      ...requirements,
      approvedSpecHash: specHash,
      approvedAt,
      approvedMode: mode,
      approvals,
    },
  }
}

export function linkApprovalExecution(
  project: DesignProject,
  executionId: string,
): DesignProject {
  const requirements = project.requirements
  if (!requirements.approvedSpecHash) return project
  const mode = requirements.approvedMode ?? designModeOf(requirements)
  const approvals = (requirements.approvals ?? []).map((item) =>
    item.specHash === requirements.approvedSpecHash && item.mode === mode
      ? { ...item, executionId }
      : item,
  )
  return {
    ...project,
    requirements: { ...requirements, approvals },
  }
}

export function buildRequirementsChatRequest(
  project: DesignProject,
  conversation: ConversationMessage[],
): RequirementsChatRequest {
  const requirements = project.requirements
  const turns = conversation
    .filter((message) => message.content.trim().length > 0)
    .slice(-80)
    .map((message) => ({
      role: message.role,
      content: message.content.trim(),
    }))

  return {
    mode: designModeOf(requirements),
    conversation: turns,
    specification: canonicalSpecificationFromRequirements(requirements),
    field_states: normalizedFieldStates(requirements),
    project_name: project.name.trim() || null,
    images: requirements.images.map((image) => {
      const match = /^data:(image\/(?:jpeg|png|webp));base64,([A-Za-z0-9+/=]+)$/.exec(image.dataUrl)
      if (!match) throw new Error(`Attached image "${image.name}" is not a supported image format.`)
      return {
        name: image.name,
        mime_type: match[1] as 'image/jpeg' | 'image/png' | 'image/webp',
        data_base64: match[2],
      }
    }),
  }
}

export function buildRequirementsValidateRequest(
  project: DesignProject,
): RequirementsValidateRequest {
  const requirements = project.requirements
  return {
    mode: designModeOf(requirements),
    specification: canonicalSpecificationFromRequirements(requirements),
    field_states: normalizedFieldStates(requirements),
    project_name: project.name.trim() || null,
  }
}

export function updateConversationMessage(
  conversation: ConversationMessage[],
  messageId: string,
  patch: Partial<ConversationMessage>,
): ConversationMessage[] {
  return conversation.map((message) =>
    message.id === messageId ? { ...message, ...patch } : message,
  )
}

export function requirementIssuesForField(
  requirements: DesignRequirements,
  key: RequirementFieldKey,
): RequirementValidationIssue[] {
  return (requirements.validationIssues ?? []).filter(
    (issue) => issue.field === key,
  )
}

export function requirementConflictsForField(
  requirements: DesignRequirements,
  key: RequirementFieldKey,
): RequirementConflict[] {
  return (requirements.conflicts ?? []).filter(
    (conflict) => conflict.field === key,
  )
}

export function shortSpecHash(specHash: string | undefined): string {
  return specHash ? specHash.slice(0, 10) : ''
}

export function nextClarificationQuestion(
  questions: RequirementClarificationQuestion[] | undefined,
): RequirementClarificationQuestion | undefined {
  if (!questions || questions.length === 0) return undefined
  return [...questions].sort((a, b) => a.priority - b.priority)[0]
}
