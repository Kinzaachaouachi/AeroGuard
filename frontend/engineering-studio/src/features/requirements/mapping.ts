import type { CreateExecutionRequest } from '../../services/orchestrationApi'
import type {
  ConversationMessage,
  DesignProject,
  DesignRequirements,
  RequirementsExecutionApproval,
} from '../../types'
import {
  canonicalSpecificationFromRequirements,
  designModeOf,
  isApprovalCurrent,
  normalizedFieldStates,
} from './conversation'

export const MAX_USER_REQUEST_LENGTH = 10_000

export interface RequirementsValidationIssue {
  field: string
  message: string
}

export interface PreparedRequirementsSubmission {
  request: CreateExecutionRequest
  issues: RequirementsValidationIssue[]
  warnings: string[]
  userRequestSource: 'description' | 'conversation' | 'structured'
}

interface NumericalParameterPayload {
  name: string
  value: string
  unit: string
  source_text: string
}

function isPositive(value: number): boolean {
  return Number.isFinite(value) && value > 0
}

function isNonNegative(value: number): boolean {
  return Number.isFinite(value) && value >= 0
}

function userConversationText(conversation: ConversationMessage[]): string {
  return conversation
    .filter((message) => message.role === 'user')
    .map((message) => message.content.trim())
    .filter(Boolean)
    .join('\n\n')
}

function structuredBrief(requirements: DesignRequirements, projectName: string): string {
  const lines: string[] = []
  const component = requirements.componentType.trim() || projectName.trim() || 'aircraft component'
  lines.push(`Design a ${component}.`)

  if (requirements.objectives.trim()) lines.push(`Objective: ${requirements.objectives.trim()}`)
  if (requirements.operatingConditions.trim()) {
    lines.push(`Operating conditions: ${requirements.operatingConditions.trim()}`)
  }
  if (requirements.performanceRequirements.trim()) {
    lines.push(`Performance requirements: ${requirements.performanceRequirements.trim()}`)
  }
  if (requirements.constraints.trim()) lines.push(`Constraints: ${requirements.constraints.trim()}`)
  if (requirements.manufacturingConstraints.trim()) {
    lines.push(`Manufacturing constraints: ${requirements.manufacturingConstraints.trim()}`)
  }
  if (requirements.materialPreference.trim()) {
    lines.push(`Preferred material: ${requirements.materialPreference.trim()}`)
  }

  const dims = requirements.dimensions
  const dimensions = [
    isPositive(dims.length) ? `length ${dims.length} mm` : null,
    isPositive(dims.width) ? `width ${dims.width} mm` : null,
    isPositive(dims.thickness) ? `thickness ${dims.thickness} mm` : null,
    isPositive(dims.span) ? `span ${dims.span} mm` : null,
    isPositive(dims.height ?? 0) ? `section height ${dims.height} mm` : null,
    isPositive(dims.flangeWidth ?? 0) ? `flange width ${dims.flangeWidth} mm` : null,
    isPositive(dims.webThickness ?? 0) ? `web thickness ${dims.webThickness} mm` : null,
    isPositive(dims.flangeThickness ?? 0) ? `flange thickness ${dims.flangeThickness} mm` : null,
  ].filter(Boolean)
  if (dimensions.length > 0) lines.push(`Envelope dimensions: ${dimensions.join(', ')}.`)

  if (isPositive(requirements.appliedLoad)) lines.push(`Applied load: ${requirements.appliedLoad} kN.`)
  if (isPositive(requirements.maxAllowableStress)) {
    lines.push(`Maximum allowable stress: ${requirements.maxAllowableStress} MPa.`)
  }
  if (isPositive(requirements.maxWeight)) lines.push(`Maximum weight: ${requirements.maxWeight} kg.`)

  return lines.join('\n')
}

function selectUserRequest(project: DesignProject): {
  text: string
  source: PreparedRequirementsSubmission['userRequestSource']
  truncatedFrom?: number
} {
  const requirements = project.requirements
  const description = requirements.description.trim()
  if (description) return { text: description, source: 'description' }

  const conversation = userConversationText(project.conversation)
  if (conversation) return { text: conversation, source: 'conversation' }

  return {
    text: structuredBrief(requirements, project.name),
    source: 'structured',
  }
}

function numericalParameters(requirements: DesignRequirements): NumericalParameterPayload[] {
  const dims = requirements.dimensions
  const candidates: Array<[string, number, string]> = [
    ['Applied load', requirements.appliedLoad, 'kN'],
    ['Maximum allowable stress', requirements.maxAllowableStress, 'MPa'],
    ['Maximum weight', requirements.maxWeight, 'kg'],
    ['Envelope length', dims.length, 'mm'],
    ['Envelope width', dims.width, 'mm'],
    ['Envelope thickness', dims.thickness, 'mm'],
    ['Envelope span', dims.span, 'mm'],
    ['Section height', dims.height ?? 0, 'mm'],
    ['Flange width', dims.flangeWidth ?? 0, 'mm'],
    ['Web thickness', dims.webThickness ?? 0, 'mm'],
    ['Flange thickness', dims.flangeThickness ?? 0, 'mm'],
  ]

  return candidates
    .filter(([, value]) => isPositive(value))
    .map(([name, value, unit]) => ({
      name,
      value: String(value),
      unit,
      source_text: `${name}: ${value} ${unit}`,
    }))
}

function explicitRequirements(requirements: DesignRequirements): string[] {
  return requirements.performanceRequirements.trim() ? [requirements.performanceRequirements.trim()] : []
}

function constraintsAndLimitations(requirements: DesignRequirements): string[] {
  return [requirements.constraints.trim(), requirements.manufacturingConstraints.trim()].filter(Boolean)
}

function availableSpecifications(requirements: DesignRequirements): string[] {
  const specifications: string[] = []
  if (requirements.materialPreference.trim()) {
    specifications.push(`Preferred material: ${requirements.materialPreference.trim()}`)
  }

  const dims = requirements.dimensions
  const dimensions = [
    isPositive(dims.length) ? `length ${dims.length} mm` : null,
    isPositive(dims.width) ? `width ${dims.width} mm` : null,
    isPositive(dims.thickness) ? `thickness ${dims.thickness} mm` : null,
    isPositive(dims.span) ? `span ${dims.span} mm` : null,
    isPositive(dims.height ?? 0) ? `section height ${dims.height} mm` : null,
    isPositive(dims.flangeWidth ?? 0) ? `flange width ${dims.flangeWidth} mm` : null,
    isPositive(dims.webThickness ?? 0) ? `web thickness ${dims.webThickness} mm` : null,
    isPositive(dims.flangeThickness ?? 0) ? `flange thickness ${dims.flangeThickness} mm` : null,
  ].filter(Boolean)
  if (dimensions.length > 0) specifications.push(`Envelope: ${dimensions.join(', ')}`)

  if (requirements.operatingConditions.trim()) {
    specifications.push(`Operating conditions: ${requirements.operatingConditions.trim()}`)
  }
  if (requirements.manufacturingConstraints.trim()) {
    specifications.push(`Manufacturing constraints: ${requirements.manufacturingConstraints.trim()}`)
  }
  return specifications
}

function imageMetadata(requirements: DesignRequirements): Array<Record<string, unknown>> {
  return requirements.images.map((image) => ({
    id: image.id,
    name: image.name,
    size: image.size,
    content_included: false,
  }))
}

function validateNumbers(requirements: DesignRequirements): RequirementsValidationIssue[] {
  const issues: RequirementsValidationIssue[] = []
  const dims = requirements.dimensions
  const numericFields: Array<[string, string, number]> = [
    ['dimensions.length', 'Length', dims.length],
    ['dimensions.width', 'Width', dims.width],
    ['dimensions.thickness', 'Thickness', dims.thickness],
    ['dimensions.span', 'Span', dims.span],
    ['dimensions.height', 'Section height', dims.height ?? 0],
    ['dimensions.flange_width', 'Flange width', dims.flangeWidth ?? 0],
    ['dimensions.web_thickness', 'Web thickness', dims.webThickness ?? 0],
    ['dimensions.flange_thickness', 'Flange thickness', dims.flangeThickness ?? 0],
    ['appliedLoad', 'Applied load', requirements.appliedLoad],
    ['maxAllowableStress', 'Maximum allowable stress', requirements.maxAllowableStress],
    ['maxWeight', 'Maximum weight', requirements.maxWeight],
  ]

  for (const [field, label, value] of numericFields) {
    if (!isNonNegative(value)) {
      issues.push({ field, message: `${label} must be a finite, non-negative number.` })
    }
  }
  return issues
}

/**
 * Convert the existing New Design brief into the orchestration request contract.
 *
 * Narrative and numerical fields are preserved. Unspecified numeric fields are
 * represented by zero in the form, so only positive values are transmitted;
 * sending zeros would fabricate engineering data. Image bytes are not sent in
 * this phase, but the project keeps them and a visible warning says so.
 */
export function prepareRequirementsSubmission(project: DesignProject): PreparedRequirementsSubmission {
  const requirements = project.requirements
  const mode = designModeOf(requirements)
  const issues = validateNumbers(requirements)
  const warnings: string[] = []

  // Projects that have entered the validated conversational requirements flow
  // carry a canonical specification. Only a backend-validated version that was
  // explicitly approved may be submitted, and the snapshot is attached so the
  // backend can verify it. Legacy projects without a canonical spec keep their
  // original submission behavior.
  const conversationalFlow = Boolean(
    requirements.canonicalSpec ||
      requirements.specHash ||
      requirements.approvedSpecHash ||
      (requirements.approvals && requirements.approvals.length > 0),
  )
  if (conversationalFlow) {
    if (!requirements.specHash) {
      issues.push({
        field: 'approval',
        message:
          'Validate the current requirements version before submitting to the workflow.',
      })
    } else if (!isApprovalCurrent(requirements)) {
      issues.push({
        field: 'approval',
        message:
          'Approve the exact validated requirements version before submitting; any change after approval requires re-approval.',
      })
    }
  }

  let approval: RequirementsExecutionApproval | undefined
  if (requirements.specHash && isApprovalCurrent(requirements)) {
    const approvedMode = requirements.approvedMode ?? mode
    approval = {
      spec_hash: requirements.specHash,
      mode: approvedMode,
      approved_at: requirements.approvedAt ?? null,
      snapshot: {
        mode: approvedMode,
        specification: canonicalSpecificationFromRequirements(requirements),
        field_states: normalizedFieldStates(requirements),
      },
    }
  }

  if (!requirements.componentType.trim()) {
    issues.push({ field: 'componentType', message: 'Select a component type before submitting requirements.' })
  }

  const conversation = userConversationText(project.conversation)
  if (!requirements.objectives.trim() && !requirements.description.trim() && !conversation) {
    issues.push({
      field: 'objectives',
      message: 'Describe the design objective or add a free-text request before submitting.',
    })
  }

  const selected = selectUserRequest(project)
  let userRequest = selected.text.trim()
  let source = selected.source

  if (userRequest.length > MAX_USER_REQUEST_LENGTH) {
    const fallback = structuredBrief(requirements, project.name).trim()
    if (fallback.length > 0 && fallback.length <= MAX_USER_REQUEST_LENGTH) {
      warnings.push(
        `The original ${selected.source} text exceeded ${MAX_USER_REQUEST_LENGTH} characters; the structured brief was submitted instead.`,
      )
      userRequest = fallback
      source = 'structured'
    } else {
      issues.push({
        field: 'user_request',
        message: `The requirements text exceeds the ${MAX_USER_REQUEST_LENGTH}-character API limit. Shorten the description or conversation.`,
      })
      userRequest = userRequest.slice(0, MAX_USER_REQUEST_LENGTH)
    }
  }

  if (!userRequest) {
    issues.push({ field: 'user_request', message: 'The requirements request must not be empty.' })
  }

  const numerical = numericalParameters(requirements)
  const explicit = explicitRequirements(requirements)
  const constraints = constraintsAndLimitations(requirements)
  const available = availableSpecifications(requirements)
  const assumptions = requirements.approvalSummary?.assumptions ?? []

  const designSpecification: Record<string, unknown> = {
    component_identity: {
      component_type: requirements.componentType.trim(),
      project_name: project.name.trim(),
    },
    design_objective: requirements.objectives.trim(),
    design_mode: mode,
    explicit_requirements: explicit,
    numerical_parameters: numerical,
    constraints_and_limitations: constraints,
    available_specifications: available,
    assumptions: [...assumptions],
  }

  if (approval) {
    designSpecification.requirements_approval = {
      spec_hash: approval.spec_hash,
      mode: approval.mode,
      approved_at: approval.approved_at ?? null,
    }
  }

  if (requirements.operatingConditions.trim()) {
    designSpecification.operating_conditions = {
      description: requirements.operatingConditions.trim(),
    }
  }
  if (requirements.materialPreference.trim()) {
    designSpecification.materials = {
      preference: requirements.materialPreference.trim(),
    }
  }

  const dims = requirements.dimensions
  const dimensions: Record<string, unknown> = {}
  if (isPositive(dims.length)) dimensions.length = { value: dims.length, unit: 'mm' }
  if (isPositive(dims.width)) dimensions.width = { value: dims.width, unit: 'mm' }
  if (isPositive(dims.thickness)) dimensions.thickness = { value: dims.thickness, unit: 'mm' }
  if (isPositive(dims.span)) dimensions.span = { value: dims.span, unit: 'mm' }
  if (isPositive(dims.height ?? 0)) dimensions.height = { value: dims.height, unit: 'mm' }
  if (isPositive(dims.flangeWidth ?? 0)) dimensions.flange_width = { value: dims.flangeWidth, unit: 'mm' }
  if (isPositive(dims.webThickness ?? 0)) dimensions.web_thickness = { value: dims.webThickness, unit: 'mm' }
  if (isPositive(dims.flangeThickness ?? 0)) dimensions.flange_thickness = { value: dims.flangeThickness, unit: 'mm' }
  if (Object.keys(dimensions).length > 0) {
    designSpecification.geometry = { envelope: dimensions }
  }

  if (requirements.images.length > 0) {
    designSpecification.user_images = imageMetadata(requirements)
    warnings.push(
      'Reference images are sent with requirements chat turns; engineering execution stores image metadata only.',
    )
  }
  if (requirements.confirmedAt) {
    designSpecification.confirmed_at = requirements.confirmedAt
  }

  return {
    request: {
      user_request: userRequest,
      design_specification: designSpecification,
      ...(approval ? { approval } : {}),
    },
    issues,
    warnings,
    userRequestSource: source,
  }
}
