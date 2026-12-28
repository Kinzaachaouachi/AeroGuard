import type { CreateExecutionRequest } from '../../services/orchestrationApi'
import type { DesignRequirements } from '../../types'
import { canonicalSpecificationFromRequirements } from './conversation'
import { emptyRequirements } from './requirements'

/** Parse the same request body accepted by POST /api/v1/executions. */
export function parseRequirementsJson(contents: string): CreateExecutionRequest {
  let value: unknown
  try {
    value = JSON.parse(contents)
  } catch {
    throw new Error('The selected file is not valid JSON.')
  }

  if (!value || typeof value !== 'object' || Array.isArray(value)) {
    throw new Error('Requirements JSON must be an object.')
  }

  const request = value as Record<string, unknown>
  if (typeof request.user_request !== 'string' || !request.user_request.trim()) {
    throw new Error('Requirements JSON must include a non-empty user_request string.')
  }
  if (
    request.design_specification !== undefined &&
    (!request.design_specification || typeof request.design_specification !== 'object' || Array.isArray(request.design_specification))
  ) {
    throw new Error('design_specification must be a JSON object when provided.')
  }

  return {
    user_request: request.user_request,
    ...(request.design_specification === undefined
      ? {}
      : { design_specification: request.design_specification as Record<string, unknown> }),
  }
}

export function importedProjectSummary(request: CreateExecutionRequest): {
  name: string
  componentType: string
  objective: string
} {
  const specification = request.design_specification ?? {}
  const identity = specification.component_identity
  const identityObject = identity && typeof identity === 'object' && !Array.isArray(identity)
    ? identity as Record<string, unknown>
    : {}
  const componentType = typeof identityObject.component_type === 'string'
    ? identityObject.component_type
    : typeof identity === 'string' ? identity : ''
  const projectName = typeof identityObject.project_name === 'string' ? identityObject.project_name : ''
  const objective = typeof specification.design_objective === 'string' ? specification.design_objective : ''
  return {
    name: projectName || componentType || 'Imported requirements',
    componentType,
    objective,
  }
}

function asRecord(value: unknown): Record<string, unknown> {
  return value && typeof value === 'object' && !Array.isArray(value)
    ? (value as Record<string, unknown>)
    : {}
}

function asText(value: unknown): string {
  if (typeof value === 'string') return value.trim()
  const record = asRecord(value)
  return typeof record.description === 'string' ? record.description.trim() : ''
}

function asPositiveNumber(value: unknown): number {
  if (typeof value === 'number') return Number.isFinite(value) ? value : 0
  if (typeof value === 'string') {
    const parsed = Number(value.trim())
    return Number.isFinite(parsed) ? parsed : 0
  }
  return 0
}

function asTextList(value: unknown): string[] {
  if (!Array.isArray(value)) return []
  return value
    .map((item) => {
      if (typeof item === 'string') return item.trim()
      const record = asRecord(item)
      return typeof record.value === 'string'
        ? record.value.trim()
        : typeof record.description === 'string'
          ? record.description.trim()
          : ''
    })
    .filter(Boolean)
}

/**
 * Convert an imported execution request into an editable draft. The imported
 * approval (if any) is deliberately discarded: the user must review,
 * validate, and explicitly approve the draft in AeroGuard.
 */
export function importedDraftRequirements(
  request: CreateExecutionRequest,
): { name: string; requirements: DesignRequirements } {
  const specification = asRecord(request.design_specification)
  const identityRaw = specification.component_identity
  const identity = asRecord(identityRaw)
  const componentType =
    typeof identity.component_type === 'string'
      ? identity.component_type.trim()
      : typeof identityRaw === 'string'
        ? identityRaw.trim()
        : ''
  const projectName =
    typeof identity.project_name === 'string' ? identity.project_name.trim() : ''

  const requirements: DesignRequirements = {
    ...emptyRequirements(),
    description: request.user_request.trim(),
    componentType,
    objectives: asText(specification.design_objective),
    operatingConditions: asText(specification.operating_conditions),
    performanceRequirements: asTextList(specification.explicit_requirements).join('\n'),
    constraints: asTextList(specification.constraints_and_limitations).join('\n'),
    manufacturingConstraints: '',
  }

  const materials = asRecord(specification.materials)
  if (typeof materials.preference === 'string') {
    requirements.materialPreference = materials.preference.trim()
  }

  const geometry = asRecord(specification.geometry)
  const envelope = asRecord(geometry.envelope)
  const dimensionMap: Array<[keyof DesignRequirements['dimensions'], unknown]> = [
    ['length', asRecord(envelope.length).value ?? geometry.length_mm],
    ['width', asRecord(envelope.width).value ?? geometry.flange_width_mm],
    ['thickness', asRecord(envelope.thickness).value ?? geometry.web_thickness_mm],
    ['span', asRecord(envelope.span).value],
    ['height', asRecord(envelope.height).value ?? geometry.height_mm],
    ['flangeWidth', asRecord(envelope.flange_width).value ?? geometry.flange_width_mm],
    ['webThickness', asRecord(envelope.web_thickness).value ?? geometry.web_thickness_mm],
    ['flangeThickness', asRecord(envelope.flange_thickness).value ?? geometry.flange_thickness_mm],
  ]
  for (const [key, value] of dimensionMap) {
    const parsed = asPositiveNumber(value)
    if (parsed !== 0) requirements.dimensions[key] = parsed
  }

  if (Array.isArray(specification.numerical_parameters)) {
    for (const item of specification.numerical_parameters) {
      const parameter = asRecord(item)
      const name =
        typeof parameter.name === 'string' ? parameter.name.trim().toLowerCase() : ''
      const value = asPositiveNumber(parameter.value)
      if (!name || value === 0) continue
      if (name.includes('applied load')) requirements.appliedLoad = value
      else if (name.includes('allowable stress')) requirements.maxAllowableStress = value
      else if (name.includes('weight')) requirements.maxWeight = value
      else if (name.includes('flange width')) requirements.dimensions.flangeWidth = value
      else if (name.includes('flange thickness')) requirements.dimensions.flangeThickness = value
      else if (name.includes('web thickness')) requirements.dimensions.webThickness = value
      else if (name.includes('section height')) requirements.dimensions.height = value
      else if (name.includes('length')) requirements.dimensions.length = value
      else if (name.includes('width')) requirements.dimensions.width = value
      else if (name.includes('thickness')) requirements.dimensions.thickness = value
      else if (name.includes('span')) requirements.dimensions.span = value
    }
  }

  // Mark the imported draft as part of the validated conversational flow. Any
  // imported approval was discarded above, so submission stays blocked until
  // the backend validates this draft and the user approves the exact version.
  requirements.canonicalSpec = canonicalSpecificationFromRequirements(requirements)

  return {
    name: projectName || componentType || 'Imported requirements',
    requirements,
  }
}
