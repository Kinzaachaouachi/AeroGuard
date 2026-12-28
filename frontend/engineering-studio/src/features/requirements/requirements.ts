import type { DesignRequirements, Dimensions } from '../../types'

export const COMPONENT_TYPES = [
  'Wing rib',
  'Spar beam',
  'Fuselage frame',
  'Engine mount',
  'Landing gear bracket',
  'Control surface hinge',
  'Bulkhead',
]

export const MATERIAL_OPTIONS = [
  'Aluminum 7075-T6',
  'Aluminum 2024-T3',
  'Carbon Fiber Composite',
  'Titanium Ti-6Al-4V',
  'Steel 4340',
]

export function emptyDimensions(): Dimensions {
  return { length: 0, width: 0, thickness: 0, span: 0 }
}

export function emptyRequirements(): DesignRequirements {
  return {
    description: '',
    componentType: '',
    objectives: '',
    operatingConditions: '',
    performanceRequirements: '',
    constraints: '',
    images: [],
    dimensions: emptyDimensions(),
    materialPreference: '',
    appliedLoad: 0,
    maxAllowableStress: 0,
    maxWeight: 0,
    manufacturingConstraints: '',
    designMode: 'strict',
    fieldStates: {},
    approvals: [],
    validationIssues: [],
    conflicts: [],
    clarificationQuestions: [],
    missingCriticalFields: [],
    missingOptionalFields: [],
    lastAssistantError: null,
  }
}

export interface RequirementCheck {
  key: string
  label: string
  complete: boolean
  prompt: string
}

export function requirementChecks(req: DesignRequirements): RequirementCheck[] {
  return [
    {
      key: 'componentType',
      label: 'Component type',
      complete: req.componentType.trim().length > 0,
      prompt: 'Which aircraft component are we designing? For example: a wing rib, spar beam or engine mount.',
    },
    {
      key: 'objectives',
      label: 'Design objective',
      complete: req.objectives.trim().length > 0,
      prompt: 'What is the primary design objective — minimum weight, maximum stiffness, or a balanced trade-off?',
    },
    {
      key: 'operatingConditions',
      label: 'Operating conditions',
      complete: req.operatingConditions.trim().length > 0,
      prompt: 'Describe the operating conditions: flight phase, load factor, temperature and vibration environment.',
    },
    {
      key: 'dimensions',
      label: 'Envelope dimensions',
      complete: req.dimensions.length > 0 && req.dimensions.width > 0,
      prompt: 'Please provide the envelope dimensions (length and width, in millimetres) in the Specifications tab.',
    },
    {
      key: 'material',
      label: 'Material preference',
      complete: req.materialPreference.trim().length > 0,
      prompt: 'Do you have a preferred material, or should the Materials Agent evaluate candidates?',
    },
    {
      key: 'appliedLoad',
      label: 'Applied load',
      complete: req.appliedLoad > 0,
      prompt: 'What is the maximum applied load the component must carry, in kilonewtons?',
    },
    {
      key: 'maxAllowableStress',
      label: 'Allowable stress',
      complete: req.maxAllowableStress > 0,
      prompt: 'What is the maximum allowable stress (MPa) for this component?',
    },
    {
      key: 'maxWeight',
      label: 'Weight constraint',
      complete: req.maxWeight > 0,
      prompt: 'Is there a maximum weight target? Enter it in kilograms in the Specifications tab.',
    },
    {
      key: 'constraints',
      label: 'Constraints',
      complete: req.constraints.trim().length > 0 || req.manufacturingConstraints.trim().length > 0,
      prompt: 'Are there manufacturing or installation constraints I should record?',
    },
  ]
}

export function completeness(req: DesignRequirements): number {
  const checks = requirementChecks(req)
  const complete = checks.filter((c) => c.complete).length
  return Math.round((complete / checks.length) * 100)
}

export function requirementsReady(req: DesignRequirements): boolean {
  return completeness(req) >= 70
}

export function summarizeRequirements(req: DesignRequirements): string {
  const dims = req.dimensions
  const dimensionText =
    dims.length > 0 || dims.width > 0
      ? `${dims.length} × ${dims.width} × ${dims.thickness} mm envelope`
      : 'envelope dimensions to be confirmed'
  return [
    `Component: ${req.componentType || 'not specified'}`,
    `Objective: ${req.objectives || 'not specified'}`,
    `Envelope: ${dimensionText}`,
    `Material: ${req.materialPreference || 'to be evaluated'}`,
    `Load: ${req.appliedLoad || '—'} kN / allowable stress: ${req.maxAllowableStress || '—'} MPa`,
    `Weight ceiling: ${req.maxWeight || '—'} kg`,
    `Conditions: ${req.operatingConditions || 'not specified'}`,
    `Constraints: ${req.constraints || req.manufacturingConstraints || 'none recorded'}`,
  ].join('\n')
}
