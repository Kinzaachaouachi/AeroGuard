import { createInitialAgents } from '../agents/workflow'
import type { DesignProject, DesignRequirements } from '../../types'
import { emptyRequirements } from './requirements'

export function makeRequirements(
  overrides: Partial<DesignRequirements> = {},
): DesignRequirements {
  const base = emptyRequirements()
  return {
    ...base,
    ...overrides,
    dimensions: { ...base.dimensions, ...(overrides.dimensions ?? {}) },
  }
}

export function makeProject(overrides: Partial<DesignProject> = {}): DesignProject {
  const now = new Date().toISOString()
  const requirements = makeRequirements({
    description:
      'Design a wing rib for 2.5 kN applied load with a 150 mm envelope length.',
    componentType: 'Wing rib',
    objectives: 'Minimize weight',
    operatingConditions: 'Cruise at 35,000 ft and 2.5g limit load',
    performanceRequirements: 'Tip deflection below 2 mm at limit load',
    constraints: 'Must interface with existing spar fittings',
    dimensions: { length: 150, width: 60, thickness: 3, span: 0 },
    materialPreference: 'Aluminum 7075-T6',
    appliedLoad: 2.5,
    maxAllowableStress: 300,
    maxWeight: 1.2,
    manufacturingConstraints: 'CNC machined with a minimum 3 mm internal radius',
  })

  const project: DesignProject = {
    id: 'proj-test-001',
    name: 'Wing Rib — Section A12',
    componentType: 'Wing rib',
    stage: 'requirements',
    status: 'Requirements',
    createdAt: now,
    updatedAt: now,
    requirements,
    conversation: [],
    agents: createInitialAgents(),
    events: [],
    workflowStep: 0,
    ...overrides,
  }

  if (overrides.requirements) {
    project.requirements = {
      ...requirements,
      ...overrides.requirements,
      dimensions: {
        ...requirements.dimensions,
        ...(overrides.requirements.dimensions ?? {}),
      },
    }
  }

  return project
}
