import type { Agent, AgentEventLevel, DesignRequirements } from '../../types'

export interface AgentDefinition {
  id: string
  name: string
  shortName: string
  description: string
}

export const AGENT_DEFINITIONS: AgentDefinition[] = [
  {
    id: 'requirements',
    name: 'Requirements Agent',
    shortName: 'REQ',
    description: 'Normalizes and validates the engineering brief',
  },
  {
    id: 'rag',
    name: 'Knowledge Retrieval',
    shortName: 'RAG',
    description: 'Retrieves relevant structural engineering references',
  },
  {
    id: 'structures',
    name: 'Structures Agent',
    shortName: 'STR',
    description: 'Defines load cases and performs preliminary analysis',
  },
  {
    id: 'aero',
    name: 'Aerodynamics Agent',
    shortName: 'AERO',
    description: 'Estimates pressure distribution and drag impact',
  },
  {
    id: 'materials',
    name: 'Materials Agent',
    shortName: 'MAT',
    description: 'Screens candidate materials against requirements',
  },
  {
    id: 'optimization',
    name: 'Optimization Agent',
    shortName: 'OPT',
    description: 'Runs topology and sizing optimization',
  },
  {
    id: 'validation',
    name: 'Validation Agent',
    shortName: 'VAL',
    description: 'Checks constraints and validates the final design',
  },
]

/** Engineering agents reported by the orchestration backend. */
export const BACKEND_AGENT_DEFINITIONS: AgentDefinition[] = [
  {
    id: 'requirements',
    name: 'Requirements Agent',
    shortName: 'REQ',
    description: 'Normalizes and validates the engineering brief',
  },
  {
    id: 'geometry',
    name: 'Geometry Agent',
    shortName: 'GEO',
    description: 'Builds the canonical geometry plan and CAD artifacts',
  },
  {
    id: 'aerodynamics',
    name: 'Aerodynamics Agent',
    shortName: 'AERO',
    description: 'Estimates aerodynamic loads and coefficients',
  },
  {
    id: 'structures',
    name: 'Structures Agent',
    shortName: 'STR',
    description: 'Defines load cases and performs preliminary analysis',
  },
  {
    id: 'materials',
    name: 'Materials Agent',
    shortName: 'MAT',
    description: 'Screens candidate materials against requirements',
  },
  {
    id: 'optimization',
    name: 'Optimization Agent',
    shortName: 'OPT',
    description: 'Compares candidate designs against objectives',
  },
  {
    id: 'validation',
    name: 'Validation Agent',
    shortName: 'VAL',
    description: 'Checks constraints and validates the final design',
  },
]

function agentsFromDefinitions(definitions: AgentDefinition[]): Agent[] {
  return definitions.map((definition) => ({
    id: definition.id,
    name: definition.name,
    shortName: definition.shortName,
    description: definition.description,
    status: 'pending',
    activity: 'Queued',
    findings: [],
  }))
}

export function createInitialAgents(): Agent[] {
  return agentsFromDefinitions(AGENT_DEFINITIONS)
}

export function createBackendAgents(): Agent[] {
  return agentsFromDefinitions(BACKEND_AGENT_DEFINITIONS)
}

export interface WorkflowTick {
  agentId: string
  phase: 'start' | 'complete'
  activity: string
  event: string
  level: AgentEventLevel
  findings?: string[]
  output?: string
}

export function buildWorkflowTicks(req: DesignRequirements): WorkflowTick[] {
  const component = req.componentType || 'component'
  const load = req.appliedLoad || 42
  const stress = req.maxAllowableStress || 280
  const material = req.materialPreference || 'Aluminum 7075-T6'
  const weight = req.maxWeight || 15

  const ticks: WorkflowTick[] = [
    {
      agentId: 'requirements',
      phase: 'start',
      activity: 'Parsing design brief',
      event: 'Requirements Agent started requirements normalization',
      level: 'agent',
    },
    {
      agentId: 'requirements',
      phase: 'complete',
      activity: 'Brief normalized',
      event: `Requirements Agent completed normalization — ${component} brief validated against 9 fields`,
      level: 'success',
      findings: [
        `Component class resolved: ${component}`,
        `Design objective: ${req.objectives || 'balanced mass–stiffness trade-off'}`,
        `All mandatory numerical constraints present`,
      ],
      output: `Normalized brief for ${component}. Load case ${load} kN, allowable stress ${stress} MPa, mass ceiling ${weight} kg. No conflicting requirements detected.`,
    },
    {
      agentId: 'rag',
      phase: 'start',
      activity: 'Querying engineering corpus',
      event: 'RAG retrieved relevant structural engineering references',
      level: 'agent',
    },
    {
      agentId: 'rag',
      phase: 'complete',
      activity: 'Sources ranked',
      event: 'Knowledge Retrieval ranked 24 sources — 6 high-confidence references selected',
      level: 'success',
      findings: [
        'MIL-HDBK-5 material allowables (primary source)',
        'FAA AC 25.571 damage tolerance guidance',
        'AIAA topology optimization survey, 2023',
      ],
      output: 'Retrieved 24 candidate documents; 6 passed relevance threshold. Citations attached to the design record.',
    },
    {
      agentId: 'structures',
      phase: 'start',
      activity: 'Establishing load cases',
      event: 'Structures Agent established preliminary load cases',
      level: 'agent',
    },
    {
      agentId: 'structures',
      phase: 'complete',
      activity: 'Load cases solved',
      event: `Structures Agent solved 4 load cases — peak root bending ${load} kN`,
      level: 'success',
      findings: [
        `Limit load: ${load} kN ultimate, 1.5× safety factor applied`,
        'Critical load path identified at the spar-to-rib interface',
        'Preliminary stress field converged in 38 iterations',
      ],
      output: `Linear static analysis complete. Peak von Mises stress before optimization: ${Math.round(stress * 1.42)} MPa. Stiffness margin low in the upper cap region.`,
    },
    {
      agentId: 'aero',
      phase: 'start',
      activity: 'Estimating pressure field',
      event: 'Aerodynamics Agent started surface pressure estimation',
      level: 'agent',
    },
    {
      agentId: 'aero',
      phase: 'complete',
      activity: 'Pressure field mapped',
      event: 'Aerodynamics Agent mapped pressure distribution onto the structural mesh',
      level: 'success',
      findings: [
        'Cruise Cp distribution applied to upper and lower surfaces',
        'Estimated profile drag contribution within expected envelope',
        'No adverse aeroelastic coupling detected at design speed',
      ],
      output: 'Surface pressures transferred to the structural solver. Aeroelastic check passed with adequate flutter margin.',
    },
    {
      agentId: 'materials',
      phase: 'start',
      activity: 'Screening candidate materials',
      event: `Materials Agent evaluated 5 candidates against ${material}`,
      level: 'agent',
    },
    {
      agentId: 'materials',
      phase: 'complete',
      activity: 'Material selected',
      event: `Materials Agent selected ${material} as the leading candidate`,
      level: 'success',
      findings: [
        `${material}: highest strength-to-weight ratio among candidates`,
        'Fatigue allowance verified for 60,000 flight cycles',
        'Galvanic corrosion risk low with the selected fastener system',
      ],
      output: `Selected ${material}. Yield strength and fracture toughness exceed the ${stress} MPa design allowable with margin.`,
    },
    {
      agentId: 'optimization',
      phase: 'start',
      activity: 'Running topology optimization',
      event: 'Optimization Agent started structural optimization',
      level: 'agent',
    },
    {
      agentId: 'optimization',
      phase: 'complete',
      activity: 'Optimum converged',
      event: 'Optimization Agent converged after 86 iterations — mass reduced by 18.4%',
      level: 'success',
      findings: [
        'Lightening holes resized and redistributed',
        'Spar web thickness reduced where stress margins allowed',
        'Mass target met without violating the stress constraint',
      ],
      output: `Converged design mass ${Math.round(weight * 0.82 * 10) / 10} kg versus ${weight} kg baseline. Peak stress ${Math.round(stress * 0.89)} MPa.`,
    },
    {
      agentId: 'validation',
      phase: 'start',
      activity: 'Validating constraints',
      event: 'Validation Agent checked design constraints',
      level: 'agent',
    },
    {
      agentId: 'validation',
      phase: 'complete',
      activity: 'Design validated',
      event: 'Validation Agent passed 8 of 9 checks — design cleared for results',
      level: 'success',
      findings: [
        'Stress, deflection and buckling checks passed',
        'Mass below the specified ceiling',
        'One advisory: manufacturing tolerance review recommended',
      ],
      output: 'Design validated. All hard constraints satisfied; one non-blocking advisory recorded for the manufacturing review.',
    },
  ]

  return ticks
}

export const TICK_DURATION_MS = 1150
