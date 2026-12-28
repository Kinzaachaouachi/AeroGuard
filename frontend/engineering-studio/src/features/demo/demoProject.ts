import type { DesignProject } from '../../types'
import { createInitialAgents } from '../agents/workflow'

/**
 * Stable id for the seeded demo project. It deliberately does NOT start with
 * 'demo-' so workspaceStore's legacy-demo cleanup leaves it alone, and it is
 * special-cased in loadProjects so its full results, model, conversation and
 * events are preserved instead of being stripped.
 */
export const DEMO_PROJECT_ID = 'proj-demo-wing-rib-a12'

const NOW = new Date('2026-12-09T09:00:00.000Z').toISOString()

const requirements = {
  description:
    'Design a wing rib for a small UAV, section A12. The rib must carry a 2.5 kN applied load at the 2.5 g limit case, keep tip deflection below 2 mm, stay under a 1.2 kg mass ceiling, and interface with the existing spar fittings.',
  componentType: 'Wing rib',
  objectives: 'Minimize mass while keeping peak stress below the 250 MPa allowable and tip deflection under 2 mm at the limit load.',
  operatingConditions: 'Cruise at 35,000 ft, 2.5 g limit load, −55 °C to +50 °C temperature range.',
  performanceRequirements: 'Tip deflection below 2 mm at limit load; peak von Mises stress below 250 MPa; mass below 1.2 kg.',
  constraints: 'Must interface with existing spar fittings; CNC machined with minimum 3 mm internal radius.',
  images: [],
  dimensions: { length: 300, width: 120, thickness: 5, span: 250 },
  materialPreference: 'Aluminum 7075-T6',
  appliedLoad: 2.5,
  maxAllowableStress: 250,
  maxWeight: 1.2,
  manufacturingConstraints: 'CNC machined, minimum 3 mm internal radius, primer and paint finish.',
  confirmedAt: NOW,
}

const finalResult = {
  original_user_request: requirements.description,
  design_objective: requirements.objectives,
  explicit_requirements: [
    'Carry a 2.5 kN applied load at the 2.5 g limit case',
    'Tip deflection below 2 mm at limit load',
    'Peak von Mises stress below 250 MPa',
    'Mass below 1.2 kg',
    'Interface with existing spar fittings',
  ],
  numerical_parameters: [
    { name: 'Applied load', value: '2.5', unit: 'kN', source_text: 'Applied load: 2.5 kN' },
    { name: 'Limit load factor', value: '2.5', unit: 'g', source_text: 'Operating conditions: 2.5 g limit load' },
    { name: 'Maximum tip deflection', value: '2', unit: 'mm', source_text: 'Tip deflection below 2 mm at limit load' },
    { name: 'Maximum allowable stress', value: '250', unit: 'MPa', source_text: 'Maximum allowable stress: 250 MPa' },
    { name: 'Maximum weight', value: '1.2', unit: 'kg', source_text: 'Maximum weight: 1.2 kg' },
  ],
  constraints_and_limitations: [
    'CNC machined with a minimum 3 mm internal radius',
    'Must interface with existing spar fittings',
    'Temperature range −55 °C to +50 °C',
  ],
  available_specifications: [
    'Preferred material: Aluminum 7075-T6',
    'Envelope: 300 × 120 × 5 mm, span 250 mm',
    'Operating conditions: Cruise at 35,000 ft, 2.5 g limit load, −55 °C to +50 °C',
  ],
  assumptions: [
    'Limit load is the design ultimate case applied at the rib root.',
    'Tip deflection is an elastic limit under the 2.5 g case, not a failure criterion.',
  ],
  missing_information: [],
  inconsistencies: [],
  ambiguities: [],
  clarification_questions: [],
  completeness_status: 'sufficiently_specified',
  requirements_readiness: 'ready',
  knowledge_retrieval_status: 'succeeded',
  knowledge_references: [
    {
      retrieval_status: 'succeeded',
      response: {
        passages: [
          { filename: 'MIL-HDBK-5J.pdf', excerpt: 'Aluminum 7075-T6 allowable stresses for aerospace structures.' },
          { filename: 'FAA_AC_25.571.pdf', excerpt: 'Damage tolerance and evaluation guidelines for primary structure.' },
        ],
        abstained: false,
      },
      citations: [
        { citation_id: 'cite-001', filename: 'MIL-HDBK-5J.pdf', page_start: 12, page_end: 14, excerpt: '7075-T6 tensile allowable: 572 MPa.' },
        { citation_id: 'cite-002', filename: 'FAA_AC_25.571.pdf', page_start: 7, page_end: 9, excerpt: 'Limit load factor application for wing structure.' },
      ],
    },
  ],
  agent_results: [
    {
      task_id: 'task-req-001',
      agent: 'requirements',
      status: 'completed',
      findings: [],
      structured_findings: [],
      evidence: [],
      numerical_results: [],
      readiness_status: 'ready',
      tool_execution_refs: [],
      assumptions: [],
      limitations: [],
      unresolved_questions: [],
      recommended_next_action: 'Proceed to structural and aerodynamic assessment.',
    },
    {
      task_id: 'task-val-001',
      agent: 'validation',
      status: 'completed',
      findings: [],
      structured_findings: [],
      evidence: [],
      numerical_results: [],
      readiness_status: null,
      tool_execution_refs: [],
      assumptions: [],
      limitations: [],
      unresolved_questions: [],
      recommended_next_action: null,
    },
  ],
  completeness_review: {
    sufficiently_specified: true,
    critical_missing_information: [],
    optional_missing_information: [],
    inconsistencies: [],
    clarification_questions: [],
    summary: 'The brief is sufficiently specified. All mandatory numerical constraints and the spar interface requirement are present.',
  },
  errors: [],
  degraded: false,
}

const results = {
  generatedAt: NOW,
  overview: {
    componentName: 'Wing Rib — Section A12',
    objective: 'Minimize mass while staying below 250 MPa allowable stress and 2 mm tip deflection',
    material: 'Aluminum 7075-T6',
    configuration: 'Stiffened rib with spar openings, lightening holes and cap flange',
  },
  metrics: {
    mass: 0.94,
    massUnit: 'kg',
    maxStress: 187,
    stressUnit: 'MPa',
    maxDeformation: 1.4,
    deformationUnit: 'mm',
    safetyFactor: 1.34,
    improvement: 18.4,
  },
  optimizationProgress: [
    { iteration: 1, mass: 1.15, stress: 240, objective: 1.15 },
    { iteration: 10, mass: 1.06, stress: 218, objective: 1.06 },
    { iteration: 25, mass: 1.01, stress: 205, objective: 1.01 },
    { iteration: 50, mass: 0.97, stress: 194, objective: 0.97 },
    { iteration: 75, mass: 0.95, stress: 189, objective: 0.95 },
    { iteration: 86, mass: 0.94, stress: 187, objective: 0.94 },
  ],
  comparison: [
    { metric: 'Mass (kg)', before: 1.15, after: 0.94, unit: 'kg' },
    { metric: 'Peak stress (MPa)', before: 240, after: 187, unit: 'MPa' },
    { metric: 'Tip deflection (mm)', before: 1.9, after: 1.4, unit: 'mm' },
    { metric: 'Safety factor', before: 1.04, after: 1.34, unit: '—' },
  ],
  validation: [
    { label: 'Stress below allowable', status: 'pass' as const, detail: '187 MPa < 250 MPa allowable (75% utilization).' },
    { label: 'Deflection below limit', status: 'pass' as const, detail: '1.4 mm < 2 mm limit at 2.5 g.' },
    { label: 'Mass below ceiling', status: 'pass' as const, detail: '0.94 kg < 1.2 kg ceiling (18.4% reduction).' },
    { label: 'Safety factor adequate', status: 'pass' as const, detail: '1.34 against limit load.' },
    { label: 'Manufacturing tolerance', status: 'warning' as const, detail: 'Review 3 mm internal radius machinability at spar interface.' },
  ],
  references: [
    { id: 'ref-001', title: 'MIL-HDBK-5J — Metallic Materials Properties', source: 'U.S. Department of Defense', type: 'Standard', year: 2003 },
    { id: 'ref-002', title: 'FAA AC 25.571 — Damage Tolerance', source: 'Federal Aviation Administration', type: 'Design Guideline', year: 2016 },
    { id: 'ref-003', title: 'AIAA Topology Optimization Survey 2023', source: 'American Institute of Aeronautics and Astronautics', type: 'Research Paper', year: 2023 },
  ],
  optimizedDimensions: { length: 300, width: 120, thickness: 4.6, span: 250 },
  materialProperties: [
    { property: 'Alloy', value: 'Aluminum 7075-T6' },
    { property: 'Yield strength', value: '503 MPa' },
    { property: 'Ultimate tensile strength', value: '572 MPa' },
    { property: 'Density', value: '2.81 g/cm³' },
    { property: 'Elastic modulus', value: '71.7 GPa' },
  ],
  configurationNotes: [
    'Lightening holes resized and redistributed to reduce mass without violating stress margins.',
    'Spar web thickness reduced in low-stress regions adjacent to the cap flange.',
    'Fastener pattern retained at the existing spar interface locations.',
  ],
}

const model = {
  componentName: 'Wing Rib — Section A12',
  material: 'Aluminum 7075-T6',
  dimensions: { length: 300, width: 120, thickness: 4.6, span: 250 },
  displayMode: 'solid' as const,
  showGrid: true,
  showAxes: true,
  features: [
    { id: 'outer-profile', name: 'Outer profile', type: 'Sketch', visible: true },
    { id: 'spar-openings', name: 'Spar openings', type: 'Cutout', visible: true },
    { id: 'lightening-holes', name: 'Lightening holes', type: 'Cutout', visible: true },
    { id: 'cap-flange', name: 'Cap flange', type: 'Structural feature', visible: true },
    { id: 'fastener-pattern', name: 'Fastener pattern', type: 'Detail', visible: true },
    { id: 'stiffener-ribs', name: 'Stiffener ribs', type: 'Structural feature', visible: false },
  ],
}

const agents = createInitialAgents().map((agent) => {
  const completed = {
    ...agent,
    status: 'completed' as const,
    activity: 'Completed',
    completedAt: NOW,
  }
  switch (agent.id) {
    case 'requirements':
      return { ...completed, findings: ['Component class resolved: Wing rib', 'All mandatory numerical constraints present', 'Spar interface requirement recorded'] }
    case 'rag':
      return { ...completed, findings: ['MIL-HDBK-5J material allowables (primary source)', 'FAA AC 25.571 damage tolerance guidance', 'AIAA topology optimization survey, 2023'], knowledgeRetrievalStatus: 'succeeded' as const }
    case 'structures':
      return { ...completed, findings: ['Limit load: 2.5 kN ultimate, 1.5× safety factor applied', 'Critical load path at spar-to-rib interface', 'Stress field converged in 38 iterations'] }
    case 'aero':
      return { ...completed, findings: ['Cruise Cp distribution applied to upper and lower surfaces', 'Profile drag within expected envelope', 'No adverse aeroelastic coupling detected'] }
    case 'materials':
      return { ...completed, findings: ['Aluminum 7075-T6: highest strength-to-weight ratio among candidates', 'Fatigue allowance verified for 60,000 flight cycles', 'Galvanic corrosion risk low with selected fastener system'] }
    case 'optimization':
      return { ...completed, findings: ['Lightening holes resized and redistributed', 'Spar web thickness reduced where stress margins allowed', 'Mass target met without violating stress constraint'] }
    case 'validation':
      return { ...completed, findings: ['Stress, deflection and buckling checks passed', 'Mass below the specified ceiling', 'One advisory: manufacturing tolerance review recommended'] }
    default:
      return completed
  }
})

const execution = {
  executionId: 'exec-demo-001',
  submittedAt: NOW,
  status: 'completed' as const,
  lastPolledAt: NOW,
  completedAt: NOW,
  finalResult,
  traceNodes: ['requirements_extraction', 'completeness_review', 'structures', 'aerodynamics', 'materials', 'optimization', 'validation', 'finalize'],
}

export function createDemoProject(): DesignProject {
  return {
    id: DEMO_PROJECT_ID,
    name: 'Wing Rib — Section A12 (Demo)',
    componentType: 'Wing rib',
    stage: 'modeling',
    status: 'Completed',
    createdAt: NOW,
    updatedAt: NOW,
    requirements,
    conversation: [
      { id: 'msg-1', role: 'user', content: 'I need a wing rib for a small UAV, section A12, carrying 2.5 kN at 2.5 g.', timestamp: new Date('2026-12-08T14:00:00.000Z').toISOString() },
      { id: 'msg-2', role: 'assistant', content: 'I\'ve recorded the wing rib brief. To proceed I\'ll need the envelope dimensions, material preference and any constraints such as spar interface or mass ceiling.', timestamp: new Date('2026-12-08T14:00:05.000Z').toISOString(), quickReplies: ['Provide dimensions', 'Set material to Aluminum 7075-T6', 'Add spar interface constraint'] },
      { id: 'msg-3', role: 'user', content: 'Envelope 300 × 120 × 5 mm, span 250 mm. Material Aluminum 7075-T6. Mass ceiling 1.2 kg. Must interface with existing spar fittings.', timestamp: new Date('2026-12-08T14:05:00.000Z').toISOString() },
    ],
    agents,
    events: agents.map((agent, index) => ({
      id: `evt-${index + 1}`,
      agentId: agent.id,
      agentName: agent.name,
      timestamp: agent.completedAt ?? NOW,
      level: 'success' as const,
      message: agent.activity,
    })),
    workflowStep: 8,
    results,
    model,
    executions: [execution],
    activeExecutionId: execution.executionId,
  }
}
