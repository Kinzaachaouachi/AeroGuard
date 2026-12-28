export type ProjectStage = 'requirements' | 'workflow' | 'results' | 'modeling'

export type ProjectStatus = 'Draft' | 'Requirements' | 'Optimizing' | 'Results Ready' | 'Completed'

export interface Dimensions {
  length: number
  width: number
  thickness: number
  span: number
  height?: number
  flangeWidth?: number
  webThickness?: number
  flangeThickness?: number
}

export type DesignMode = 'strict' | 'creative'

export type RequirementFieldProvenance =
  | 'user_provided'
  | 'ai_proposed'
  | 'assumed'
  | 'derived'
  | 'missing'

export type RequirementFieldValidation = 'validated' | 'invalid' | 'unvalidated'

export type RequirementFieldKey =
  | 'component_type'
  | 'design_objective'
  | 'dimensions.length'
  | 'dimensions.width'
  | 'dimensions.thickness'
  | 'dimensions.span'
  | 'dimensions.height'
  | 'dimensions.flange_width'
  | 'dimensions.web_thickness'
  | 'dimensions.flange_thickness'
  | 'operating_conditions'
  | 'material_preference'
  | 'applied_load'
  | 'max_allowable_stress'
  | 'max_weight'
  | 'performance_requirements'
  | 'manufacturing_constraints'
  | 'other_constraints'

export interface RequirementFieldState {
  provenance: RequirementFieldProvenance
  validation: RequirementFieldValidation
  note?: string | null
}

export interface CanonicalDimensionsSpec {
  length_mm: number | null
  width_mm: number | null
  thickness_mm: number | null
  span_mm: number | null
  height_mm: number | null
  flange_width_mm: number | null
  web_thickness_mm: number | null
  flange_thickness_mm: number | null
}

/** Canonical requirements JSON accepted and returned by the backend. */
export interface CanonicalRequirementsSpec {
  component_type: string | null
  design_objective: string | null
  dimensions: CanonicalDimensionsSpec
  operating_conditions: string | null
  material_preference: string | null
  applied_load_kn: number | null
  max_allowable_stress_mpa: number | null
  max_weight_kg: number | null
  performance_requirements: string | null
  manufacturing_constraints: string | null
  other_constraints: string | null
}

export interface RequirementsSnapshot {
  mode: DesignMode
  specification: CanonicalRequirementsSpec
  field_states: Partial<Record<RequirementFieldKey, RequirementFieldState>>
}

export interface RequirementsExecutionApproval {
  spec_hash: string
  mode: DesignMode
  approved_at?: string | null
  snapshot: RequirementsSnapshot
}

export interface RequirementsApprovalRecord {
  specHash: string
  mode: DesignMode
  approvedAt: string
  executionId?: string
}

export interface RequirementValidationIssue {
  field?: string | null
  code: string
  message: string
  severity: 'error' | 'warning'
}

export interface RequirementConflict {
  field?: string | null
  message: string
  current_value?: string | null
  proposed_value?: string | null
  source: 'assistant' | 'validation' | 'user'
}

export interface RequirementClarificationQuestion {
  field?: string | null
  question: string
  priority: number
}

export interface RequirementsAppliedUpdate {
  field: string
  value?: unknown
  provenance: RequirementFieldProvenance
  action: 'set' | 'clear'
}

export interface RequirementsApprovalSummary {
  component_type: string | null
  design_objective: string | null
  dimensions: CanonicalDimensionsSpec
  dimensions_text: string
  operating_conditions: string | null
  material_preference: string | null
  applied_load_kn: number | null
  max_allowable_stress_mpa: number | null
  max_weight_kg: number | null
  performance_requirements: string | null
  manufacturing_constraints: string | null
  other_constraints: string | null
  assumptions: string[]
  ai_proposed_fields: Array<{
    field: string
    label: string
    value: string
    reasoning?: string | null
  }>
  unresolved_issues: string[]
  limitations: string[]
  mode: DesignMode
  missing_optional_fields: string[]
}

export interface RequirementsStateResponse {
  mode: DesignMode
  specification: CanonicalRequirementsSpec
  field_states: Partial<Record<RequirementFieldKey, RequirementFieldState>>
  spec_hash: string
  changed: boolean
  validation_issues: RequirementValidationIssue[]
  conflicts: RequirementConflict[]
  missing_critical_fields: string[]
  missing_optional_fields: string[]
  ready_for_approval: boolean
  approval_summary: RequirementsApprovalSummary
  assistant_message?: string | null
  clarification_questions: RequirementClarificationQuestion[]
  applied_updates: RequirementsAppliedUpdate[]
  rejected_updates: string[]
  provider_provenance?: Record<string, unknown> | null
}

export interface RequirementsChatRequest {
  mode: DesignMode
  conversation: Array<{ role: 'user' | 'assistant'; content: string }>
  specification: CanonicalRequirementsSpec
  field_states: Partial<Record<RequirementFieldKey, RequirementFieldState>>
  project_name?: string | null
  images?: Array<{ name: string; mime_type: 'image/jpeg' | 'image/png' | 'image/webp'; data_base64: string }>
}

export interface RequirementsValidateRequest {
  mode: DesignMode
  specification: CanonicalRequirementsSpec
  field_states: Partial<Record<RequirementFieldKey, RequirementFieldState>>
  project_name?: string | null
}

export interface ReferenceImage {
  id: string
  name: string
  size: number
  dataUrl: string
}

export interface DesignRequirements {
  description: string
  componentType: string
  objectives: string
  operatingConditions: string
  performanceRequirements: string
  constraints: string
  images: ReferenceImage[]
  dimensions: Dimensions
  materialPreference: string
  appliedLoad: number
  maxAllowableStress: number
  maxWeight: number
  manufacturingConstraints: string
  confirmedAt?: string
  /** Conversational requirements assistant state (persisted with the project). */
  designMode?: DesignMode
  fieldStates?: Partial<Record<RequirementFieldKey, RequirementFieldState>>
  canonicalSpec?: CanonicalRequirementsSpec
  specHash?: string
  approvedSpecHash?: string
  approvedAt?: string
  approvedMode?: DesignMode
  approvals?: RequirementsApprovalRecord[]
  validationIssues?: RequirementValidationIssue[]
  conflicts?: RequirementConflict[]
  clarificationQuestions?: RequirementClarificationQuestion[]
  missingCriticalFields?: string[]
  missingOptionalFields?: string[]
  approvalSummary?: RequirementsApprovalSummary
  readyForApproval?: boolean
  lastValidatedAt?: string
  lastAssistantError?: string | null
}

export interface ConversationMessage {
  id: string
  role: 'assistant' | 'user'
  content: string
  timestamp: string
  quickReplies?: string[]
  /** User message delivery/response state; persisted so interrupted turns can resume. */
  status?: 'sending' | 'sent' | 'failed'
  /** Assistant provenance recorded from the backend response (never fabricated). */
  providerProvenance?: Record<string, unknown> | null
  specHash?: string
  clarificationQuestions?: RequirementClarificationQuestion[]
  changedFields?: string[]
}

export type AgentStatus = 'pending' | 'running' | 'completed' | 'failed' | 'degraded' | 'not_requested' | 'unavailable'

export interface Agent {
  id: string
  name: string
  shortName: string
  description: string
  status: AgentStatus
  activity: string
  startedAt?: string
  completedAt?: string
  findings: string[]
  output?: string
  /** Provider provenance recorded by the backend (provider name, model, fallback flag, timestamp). */
  providerProvenance?: {
    provider?: string
    model?: string
    fallbackUsed?: boolean
    timestamp?: string
    error?: string
  }
  /** Knowledge retrieval status reported by the backend. */
  knowledgeRetrievalStatus?: 'succeeded' | 'no_results' | 'failed' | 'not_attempted' | null
  /** Citations returned by the Knowledge API for this agent. */
  citations?: Array<{
    citationId?: string
    documentId?: string | number
    filename?: string
    title?: string
    pageStart?: number
    pageEnd?: number
    chunkId?: number
    quote?: string
    sourcePath?: string | null
  }>
}

export type AgentEventLevel = 'info' | 'success' | 'warning' | 'agent'

export interface AgentEvent {
  id: string
  agentId: string
  agentName: string
  timestamp: string
  level: AgentEventLevel
  message: string
}

export interface OptimizationPoint {
  iteration: number
  mass: number
  stress: number
  objective: number
}

export interface ComparisonItem {
  metric: string
  before: number
  after: number
  unit: string
}

export interface ValidationItem {
  label: string
  status: 'pass' | 'warning' | 'fail'
  detail: string
}

export interface EngineeringReference {
  id: string
  title: string
  source: string
  type: string
  year: number
}

export interface EngineeringResults {
  generatedAt: string
  overview: {
    componentName: string
    objective: string
    material: string
    configuration: string
  }
  metrics: {
    mass: number
    massUnit: string
    maxStress: number
    stressUnit: string
    maxDeformation: number
    deformationUnit: string
    safetyFactor: number
    improvement: number
  }
  optimizationProgress: OptimizationPoint[]
  comparison: ComparisonItem[]
  validation: ValidationItem[]
  references: EngineeringReference[]
  optimizedDimensions: Dimensions
  materialProperties: { property: string; value: string }[]
  configurationNotes: string[]
}

export interface ModelFeature {
  id: string
  name: string
  type: string
  visible: boolean
}

export interface GeometryArtifactReference {
  relative_path: string
  sha256: string
  size_bytes?: number
  [key: string]: unknown
}

export interface CanonicalGeometryFeature {
  feature_id: string
  feature_type: string
  quantity?: number
  description?: string
  realized?: string
  position?: unknown
  [key: string]: unknown
}

export interface GeometryValidationCheck {
  check_id: string
  status: 'passed' | 'failed' | 'warning' | 'not_assessed' | string
  summary: string
  details?: Record<string, unknown>
}

export interface GeometryValidationReport {
  schema_version?: string
  geometry_id?: string
  status: 'passed' | 'failed' | 'needs_clarification' | string
  checks: GeometryValidationCheck[]
  summary: string
}

export interface CanonicalGeometryMetadata {
  engine?: string
  engine_version?: string
  adapter_version?: string
  schema_version?: string
  geometry_id?: string
  geometry_kind?: string
  builder_id?: string
  component_identity?: string
  material?: string
  units?: string
  volume_mm3?: number
  surface_area_mm2?: number
  bbox_min_mm?: number[]
  bbox_max_mm?: number[]
  size_mm?: number[]
  dimensions?: Record<string, number>
  topology?: Record<string, unknown>
  features?: CanonicalGeometryFeature[]
  assumptions?: string[]
  approval_required?: boolean
  engineering_suitability?: string
  [key: string]: unknown
}

export interface CanonicalGeometryResult {
  engine?: string
  engine_version?: string
  schema_version?: string
  geometry_id?: string
  geometry_kind?: string
  builder_id?: string
  status: 'succeeded' | 'failed' | 'degraded' | 'needs_clarification' | string
  operation_id?: string
  error?: string | null
  issues?: string[]
  assumptions?: string[]
  approval_required?: boolean
  validation_report?: GeometryValidationReport | null
  specification_sha256?: string
  step_sha256?: string
  glb_sha256?: string
  script_sha256?: string
  step_artifact?: GeometryArtifactReference | null
  glb_artifact?: GeometryArtifactReference | null
  features?: CanonicalGeometryFeature[]
  metadata?: CanonicalGeometryMetadata | null
  specification?: Record<string, unknown> | null
  [key: string]: unknown
}

export interface GeometryProvenance {
  geometry_engine: string
  geometry_engine_version?: string | null
  geometry_spec_version?: string | null
  geometry_id?: string | null
  geometry_specification_sha256?: string | null
  source_step_sha256?: string | null
  source_glb_sha256?: string | null
}

export interface CanonicalGeometryResponse {
  execution_id: string
  geometry_status: string
  geometry_id: string | null
  geometry_kind: string | null
  specification: Record<string, unknown> | null
  geometry_result: CanonicalGeometryResult | null
  geometry_provenance: GeometryProvenance | null
  metadata: CanonicalGeometryMetadata | null
  features: CanonicalGeometryFeature[] | null
  validation_report: GeometryValidationReport | null
  assumptions: string[] | null
  approval_required: boolean | null
  artifacts: {
    step: string
    glb: string
  }
}

export interface ModelSpecification {
  componentName: string
  material: string
  dimensions: Dimensions
  displayMode: 'solid' | 'wireframe' | 'mesh'
  showGrid: boolean
  showAxes: boolean
  features: ModelFeature[]
  /** Canonical geometry kind: wing_rib | i_beam | box_beam | rectangular_plate | unknown */
  geometryKind?: string
}

/**
 * A single orchestration execution associated with a project.
 *
 * Execution IDs are deliberately separate from project IDs: one project may
 * accumulate multiple requirements/engineering executions over time.
 */
export interface ProjectExecution {
  executionId: string
  submittedAt: string
  status: string
  lastPolledAt?: string
  completedAt?: string
  error?: string
  resultWarning?: string
  finalResult?: Record<string, unknown>
  traceNodes?: string[]
}

export interface AssessmentEvidence {
  citationId?: string
  filename?: string
  pages: number[]
  excerpt?: string
}

/**
 * A defensive, display-oriented view of the backend requirements report.
 * Unknown or absent backend fields stay empty; nothing is inferred.
 */
export interface RequirementsAssessment {
  executionId: string
  status: string
  retrievedAt: string
  originalUserRequest: string | null
  designObjective: string | null
  explicitRequirements: string[]
  numericalParameters: { name: string; value: string; unit: string | null; sourceText: string | null }[]
  constraintsAndLimitations: string[]
  availableSpecifications: string[]
  assumptions: string[]
  missingInformation: string[]
  inconsistencies: string[]
  ambiguities: string[]
  clarificationQuestions: string[]
  completenessStatus: string | null
  readiness: string | null
  sufficientlySpecified: boolean | null
  reviewSummary: string | null
  criticalMissingInformation: string[]
  optionalMissingInformation: string[]
  reviewInconsistencies: string[]
  reviewClarificationQuestions: string[]
  knowledgeRetrievalStatus: string | null
  evidence: AssessmentEvidence[]
  analysisScope: string | null
  limitations: string[]
  recommendedNextAction: string | null
  agentStatus: string | null
  degraded: boolean
  errors: string[]
}

export interface DesignProject {
  id: string
  name: string
  componentType: string
  stage: ProjectStage
  status: ProjectStatus
  createdAt: string
  updatedAt: string
  requirements: DesignRequirements
  conversation: ConversationMessage[]
  agents: Agent[]
  events: AgentEvent[]
  workflowStep: number
  results?: EngineeringResults
  model?: ModelSpecification
  executions?: ProjectExecution[]
  activeExecutionId?: string
}

export type KnowledgeDocumentType = 'Research Paper' | 'Technical Manual' | 'Standard' | 'Design Guideline'

export interface KnowledgeDocument {
  id: string
  title: string
  category: string
  type: KnowledgeDocumentType
  source: string
  year: number
  authors: string
  pages: number
  tags: string[]
  summary: string
  excerpt: string
}

export interface ActivityItem {
  id: string
  title: string
  detail: string
  timestamp: string
  kind: 'design' | 'workflow' | 'result' | 'system'
}

export interface ToastMessage {
  id: string
  title: string
  description?: string
  tone: 'info' | 'success' | 'warning'
}
