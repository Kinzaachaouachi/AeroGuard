type JsonRecord = Record<string, unknown>

export interface MetricView {
  name: string
  value: string
  unit: string | null
  sourceText: string | null
}

export interface AgentKeyResult {
  agent: string
  status: string | null
  metrics: MetricView[]
}

export interface EngineeringReportView {
  hasReport: boolean
  summary: string | null
  overallStatus: string | null
  recommendations: string[]
  limitations: string[]
  agentKeyResults: AgentKeyResult[]
  numericalParameters: MetricView[]
}

function asRecord(value: unknown): JsonRecord | null {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
    ? (value as JsonRecord)
    : null
}

export function asText(value: unknown): string | null {
  return typeof value === 'string' && value.trim() ? value.trim() : null
}

export function asCount(value: unknown): number | null {
  return typeof value === 'number' && Number.isFinite(value) ? value : null
}

function textList(value: unknown): string[] {
  if (typeof value === 'string' && value.trim()) return [value.trim()]
  if (!Array.isArray(value)) return []
  return value
    .map((item) => asText(item))
    .filter((item): item is string => item !== null)
}

function metricFromNamedRecord(name: string, value: unknown): MetricView | null {
  const record = asRecord(value)
  if (!record) return null
  const metricValue = asText(record.value)
  if (metricValue === null) return null
  return {
    name,
    value: metricValue,
    unit: asText(record.unit),
    sourceText:
      asText(record.source_text) ??
      asText(record.sourceText) ??
      asText(record.source_reference),
  }
}

function metricFromRecord(value: unknown): MetricView | null {
  const record = asRecord(value)
  if (!record) return null
  const name = asText(record.name)
  if (!name) return null
  return metricFromNamedRecord(name, value)
}

export function metricsFromNumericalResults(value: unknown): MetricView[] {
  if (!Array.isArray(value)) return []
  return value
    .map((item) => metricFromRecord(item))
    .filter((item): item is MetricView => item !== null)
}

export function agentMetrics(results: unknown, agent: string): MetricView[] {
  const root = asRecord(results)
  const agentResults = root?.agent_results
  if (!Array.isArray(agentResults)) return []
  for (const item of agentResults) {
    const record = asRecord(item)
    if (record?.agent === agent) {
      return metricsFromNumericalResults(record.numerical_results)
    }
  }
  return []
}

export function findMetric(results: unknown, name: string): MetricView | null {
  const root = asRecord(results)
  const agentResults = root?.agent_results
  if (!Array.isArray(agentResults)) return null
  for (const item of agentResults) {
    const metrics = metricsFromNumericalResults(asRecord(item)?.numerical_results)
    const match = metrics.find((metric) => metric.name === name)
    if (match) return match
  }
  return null
}

export function latestTraceNode(trace: unknown, node: string): JsonRecord | null {
  if (!Array.isArray(trace)) return null
  let found: JsonRecord | null = null
  for (const item of trace) {
    const record = asRecord(item)
    if (record?.node === node) found = record
  }
  return found
}

function keyResultMetrics(entry: JsonRecord): MetricView[] {
  const metrics: MetricView[] = []
  for (const [name, value] of Object.entries(entry)) {
    if (name === 'status' || name === 'knowledge_retrieval_status' || name === 'summary' || name === 'error') {
      continue
    }
    const metric = metricFromNamedRecord(name, value)
    if (metric) {
      metrics.push(metric)
      continue
    }
    // Some key results are plain scalar values.
    if (typeof value === 'string' && value.trim()) {
      metrics.push({ name, value: value.trim(), unit: null, sourceText: null })
    } else if (typeof value === 'number' && Number.isFinite(value)) {
      metrics.push({ name, value: String(value), unit: null, sourceText: null })
    }
  }
  return metrics
}

function reportParameters(report: JsonRecord | null): MetricView[] {
  const sections = report?.sections
  if (!Array.isArray(sections)) return []
  for (const section of sections) {
    const record = asRecord(section)
    if (asText(record?.title)?.toLowerCase() !== 'requirements') continue
    const content = asRecord(record?.content)
    const parameters = metricsFromNumericalResults(content?.numerical_parameters)
    if (parameters.length > 0) return parameters
  }
  return []
}

export interface OptimizationCandidateView {
  candidateId: string
  heightMm: number | null
  flangeThicknessMm: number | null
  massKg: number | null
  feasible: boolean
  selected: boolean
  violations: string[]
}

export interface OptimizationView {
  hasResult: boolean
  summary: string | null
  bestCandidateId: string | null
  totalCandidates: number | null
  feasibleCandidates: number | null
  candidates: OptimizationCandidateView[]
}

function finiteNumber(value: unknown): number | null {
  return typeof value === 'number' && Number.isFinite(value) ? value : null
}

export function describeOptimizationResult(results: unknown): OptimizationView {
  const root = asRecord(results)
  const optimization = asRecord(root?.optimization_result)
  if (!optimization) {
    return {
      hasResult: false,
      summary: null,
      bestCandidateId: null,
      totalCandidates: null,
      feasibleCandidates: null,
      candidates: [],
    }
  }
  const best = asRecord(optimization.best_candidate)
  const selections = Array.isArray(optimization.all_selections)
    ? optimization.all_selections
    : []
  const candidates: OptimizationCandidateView[] = []
  for (const item of selections) {
    const record = asRecord(item)
    if (!record) continue
    const candidateId = asText(record.candidate_id)
    if (!candidateId) continue
    const variables = asRecord(record.design_variables)
    const objectives = asRecord(record.objective_values)
    const mass = objectives
      ? finiteNumber(objectives.minimize_structural_mass) ??
        Object.values(objectives).map(finiteNumber).find((value) => value !== null) ??
        null
      : null
    const violations = Array.isArray(record.constraint_violations)
      ? record.constraint_violations.filter((value): value is string => typeof value === 'string')
      : []
    candidates.push({
      candidateId,
      heightMm: finiteNumber(variables?.height_mm),
      flangeThicknessMm: finiteNumber(variables?.flange_thickness_mm),
      massKg: mass,
      feasible: record.feasible === true,
      selected: record.selected === true,
      violations,
    })
  }
  return {
    hasResult: true,
    summary: asText(optimization.summary),
    bestCandidateId: asText(best?.candidate_id),
    totalCandidates: asCount(optimization.total_candidates),
    feasibleCandidates: asCount(optimization.feasible_candidates),
    candidates,
  }
}

export interface CriterionEvaluationView {
  name: string
  discipline: string | null
  unit: string | null
  operator: string | null
  threshold: number | null
  measured: number | null
  status: string | null
  mandatory: boolean
}

export interface EngineeringEvaluationView {
  hasEvaluation: boolean
  overallStatus: string | null
  summary: string | null
  passedCount: number | null
  failedCount: number | null
  indeterminateCount: number | null
  criteria: CriterionEvaluationView[]
}

export function describeEngineeringEvaluation(results: unknown): EngineeringEvaluationView {
  const root = asRecord(results)
  const evaluation = asRecord(root?.engineering_evaluation)
  if (!evaluation) {
    return {
      hasEvaluation: false,
      overallStatus: null,
      summary: null,
      passedCount: null,
      failedCount: null,
      indeterminateCount: null,
      criteria: [],
    }
  }
  const criteria: CriterionEvaluationView[] = []
  if (Array.isArray(evaluation.criterion_evaluations)) {
    for (const item of evaluation.criterion_evaluations) {
      const record = asRecord(item)
      const name = asText(record?.name)
      if (!record || !name) continue
      criteria.push({
        name,
        discipline: asText(record.discipline),
        unit: asText(record.unit),
        operator: asText(record.operator),
        threshold: finiteNumber(record.threshold),
        measured: finiteNumber(record.measured_value),
        status: asText(record.status),
        mandatory: record.mandatory === true,
      })
    }
  }
  return {
    hasEvaluation: true,
    overallStatus: asText(evaluation.overall_status),
    summary: asText(evaluation.summary),
    passedCount: asCount(evaluation.passed_count),
    failedCount: asCount(evaluation.failed_count),
    indeterminateCount: asCount(evaluation.indeterminate_count),
    criteria,
  }
}

/**
 * Translate the backend `final_result` into a display model.
 *
 * The orchestration report is deliberately more flexible than the demo
 * `EngineeringResults` type, so every field is read defensively and absent
 * values stay absent instead of being inferred.
 */
export function describeEngineeringResults(results: unknown): EngineeringReportView {
  const root = asRecord(results)
  const report = asRecord(root?.engineering_report)

  const agentKeyResults: AgentKeyResult[] = []
  const keyResults = asRecord(report?.key_results)
  if (keyResults) {
    for (const [agent, value] of Object.entries(keyResults)) {
      const entry = asRecord(value)
      if (!entry) continue
      agentKeyResults.push({
        agent,
        status: asText(entry.status),
        metrics: keyResultMetrics(entry),
      })
    }
  }

  const directParameters = metricsFromNumericalResults(root?.numerical_parameters)
  const numericalParameters = directParameters.length > 0
    ? directParameters
    : reportParameters(report)

  return {
    hasReport: report !== null,
    summary: asText(report?.summary),
    overallStatus: asText(report?.overall_status),
    recommendations: textList(report?.recommendations),
    limitations: textList(report?.limitations),
    agentKeyResults,
    numericalParameters,
  }
}
