import type { ExecutionResults } from '../../services/orchestrationApi'
import type { AssessmentEvidence, RequirementsAssessment } from '../../types'

type JsonRecord = Record<string, unknown>

function asRecord(value: unknown): JsonRecord | null {
  if (typeof value !== 'object' || value === null || Array.isArray(value)) return null
  return value as JsonRecord
}

function asString(value: unknown): string | null {
  return typeof value === 'string' && value.trim() ? value : null
}

function asStringArray(value: unknown): string[] {
  if (!Array.isArray(value)) return []
  return value
    .map((item) => (typeof item === 'string' ? item : null))
    .filter((item): item is string => Boolean(item))
}

function asNumberArray(value: unknown): number[] {
  if (!Array.isArray(value)) return []
  return value.filter((item): item is number => typeof item === 'number')
}

function asBoolean(value: unknown): boolean | null {
  return typeof value === 'boolean' ? value : null
}

function mapEvidence(value: unknown): AssessmentEvidence[] {
  if (!Array.isArray(value)) return []

  return value
    .map((item): AssessmentEvidence | null => {
      const record = asRecord(item)
      if (!record) return null

      let pages = asNumberArray(record.pages)
      if (pages.length === 0) {
        const start = typeof record.page_start === 'number' ? record.page_start : null
        const end = typeof record.page_end === 'number' ? record.page_end : null
        pages = [start, end].filter((page): page is number => page !== null)
      }

      const evidence: AssessmentEvidence = {
        citationId: asString(record.citation_id) ?? undefined,
        filename: asString(record.filename) ?? undefined,
        pages,
        excerpt: asString(record.excerpt) ?? asString(record.quote) ?? undefined,
      }

      if (!evidence.citationId && !evidence.filename && !evidence.excerpt) return null
      return evidence
    })
    .filter((item): item is AssessmentEvidence => item !== null)
}

function dedupeEvidence(evidence: AssessmentEvidence[]): AssessmentEvidence[] {
  const seen = new Set<string>()
  return evidence.filter((item) => {
    const key = [
      item.citationId ?? '',
      item.filename ?? '',
      item.pages.join('-'),
      item.excerpt?.slice(0, 80) ?? '',
    ].join('|')
    if (seen.has(key)) return false
    seen.add(key)
    return true
  })
}

function knowledgeCitationEvidence(finalResult: ExecutionResults): AssessmentEvidence[] {
  const references = Array.isArray(finalResult.knowledge_references)
    ? finalResult.knowledge_references
    : []

  return references.flatMap((reference) => {
    const record = asRecord(reference)
    if (!record) return []
    const response = asRecord(record.response)
    return response ? mapEvidence(response.citations) : []
  })
}

function requirementsAgentResult(finalResult: ExecutionResults): JsonRecord | null {
  const results = Array.isArray(finalResult.agent_results) ? finalResult.agent_results : []
  for (const item of results) {
    const record = asRecord(item)
    if (record && record.agent === 'requirements') return record
  }
  return null
}

function knowledgeErrors(finalResult: ExecutionResults): string[] {
  const references = Array.isArray(finalResult.knowledge_references)
    ? finalResult.knowledge_references
    : []

  return references
    .map((reference) => {
      const record = asRecord(reference)
      return record ? asString(record.error) : null
    })
    .filter((item): item is string => Boolean(item))
}

export interface AssessmentContext {
  executionId: string
  status: string
  retrievedAt?: string
}

/**
 * Project the backend requirements report into display data.
 *
 * Every value comes from the report. Missing values remain empty/null and are
 * rendered as "not reported" rather than being guessed or replaced with mock
 * engineering results.
 */
export function mapRequirementsAssessment(
  finalResult: ExecutionResults,
  context: AssessmentContext,
): RequirementsAssessment {
  const review = asRecord(finalResult.completeness_review)
  const requirementsAgent = requirementsAgentResult(finalResult)
  const numericalParameters = Array.isArray(finalResult.numerical_parameters)
    ? finalResult.numerical_parameters
        .map((item) => {
          const record = asRecord(item)
          if (!record) return null
          const name = asString(record.name)
          const value =
            typeof record.value === 'string' || typeof record.value === 'number'
              ? String(record.value)
              : null
          if (!name || value === null) return null
          return {
            name,
            value,
            unit: asString(record.unit),
            sourceText: asString(record.source_text),
          }
        })
        .filter((item): item is NonNullable<typeof item> => item !== null)
    : []

  const errors = knowledgeErrors(finalResult)
  if (Array.isArray(finalResult.errors)) {
    for (const item of finalResult.errors) {
      const record = asRecord(item)
      const message = record ? asString(record.message) : null
      if (message) errors.push(message)
    }
  }

  const evidence = dedupeEvidence([
    ...mapEvidence(requirementsAgent?.evidence),
    ...knowledgeCitationEvidence(finalResult),
  ])

  return {
    executionId: context.executionId,
    status: context.status,
    retrievedAt: context.retrievedAt ?? new Date().toISOString(),
    originalUserRequest: asString(finalResult.original_user_request),
    designObjective: asString(finalResult.design_objective),
    explicitRequirements: asStringArray(finalResult.explicit_requirements),
    numericalParameters,
    constraintsAndLimitations: asStringArray(finalResult.constraints_and_limitations),
    availableSpecifications: asStringArray(finalResult.available_specifications),
    assumptions: asStringArray(finalResult.assumptions),
    missingInformation: asStringArray(finalResult.missing_information),
    inconsistencies: asStringArray(finalResult.inconsistencies),
    ambiguities: asStringArray(finalResult.ambiguities),
    clarificationQuestions: asStringArray(finalResult.clarification_questions),
    completenessStatus: asString(finalResult.completeness_status),
    readiness: asString(finalResult.requirements_readiness),
    sufficientlySpecified: review ? asBoolean(review.sufficiently_specified) : null,
    reviewSummary: review ? asString(review.summary) : null,
    criticalMissingInformation: review
      ? asStringArray(review.critical_missing_information)
      : [],
    optionalMissingInformation: review
      ? asStringArray(review.optional_missing_information)
      : [],
    reviewInconsistencies: review ? asStringArray(review.inconsistencies) : [],
    reviewClarificationQuestions: review
      ? asStringArray(review.clarification_questions)
      : [],
    knowledgeRetrievalStatus: asString(finalResult.knowledge_retrieval_status),
    evidence,
    analysisScope: asString(finalResult.analysis_scope),
    limitations: requirementsAgent ? asStringArray(requirementsAgent.limitations) : [],
    recommendedNextAction: requirementsAgent
      ? asString(requirementsAgent.recommended_next_action)
      : null,
    agentStatus: requirementsAgent ? asString(requirementsAgent.status) : null,
    degraded: finalResult.degraded === true || errors.length > 0,
    errors,
  }
}
