import type { KnowledgeDocument, KnowledgeDocumentType } from './index'

export type RagStrategy = 'lexical' | 'dense' | 'hybrid'

export type RagAnswerStatus =
  | 'ANSWERED'
  | 'PARTIAL'
  | 'ABSTAINED'
  | 'CONTRADICTED'
  | 'CONFLICTING_EVIDENCE'
  | 'GENERATION_FAILED'
  | 'DISABLED'

export interface RagMetadataFilters {
  domain?: string[]
  subdomain?: string[]
  doc_type?: string[]
  author?: string
  methodology?: string[]
  geometry?: string[]
  flow_regime?: string[]
  solver?: string[]
  validation_type?: string[]
  year_min?: number
  year_max?: number
  reynolds_min?: number
  reynolds_max?: number
  mach_min?: number
  mach_max?: number
  document_ids?: number[]
  strict?: boolean
}

export interface RagRetrievalConfig {
  strategy?: RagStrategy
  use_reranker?: boolean
  use_query_rewrite?: boolean
  use_parent_context?: boolean
  final_top_k?: number
  candidate_limit?: number
  lexical_top_k?: number
  dense_top_k?: number
  fusion_top_k?: number
  rrf_k?: number
  rrf_lexical_weight?: number
  rrf_dense_weight?: number
  context_token_budget?: number
  max_chunks_per_document?: number
  dedup_similarity_threshold?: number
  reranker_top_n?: number
  include_context?: boolean
  include_parent_text?: boolean
}

export interface RagSearchRequest {
  query: string
  limit?: number | null
  generate_answer?: boolean | null
  filters?: RagMetadataFilters | null
  config?: RagRetrievalConfig
}

export interface RagNumericConstraint {
  kind: string
  operator: string
  value: number
  value_high: number | null
  raw: string
}

export interface RagQueryAnalysis {
  original_query: string
  domains: string[]
  concepts: string[]
  acronyms: Record<string, string>
  numeric_constraints: RagNumericConstraint[]
  intent: string
  answer_type: string
  suggested_filters: Record<string, unknown>
  notes: string[]
}

export interface RagEvidencePassage {
  citation_id: string
  chunk_id: number
  document_id: number
  filename: string
  title: string | null
  source_path: string | null
  heading: string | null
  section_heading: string | null
  section_id: number | null
  page_start: number
  page_end: number
  chunk_type: string
  parent_chunk_id: number | null
  text: string
  parent_text: string | null
  lexical_score: number | null
  dense_score: number | null
  fused_score: number | null
  rerank_score: number | null
  final_score: number | null
  lexical_rank: number | null
  dense_rank: number | null
  metadata: Record<string, unknown>
}

export interface RagCitation {
  citation_id: string
  document_id: number
  filename: string
  title: string | null
  page_start: number
  page_end: number
  heading: string | null
  chunk_id: number
  quote: string
  source_path: string | null
}

export interface RagAnswerCitation {
  citation_id: string
  passage_id: number
  document_id: number
  filename: string
  title: string | null
  page_start: number
  page_end: number
  heading: string | null
  source_path: string | null
}

export interface RagGeneratedAnswer {
  status: RagAnswerStatus
  answer: string | null
  citations: RagAnswerCitation[]
  missing_information: string[]
  limitations: string[]
  unsupported_claims: string[]
  evidence_state: string | null
  provider: string | null
  model: string | null
  prompt_version: string | null
  generation_available: boolean
  fully_grounded: boolean
  failure_kind: string | null
  invalid_citations_removed: number
  latency_ms: number | null
  usage: Record<string, unknown> | null
}

export interface RagDiagnostics {
  strategy: string
  embedding_model: string | null
  reranker_model: string | null
  reranker_applied: boolean
  vector_backend: string | null
  query_variants: string[]
  lexical_candidates: number
  dense_candidates: number
  fused_candidates: number
  reranked_candidates: number
  deduplicated: number
  returned: number
  context_tokens: number
  concept_coverage: number | null
  timings_ms: Record<string, number>
  total_latency_ms: number
  warnings: string[]
  filter_summary: Record<string, unknown>
  evidence_assessment: Record<string, unknown> | null
  evidence_verification: Record<string, unknown> | null
  answer_generation: Record<string, unknown> | null
}

export interface RagSearchResponse {
  query: string
  analysis: RagQueryAnalysis
  passages: RagEvidencePassage[]
  citations: RagCitation[]
  context: string | null
  abstained: boolean
  abstain_reason: string | null
  answer: RagGeneratedAnswer | null
  diagnostics: RagDiagnostics
}

export interface RagHealth {
  status: string
  index?: {
    documents: number
    child_chunks: number
    parent_chunks: number
    embeddings: number
    dense_available: boolean
    embedding_model: string
  }
  database?: string
}

/** Backend document record, as returned by GET /documents and GET /documents/{id}. */
export interface RagDocument {
  id: number
  filename: string
  title: string | null
  source_type: string
  content_hash: string
  page_count: number
  year: number | null
  authors: string[] | null
  keywords: string[] | null
  doc_type: string | null
  domain: string | null
  subdomain: string | null
  methodology: string | null
  geometry: string | null
  flow_regime: string | null
  solver: string | null
  validation_type: string | null
  needs_ocr: boolean
  text_chars: number
  ingested_at: string
}

export interface RagDocumentList {
  total: number
  items: RagDocument[]
}

export interface RagChunk {
  id: number
  document_id: number
  section_id: number | null
  parent_id: number | null
  level: string
  text: string
  heading: string | null
  page_start: number | null
  page_end: number | null
  ordinal: number
  token_count: number
}

/** Backend document detail, as returned by GET /documents/{id}. */
export interface RagDocumentDetail {
  document: RagDocument
  sections: Array<{
    id: number
    heading: string
    level: number
    page_start: number | null
    page_end: number | null
    ordinal: number
  }>
  chunk_count: number
}

/**
 * Map backend doc_type values to the frontend KnowledgeDocumentType union.
 * Anything unrecognised degrades to 'Design Guideline' rather than throwing.
 */
const DOC_TYPE_MAP: Record<string, KnowledgeDocumentType> = {
  research_paper: 'Research Paper',
  journal_paper: 'Research Paper',
  conference_paper: 'Research Paper',
  thesis: 'Research Paper',
  technical_report: 'Technical Manual',
  synthesis_report: 'Technical Manual',
  standard: 'Standard',
  design_guideline: 'Design Guideline',
  unknown: 'Design Guideline',
}

/**
 * Convert a backend RagDocument into a display-oriented KnowledgeDocument.
 * Fields the backend does not expose (summary, excerpt) are derived from
 * the title/domain so the UI never renders empty placeholder text.
 */
export function toKnowledgeDocument(doc: RagDocument): KnowledgeDocument {
  return {
    id: String(doc.id),
    title: doc.title ?? doc.filename,
    category: doc.domain ?? 'General',
    type: DOC_TYPE_MAP[doc.doc_type ?? 'unknown'] ?? 'Design Guideline',
    source: doc.source_type.replace(/_/g, ' '),
    year: doc.year ?? 0,
    authors: (doc.authors ?? []).join(', ') || 'Unknown',
    pages: doc.page_count,
    tags: (doc.keywords ?? []).slice(0, 6),
    summary: doc.title ?? doc.filename,
    excerpt: '',
  }
}

export interface RagHistoryEntry {
  id: string
  query: string
  timestamp: string
  response: RagSearchResponse | null
  error: string | null
  latency_ms: number | null
}
