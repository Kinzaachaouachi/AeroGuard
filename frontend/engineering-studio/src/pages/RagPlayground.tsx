import {
  useCallback,
  useRef,
  useState,
  type FormEvent,
} from 'react'
import {
  AlertTriangle,
  Check,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Clock3,
  Copy,
  FileText,
  Loader2,
  Play,
  XCircle,
} from 'lucide-react'
import { PageHeader, Panel, StatCard, InfoRow, EmptyState } from '../components/ui'
import { cn, formatTime } from '../utils'
import { ragApi, DEFAULT_BASE_URL, RagApiError } from '../services/ragApi'
import type {
  RagAnswerStatus,
  RagEvidencePassage,
  RagSearchResponse,
} from '../types/rag'

const MAX_HISTORY = 10

function statusColor(status: RagAnswerStatus | null): string {
  switch (status) {
    case 'ANSWERED':
      return 'text-success-400 border-success-500/30 bg-success-500/10'
    case 'PARTIAL':
      return 'text-warn-400 border-warn-400/30 bg-warn-400/10'
    case 'ABSTAINED':
      return 'text-slate-400 border-slate-500/30 bg-slate-500/10'
    case 'CONTRADICTED':
    case 'CONFLICTING_EVIDENCE':
      return 'text-danger-400 border-danger-400/30 bg-danger-400/10'
    case 'GENERATION_FAILED':
      return 'text-danger-400 border-danger-400/30 bg-danger-400/10'
    case 'DISABLED':
      return 'text-slate-500 border-white/[0.08] bg-white/[0.02]'
    default:
      return 'text-slate-500 border-white/[0.08] bg-white/[0.02]'
  }
}

function formatScore(value: number | null): string {
  if (value == null) return '—'
  return value.toFixed(3)
}

type VerificationDecision = {
  state?: RagAnswerStatus | string
  supported_essential?: number
  total_essential?: number
  unsupported_essential?: string[]
  contradiction_claims?: string[]
}

type VerificationClaim = {
  label?: RagAnswerStatus | string
  rationale?: string
}

type EvidenceVerification = {
  decision?: VerificationDecision
  claims?: Record<string, VerificationClaim>
  failure_kind?: string | null
  used_fallback?: boolean | null
}

function passageDecisionState(verification: EvidenceVerification): RagAnswerStatus | null {
  return (verification.decision?.state as RagAnswerStatus | undefined) ?? null
}

function PassageItem({
  passage,
  index,
  expanded,
  onToggle,
}: {
  passage: RagEvidencePassage
  index: number
  expanded: boolean
  onToggle: (id: string) => void
}) {
  return (
    <div
      key={passage.chunk_id}
      className={cn(
        'flex flex-col gap-2 rounded-lg border border-white/[0.05] bg-white/[0.02]',
        expanded && 'border-electric-500/30 bg-electric-500/5',
      )}
    >
      <button
        onClick={() => onToggle(passage.citation_id)}
        className="flex w-full items-center gap-3 px-3 py-2.5 text-left transition-colors hover:bg-white/[0.04]"
      >
        <span className="flex shrink-0 items-center justify-center w-5 h-5 rounded-full border border-white/[0.1] text-[9px] font-mono text-slate-400">
          {index + 1}
        </span>
        <span className="flex-1 min-w-0">
          <p className="truncate text-xs font-medium text-slate-200">
            {passage.title || passage.filename}
          </p>
          <p className="truncate text-[10px] text-slate-500">
            {passage.heading ? `${passage.heading} · ` : ''}
            p.{passage.page_start}–{passage.page_end} · chunk {passage.chunk_id}
          </p>
        </span>
        <div className="flex items-center gap-1.5 text-[10px]">
          <span
            className={cn(
              'font-mono',
              passage.final_score != null && passage.final_score > 0
                ? 'text-electric-400'
                : 'text-slate-500',
            )}
          >
            {formatScore(passage.final_score)}
          </span>
          <ChevronRight
            className={cn('h-3 w-3 shrink-0', expanded ? 'rotate-90' : '', 'text-slate-600')}
          />
        </div>
        <ChevronDown
          className={cn('h-4 w-4 shrink-0', expanded ? 'text-electric-400' : 'text-slate-600')}
        />
      </button>

      {expanded && (
        <div className="border-t border-white/[0.05] px-3 pb-3">
          <div className="grid gap-2 text-[10px] text-slate-400 mb-2">
            <InfoRow label="Document ID" value={String(passage.document_id)} />
            <InfoRow label="Chunk ID" value={String(passage.chunk_id)} />
            <InfoRow label="Pages" value={`${passage.page_start}–${passage.page_end}`} />
            <InfoRow label="Chunk type" value={passage.chunk_type} />
            <InfoRow label="Citation ID" value={passage.citation_id} />
            {passage.section_heading && (
              <InfoRow label="Section" value={passage.section_heading} />
            )}
          </div>
          <div className="space-x-2">
            <span className="badge-neutral text-[10px]">
              lexical {formatScore(passage.lexical_score)}
            </span>
            <span className="badge-neutral text-[10px]">
              dense {formatScore(passage.dense_score)}
            </span>
            {passage.rerank_score != null && (
              <span className="badge-neutral text-[10px]">rerank {formatScore(passage.rerank_score)}</span>
            )}
          </div>
          <div className="mt-2">
            <p className="mb-1.5 text-[9px] uppercase tracking-wider text-slate-500">Passage text</p>
            <pre className="rounded-lg border border-white/[0.06] bg-navy-950/60 p-3 text-xs leading-relaxed text-slate-300 overflow-x-auto">
              {passage.text}
            </pre>
            {passage.parent_text && (
              <div className="mt-2 rounded-lg border border-white/[0.05] bg-white/[0.02] p-2.5">
                <p className="mb-1 text-[9px] uppercase tracking-wider text-slate-500">Parent context</p>
                <p className="text-xs leading-relaxed text-slate-400 italic">{passage.parent_text}</p>
              </div>
            )}
          </div>
          <div className="mt-3 flex items-center gap-2">
            <button
              onClick={(event) => {
                event.stopPropagation()
                void navigator.clipboard.writeText(passage.text)
              }}
              className="rounded-md border border-white/[0.08] bg-white/[0.02] px-2.5 py-1.5 text-[10px] text-slate-300 hover:bg-white/[0.06] hover:text-white flex items-center gap-1.5"
              aria-label="Copy passage text"
            >
              <Copy className="h-3 w-3" />
              Copy text
            </button>
          </div>
        </div>
      )}
    </div>
  )
}

export default function RagPlayground() {
  const [query, setQuery] = useState('')
  const [strategy, setStrategy] = useState<'lexical' | 'dense' | 'hybrid'>('hybrid')
  const [limit, setLimit] = useState(5)
  const [generateAnswer, setGenerateAnswer] = useState(false)
  const [useReranker, setUseReranker] = useState(false)
  const [domainFilter, setDomainFilter] = useState('')
  const [yearMin, setYearMin] = useState<number | null>(null)
  const [yearMax, setYearMax] = useState<number | null>(null)
  const [loading, setLoading] = useState(false)
  const [response, setResponse] = useState<RagSearchResponse | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [apiStatus, setApiStatus] = useState<'checking' | 'ok' | 'unavailable'>('checking')
  const [expandedPassage, setExpandedPassage] = useState<string | null>(null)
  const [history, setHistory] = useState<RagSearchResponse[]>([])

  const abortRef = useRef<AbortController | null>(null)

  const answer = response?.answer ?? null
  const diagnostics = response?.diagnostics
  const passages = response?.passages ?? []

  // ------------------------------------------------------------------
  // API connectivity
  // ------------------------------------------------------------------
  const checkHealth = useCallback(async () => {
    setApiStatus('checking')
    try {
      await ragApi.live()
      setApiStatus('ok')
    } catch {
      setApiStatus('unavailable')
    }
  }, [])

  // ------------------------------------------------------------------
  // Search
  // ------------------------------------------------------------------
  const runSearch = useCallback(
    async (event?: FormEvent) => {
      if (event) event.preventDefault()
      if (!query.trim()) return

      abortRef.current?.abort()
      abortRef.current = new AbortController()

      setLoading(true)
      setError(null)

      const filters: Record<string, unknown> = {}
      if (domainFilter.trim()) filters.domain = [domainFilter.trim()]
      if (yearMin != null) filters.year_min = yearMin
      if (yearMax != null) filters.year_max = yearMax

      const config: Record<string, unknown> = { strategy }
      if (useReranker) config.use_reranker = true

      try {
        const result = await ragApi.search({
          query: query.trim(),
          limit,
          generate_answer: generateAnswer,
          filters: Object.keys(filters).length ? (filters as never) : null,
          config: (config as never),
        })

        setResponse(result)
        setHistory((current) => [result, ...current].slice(0, MAX_HISTORY))
      } catch (caught) {
        if (caught instanceof RagApiError) {
          setError(caught.message)
        } else if (caught instanceof Error) {
          setError(caught.message)
        } else {
          setError('Unknown error contacting the Knowledge API.')
        }
        setResponse(null)
      } finally {
        setLoading(false)
      }
    },
    [query, strategy, limit, generateAnswer, useReranker, domainFilter, yearMin, yearMax],
  )

  // ------------------------------------------------------------------
  // History helpers
  // ------------------------------------------------------------------
  const loadHistoryEntry = useCallback((entry: RagSearchResponse) => {
    setResponse(entry)
    setQuery(entry.query)
  }, [])

  const clearHistory = useCallback(() => {
    setHistory([])
    setResponse(null)
    setQuery('')
  }, [])

  // ------------------------------------------------------------------
  // Render
  // ------------------------------------------------------------------
  return (
    <div className="animate-fade-in">
      <PageHeader
        eyebrow="Developer tools · Knowledge Service"
        title="RAG Playground"
        description="Interactive developer interface for the AeroGuard Knowledge API. Retrieve evidence, inspect passages and evaluate grounded answers."
        actions={
          <>
            <button
              onClick={checkHealth}
              className="btn-ghost btn-sm flex items-center gap-2 text-[11px]"
              aria-label="Refresh API status"
            >
              {apiStatus === 'checking' ? (
                <Loader2 className="h-3 w-3 animate-spin" />
              ) : (
                apiStatus === 'ok' ? (
                  <>
                    <Check className="h-3 w-3" />
                    API connected
                  </>
                ) : (
                  <>
                    <XCircle className="h-3 w-3" />
                    API unavailable
                  </>
                )
              )}
            </button>
          </>
        }
      />

      {/* Connection banner */}
      {apiStatus === 'unavailable' && (
        <div className="mb-4 rounded-lg border border-danger-400/30 bg-danger-400/10 p-3">
          <div className="flex items-start gap-2">
            <AlertTriangle className="mt-0.5 h-4 w-4 text-danger-400 shrink-0" />
            <div className="min-w-0">
              <p className="text-xs font-medium text-danger-400">
                Knowledge API not reachable at {DEFAULT_BASE_URL}
              </p>
              <p className="mt-0.5 text-[10px] text-slate-500">
                Start the service (``python -m src serve`` in the RAG repository) or set
                ``VITE_RAG_API_BASE_URL`` and restart the frontend dev server.
              </p>
            </div>
          </div>
        </div>
      )}

      <div className="grid gap-3 lg:grid-cols-12">
        {/* Query workspace */}
        <div className="lg:col-span-7">
          <Panel
            title="Query workspace"
            subtitle="Enter an engineering question and submit it to the Knowledge API."
            bodyClassName="space-y-2 p-3"
          >
            <div className="space-y-3">
              <label className="block">
                <span className="field-label">Engineering question</span>
                <textarea
                  value={query}
                  onChange={(event) => setQuery(event.target.value)}
                  placeholder="e.g. What methods are used for transonic airfoil drag minimization?"
                  rows={2}
                  className="field resize-y leading-relaxed"
                  disabled={loading}
                />
                <p className="mt-1 text-[10px] text-slate-500">
                  1 to 4000 characters. Submitted to ``POST /retrieval/search``.
                </p>
              </label>

              <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
                <label className="block">
                  <span className="field-label">Strategy</span>
                  <select
                    value={strategy}
                    onChange={(event) => setStrategy(event.target.value as any)}
                    className="field text-xs"
                    disabled={loading}
                  >
                    <option value="hybrid">Hybrid (lexical + dense)</option>
                    <option value="lexical">Lexical (BM25)</option>
                    <option value="dense">Dense (semantic)</option>
                  </select>
                </label>
                <label className="block">
                  <span className="field-label">Max passages</span>
                  <input
                    type="number"
                    value={limit || ''}
                    onChange={(event) =>
                      setLimit(Math.max(1, Math.min(100, Number(event.target.value) || 1)))
                    }
                    min="1"
                    max="100"
                    className="field text-xs font-mono"
                    disabled={loading}
                  />
                </label>
                <label className="block flex items-end">
                  <input
                    id="generate-answer"
                    type="checkbox"
                    checked={generateAnswer}
                    onChange={(event) => setGenerateAnswer(event.target.checked)}
                    disabled={loading}
                    className="rounded border-white/[0.09] bg-navy-950/60 text-electric-500 focus:ring-electric-500/30"
                  />
                  <span className="ml-2 text-xs text-slate-300">Generate grounded answer</span>
                </label>
                <label className="block flex items-end">
                  <input
                    id="use-reranker"
                    type="checkbox"
                    checked={useReranker}
                    onChange={(event) => setUseReranker(event.target.checked)}
                    disabled={loading}
                    className="rounded border-white/[0.09] bg-navy-950/60 text-electric-500 focus:ring-electric-500/30"
                  />
                  <span className="ml-2 text-xs text-slate-300">Apply reranker</span>
                </label>
              </div>

              <div className="grid gap-3 sm:grid-cols-3">
                <label className="block">
                  <span className="field-label">Domain filter</span>
                  <input
                    value={domainFilter}
                    onChange={(event) => setDomainFilter(event.target.value)}
                    placeholder="e.g. aerodynamics_cfd"
                    className="field text-xs"
                    disabled={loading}
                  />
                </label>
                <label className="block">
                  <span className="field-label">Year min</span>
                  <input
                    type="number"
                    value={yearMin ?? ''}
                    onChange={(event) => setYearMin(Number(event.target.value) || null)}
                    className="field text-xs font-mono"
                    disabled={loading}
                  />
                </label>
                <label className="block">
                  <span className="field-label">Year max</span>
                  <input
                    type="number"
                    value={yearMax ?? ''}
                    onChange={(event) => setYearMax(Number(event.target.value) || null)}
                    className="field text-xs font-mono"
                    disabled={loading}
                  />
                </label>
              </div>

              <button
                onClick={runSearch}
                disabled={loading || !query.trim() || apiStatus === 'unavailable'}
                className="btn-solid w-full flex items-center justify-center gap-2 text-sm"
              >
                {loading ? (
                  <>
                    <Loader2 className="h-4 w-4 animate-spin" />
                    Retrieving…
                  </>
                ) : (
                  <>
                    <Play className="h-4 w-4" />
                    Search Knowledge API
                  </>
                )}
              </button>
            </div>

            {error && (
              <div className="rounded-lg border border-danger-400/30 bg-danger-400/10 p-3">
                <div className="flex items-start gap-2">
                  <XCircle className="mt-0.5 h-4 w-4 text-danger-400 shrink-0" />
                  <div className="min-w-0">
                    <p className="text-xs font-medium text-danger-400">Request failed</p>
                    <p className="mt-0.5 text-[10px] text-slate-500 break-words">{error}</p>
                  </div>
                </div>
              </div>
            )}
          </Panel>

          {/* Query history */}
          {history.length > 0 && (
            <Panel
              title="Query history (session)"
              subtitle="Select a previous query to review its response."
              bodyClassName="p-3"
            >
              <div className="space-y-2 max-h-[280px] overflow-y-auto">
                {history.map((entry, index) => (
                  <button
                    key={index}
                    onClick={() => loadHistoryEntry(entry)}
                    className={cn(
                      'flex w-full items-center gap-3 px-3 py-2 rounded-lg text-left transition-colors',
                      response?.query === entry.query
                        ? 'bg-electric-500/[0.08] border border-electric-500/30'
                        : 'hover:bg-white/[0.02] border border-transparent',
                    )}
                  >
                    <span className="shrink-0 font-mono text-[10px] text-slate-500">
                      {formatTime(new Date().toISOString())}
                    </span>
                    <span className="flex-1 min-w-0 truncate text-xs text-slate-300">{entry.query}</span>
                    <span className="shrink-0 font-mono text-[10px]">
                      {entry.diagnostics.total_latency_ms.toFixed(0)} ms
                    </span>
                  </button>
                ))}
                <button
                  onClick={clearHistory}
                  className="w-full py-1.5 text-[10px] text-slate-500 hover:text-white"
                >
                  Clear history
                </button>
              </div>
            </Panel>
          )}
        </div>

        {/* Generated answer */}
        <div className="lg:col-span-5">
          <Panel
            title="Generated answer"
            subtitle="Grounded answer produced by the Knowledge Service (opt-in)."
            bodyClassName="space-y-2 p-3"
          >
            {loading && !response && (
              <div className="flex flex-col items-center justify-center gap-2 py-6 text-center">
                <Loader2 className="h-6 w-6 animate-spin text-electric-400" />
                <p className="text-xs text-slate-400">Contacting Knowledge API…</p>
              </div>
            )}

            {!loading && !response && !error && (
              <EmptyState
                icon={<FileText className="h-5 w-5" />}
                title="No query executed yet"
                description="Submit a question from the workspace to see the generated answer and retrieved evidence."
              />
            )}

            {response && (
              <>
                <div className="flex items-center justify-between gap-2">
                  <span className={cn('text-[10px] uppercase tracking-wider font-medium', statusColor(answer?.status ?? null))}>
                    {answer?.status ?? 'No answer'}
                  </span>
                  {answer?.provider && (
                    <span className="badge-neutral text-[10px]">
                      {answer.provider}{answer.model ? ` · ${answer.model}` : ''}
                    </span>
                  )}
                </div>

                {answer?.status === 'DISABLED' && (
                  <div className="rounded-lg border border-white/[0.06] bg-white/[0.02] p-3">
                    <p className="text-[11px] text-slate-400">
                      Answer generation is disabled by the server configuration
                      (``AEROGUARD_ANSWER_GENERATION_ENABLED=false``). Enable it on the
                      Knowledge Service and retry with "Generate grounded answer" checked.
                    </p>
                  </div>
                )}

                {answer?.status === 'GENERATION_FAILED' && (
                  <div className="rounded-lg border border-danger-400/30 bg-danger-400/10 p-3">
                    <p className="text-xs font-medium text-danger-400">Generation failed</p>
                    {answer.failure_kind && (
                      <p className="mt-0.5 text-[10px] text-slate-500">
                        {answer.failure_kind}{answer.latency_ms != null ? ` · ${answer.latency_ms.toFixed(0)} ms` : ''}
                      </p>
                    )}
                    {answer.limitations.length > 0 && (
                      <p className="mt-1 text-[10px] text-slate-500 break-words">
                        {answer.limitations[0]}
                      </p>
                    )}
                    <p className="mt-1 text-[11px] text-slate-400">
                      Retrieval succeeded; no answer text was fabricated.
                    </p>
                  </div>
                )}

                {answer?.answer && (
                  <div className="rounded-lg border border-electric-500/30 bg-electric-500/5 p-4">
                    <p className="text-sm leading-relaxed text-slate-200 whitespace-pre-line">
                      {answer.answer}
                    </p>
                    {answer.citations.length > 0 && (
                      <div className="mt-3 border-t border-white/[0.05] pt-3">
                        <p className="mb-2 text-[9px] uppercase tracking-wider text-slate-500">Answer citations</p>
                        <div className="flex flex-wrap gap-2">
                          {answer.citations.map((citation, index) => (
                            <span
                              key={index}
                              className="badge-neutral text-[10px] truncate max-w-[200px]"
                            >
                              [{index + 1}] {citation.filename} p.{citation.page_start}
                            </span>
                          ))}
                        </div>
                      </div>
                    )}
                    {answer.missing_information.length > 0 && (
                      <div className="mt-3">
                        <p className="mb-1 text-[9px] uppercase tracking-wider text-slate-500">Missing information</p>
                        <ul className="list-disc list-inside text-xs text-slate-400 space-y-1">
                          {answer.missing_information.map((item) => (
                            <li key={item}>{item}</li>
                          ))}
                        </ul>
                      </div>
                    )}
                    {answer.limitations.length > 0 && (
                      <div className="mt-3">
                        <p className="mb-1 text-[9px] uppercase tracking-wider text-slate-500">Limitations</p>
                        <ul className="list-disc list-inside text-xs text-slate-400 space-y-1">
                          {answer.limitations.map((item) => (
                            <li key={item}>{item}</li>
                          ))}
                        </ul>
                      </div>
                    )}
                    {answer.unsupported_claims.length > 0 && (
                      <div className="mt-3">
                        <p className="mb-1 text-[9px] uppercase tracking-wider text-slate-500">Unsupported claims</p>
                        <ul className="list-disc list-inside text-xs text-slate-400 space-y-1">
                          {answer.unsupported_claims.map((item) => (
                            <li key={item}>{item}</li>
                          ))}
                        </ul>
                      </div>
                    )}
                  </div>
                )}

                {!answer && response.abstained && (
                  <div className="rounded-lg border border-warn-400/30 bg-warn-400/10 p-3">
                    <p className="text-xs font-medium text-warn-400">Retrieval abstained</p>
                    <p className="mt-0.5 text-[10px] text-slate-500">{response.abstain_reason}</p>
                  </div>
                )}
              </>
            )}
          </Panel>
        </div>
      </div>

      {/* Evidence panel */}
      <Panel
        title="Retrieved evidence"
        subtitle={passages.length ? `${passages.length} passage${passages.length === 1 ? '' : 's'} returned` : 'No passages'}
        bodyClassName="p-0"
      >
        {passages.length === 0 && !loading && !error && (
          <div className="p-3 text-center">
            <EmptyState
              icon={<FileText className="h-5 w-5" />}
              title="No retrieved evidence"
              description="Submit a query to retrieve passages from the knowledge index."
            />
          </div>
        )}
        {passages.length > 0 && (
          <div className="divide-y divide-white/[0.05]">
            {passages.map((passage, index) => (
              <PassageItem
                key={passage.chunk_id}
                passage={passage}
                index={index}
                expanded={expandedPassage === passage.citation_id}
                onToggle={(id) => setExpandedPassage(expandedPassage === id ? null : id)}
              />
            ))}
          </div>
        )}
      </Panel>

      {/* Evidence assessment */}
      {response && (
        <Panel
          title="Evidence assessment"
          subtitle="Verification state and claims returned by the Knowledge Service."
          bodyClassName="space-y-3 p-3"
        >
          {diagnostics?.evidence_verification ? (
            <div className="space-y-3">
              <InfoRow
                label="State"
                value={
                  <span className={cn('font-mono text-xs', statusColor(passageDecisionState(diagnostics.evidence_verification as EvidenceVerification)))}>
                    {(diagnostics.evidence_verification as EvidenceVerification).decision?.state ?? '—'}
                  </span>
                }
              />
              <InfoRow
                label="Supported essential"
                value={String((diagnostics.evidence_verification as EvidenceVerification).decision?.supported_essential ?? 0)}
              />
              <InfoRow
                label="Total essential"
                value={String((diagnostics.evidence_verification as EvidenceVerification).decision?.total_essential ?? 0)}
              />
              {((diagnostics.evidence_verification as EvidenceVerification).decision?.unsupported_essential ?? []).length > 0 && (
                <div>
                  <p className="mb-1 text-[9px] uppercase tracking-wider text-slate-500">Unsupported essential claims</p>
                  <ul className="list-disc list-inside text-xs text-slate-400 space-y-1">
                    {((diagnostics.evidence_verification as EvidenceVerification).decision?.unsupported_essential ?? []).map((claim) => (
                      <li key={claim}>{claim}</li>
                    ))}
                  </ul>
                </div>
              )}
              {((diagnostics.evidence_verification as EvidenceVerification).decision?.contradiction_claims ?? []).length > 0 && (
                <div>
                  <p className="mb-1 text-[9px] uppercase tracking-wider text-slate-500">Contradicted claims</p>
                  <ul className="list-disc list-inside text-xs text-slate-400 space-y-1">
                    {((diagnostics.evidence_verification as EvidenceVerification).decision?.contradiction_claims ?? []).map((claim) => (
                      <li key={claim}>{claim}</li>
                    ))}
                  </ul>
                </div>
              )}
              {Object.keys((diagnostics.evidence_verification as EvidenceVerification).claims ?? {}).length > 0 && (
                <div>
                  <p className="mb-2 text-[9px] uppercase tracking-wider text-slate-500">Per-claim verifications</p>
                  <div className="space-y-1">
                    {Object.entries((diagnostics.evidence_verification as EvidenceVerification).claims ?? {}).map(([claimId, verification]) => (
                      <div
                        key={claimId}
                        className="rounded-lg border border-white/[0.06] bg-white/[0.02] p-2"
                      >
                        <div className="flex items-center justify-between text-[10px] mb-1">
                          <span className="font-mono text-slate-400">{claimId}</span>
                          <span
                            className={cn('font-mono text-xs', statusColor((verification.label as RagAnswerStatus | undefined) ?? null))}
                          >
                            {verification.label ?? '—'}
                          </span>
                        </div>
                        {verification.rationale && (
                          <p className="text-[10px] leading-relaxed text-slate-300">
                            {verification.rationale}
                          </p>
                        )}
                      </div>
                    ))}
                  </div>
                </div>
              )}
              {(diagnostics.evidence_verification as EvidenceVerification).failure_kind && (
                <InfoRow label="Failure kind" value={(diagnostics.evidence_verification as EvidenceVerification).failure_kind ?? '—'} />
              )}
              {(diagnostics.evidence_verification as EvidenceVerification).used_fallback != null && (
                <InfoRow label="Used fallback" value={String((diagnostics.evidence_verification as EvidenceVerification).used_fallback)} />
              )}
            </div>
          ) : (
            <div className="rounded-lg border border-white/[0.06] bg-white/[0.02] p-3">
              <p className="text-xs text-slate-400">
                Evidence verification is not enabled for this request. It is opt-in via the
                Knowledge Service configuration (``AEROGUARD_EVIDENCE_VERIFICATION_ENABLED`` or
                semantic verifier provider).
              </p>
            </div>
          )}
        </Panel>
      )}

      {/* Performance monitoring */}
      {response && (
        <Panel
          title="Performance monitoring"
          subtitle="Timings and counts from the API response."
          bodyClassName="space-y-3 p-3"
        >
          <div className="grid gap-3 sm:grid-cols-2">
            <StatCard
              label="Total latency"
              value={diagnostics?.total_latency_ms.toFixed(0) ?? '—'}
              unit="ms"
              icon={<Clock3 className="h-4 w-4" />}
              tone="blue"
              detail="End-to-end request time"
            />
            <StatCard
              label="Retrieved passages"
              value={String(diagnostics?.returned ?? 0)}
              icon={<FileText className="h-4 w-4" />}
              tone="cyan"
              detail="Passages returned after dedup"
            />
            <StatCard
              label="Answer status"
              value={answer?.status ?? '—'}
              icon={<CheckCircle2 className="h-4 w-4" />}
              tone={answer ? 'green' : 'neutral'}
              detail={answer?.status === 'DISABLED' ? 'Generation disabled' : ''}
            />
            <StatCard
              label="Embedding model"
              value={diagnostics?.embedding_model ?? '—'}
              icon={<FileText className="h-4 w-4" />}
              tone="neutral"
              detail={diagnostics?.vector_backend ?? ''}
            />
          </div>

          <div className="rounded-lg border border-white/[0.06] bg-white/[0.02] p-3">
            <p className="mb-2 text-[9px] uppercase tracking-wider text-slate-500">Stage timings</p>
            <div className="space-y-1.5">
              {Object.entries(diagnostics?.timings_ms ?? {}).map(([stage, ms]) => (
                <div key={stage} className="flex items-center justify-between text-[10px]">
                  <span className="text-slate-500">{stage.replace(/_/g, ' ')}</span>
                  <span className="font-mono text-slate-300">{ms.toFixed(1)} ms</span>
                </div>
              ))}
              {answer?.latency_ms != null && (
                <div className="flex items-center justify-between text-[10px]">
                  <span className="text-slate-500">Answer generation</span>
                  <span className="font-mono text-slate-300">{answer.latency_ms.toFixed(1)} ms</span>
                </div>
              )}
              {(!diagnostics?.timings_ms || Object.keys(diagnostics.timings_ms).length === 0) && !answer?.latency_ms && (
                <p className="text-[10px] text-slate-500">No stage-level timings returned by the API.</p>
              )}
            </div>
          </div>

          <div className="space-y-1 text-[10px] text-slate-500">
            <div className="flex items-center gap-1.5">
              <Check className="h-3 w-3 text-slate-400" />
              <span>Strategy: <span className="font-mono">{diagnostics?.strategy}</span></span>
            </div>
            {diagnostics?.reranker_applied && (
              <div className="flex items-center gap-1.5">
                <Check className="h-3 w-3 text-success-400" />
                <span>Reranker: <span className="font-mono">{diagnostics.reranker_model ?? 'applied'}</span></span>
              </div>
            )}
            {diagnostics?.warnings && diagnostics.warnings.length > 0 && (
              <div className="flex items-center gap-1.5 text-warn-400">
                <AlertTriangle className="h-3 w-3" />
                <span className="font-mono">{diagnostics.warnings.join('; ')}</span>
              </div>
            )}
          </div>
        </Panel>
      )}
    </div>
  )
}
