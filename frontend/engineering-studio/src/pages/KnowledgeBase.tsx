import {
  useCallback,
  useEffect,
  useMemo,
  useState,
  type KeyboardEvent,
} from 'react'
import {
  BookOpen,
  FileSearch,
  FileText,
  GraduationCap,
  Search,
  ShieldCheck,
  Wrench,
  Dot,
} from 'lucide-react'
import { ragApi, type RagDocumentDetail } from '../services/ragApi'
import { cn } from '../utils'
import type { KnowledgeDocument, KnowledgeDocumentType } from '../types'
import { toKnowledgeDocument } from '../types/rag'
import { EmptyState, PageHeader, Panel } from '../components/ui'

const TYPE_ICONS: Record<KnowledgeDocumentType, typeof FileText> = {
  'Research Paper': GraduationCap,
  'Technical Manual': Wrench,
  Standard: ShieldCheck,
  'Design Guideline': FileText,
}

const DEFAULT_LIMIT = 500

type ApiStatus = 'checking' | 'ok' | 'unavailable'

export default function KnowledgeBase() {
  const [documents, setDocuments] = useState<KnowledgeDocument[]>([])
  const [detail, setDetail] = useState<RagDocumentDetail | null>(null)
  const [excerpt, setExcerpt] = useState<string | null>(null)
  const [query, setQuery] = useState('')
  const [category, setCategory] = useState('All categories')
  const [type, setType] = useState('All types')
  const [selectedId, setSelectedId] = useState('')
  const [loading, setLoading] = useState(true)
  const [detailLoading, setDetailLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [apiStatus, setApiStatus] = useState<ApiStatus>('checking')

  const categories = useMemo(
    () => ['All categories', ...Array.from(new Set(documents.map((doc) => doc.category)))],
    [documents],
  )
  const types = useMemo(
    () => ['All types', ...Array.from(new Set(documents.map((doc) => doc.type)))],
    [documents],
  )

  // ------------------------------------------------------------------
  // API connectivity + document loading
  // ------------------------------------------------------------------

  const checkHealth = useCallback(async () => {
    setApiStatus('checking')
    try {
      await ragApi.ready()
      setApiStatus('ok')
    } catch {
      setApiStatus('unavailable')
    }
  }, [])

  const loadDocuments = useCallback(async () => {
    setLoading(true)
    setError(null)
    try {
      const data = await ragApi.listDocuments({ limit: DEFAULT_LIMIT })
      setDocuments(data.items.map(toKnowledgeDocument))
    } catch (caught) {
      const message =
        caught instanceof Error ? caught.message : 'Failed to load knowledge documents'
      setError(message)
      setDocuments([])
      setApiStatus('unavailable')
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => {
    void checkHealth()
    void loadDocuments()
  }, [checkHealth, loadDocuments])

  // ------------------------------------------------------------------
  // Filtering
  // ------------------------------------------------------------------

  const filtered = useMemo(() => {
    const lower = query.trim().toLowerCase()
    return documents.filter((doc) => {
      const matchesQuery =
        !lower ||
        doc.title.toLowerCase().includes(lower) ||
        doc.summary.toLowerCase().includes(lower) ||
        doc.tags.some((tag) => tag.toLowerCase().includes(lower))
      const matchesCategory = category === 'All categories' || doc.category === category
      const matchesType = type === 'All types' || doc.type === type
      return matchesQuery && matchesCategory && matchesType
    })
  }, [documents, query, category, type])

  const selected = filtered.find((doc) => doc.id === selectedId) ?? filtered[0]

  // ------------------------------------------------------------------
  // Document selection -> detail + excerpt
  // ------------------------------------------------------------------

  const handleSelect = useCallback(
    (id: string) => {
      setSelectedId(id)
      setDetail(null)
      setExcerpt(null)
    },
    [],
  )

  useEffect(() => {
    if (!selected) {
      setDetail(null)
      setExcerpt(null)
      return
    }

    const docId = Number(selected.id)
    let cancelled = false

    const loadDetail = async () => {
      setDetailLoading(true)
      try {
        const [detailData, chunkData] = await Promise.all([
          ragApi.getDocument(docId),
          ragApi.getDocumentChunks(docId, { limit: 1 }),
        ])
        if (cancelled) return
        setDetail(detailData)
        setExcerpt(chunkData[0]?.text ?? null)
      } catch {
        if (cancelled) return
        setDetail(null)
        setExcerpt(null)
      } finally {
        if (!cancelled) setDetailLoading(false)
      }
    }

    void loadDetail()
    return () => {
      cancelled = true
    }
  }, [selected])

  // ------------------------------------------------------------------
  // Render
  // ------------------------------------------------------------------

  return (
    <div className="animate-fade-in">
      <PageHeader
        eyebrow="Engineering knowledge"
        title="Knowledge Base"
        description={
          apiStatus === 'ok'
            ? 'Live corpus from the AeroGuard RAG knowledge service.'
            : 'The live Knowledge API is unavailable. No sample corpus is shown.'
        }
        actions={
          <span className={cn('badge px-2 py-1 text-[10px]', apiStatusBadgeClass(apiStatus))}>
            {apiStatus === 'ok' ? (
              <>
                <Dot className="mr-1 h-2 w-2 fill-current" />
                Live · RAG API
              </>
            ) : 'Unavailable · RAG API'}
          </span>
        }
      />

      {apiStatus === 'unavailable' && !error ? null : null}

      <div className="grid gap-4 xl:grid-cols-[320px_minmax(0,1fr)_360px]">
        <Panel
          title="Categories"
          subtitle="Filter the document corpus"
          className="xl:flex xl:h-[calc(100vh-215px)] xl:flex-col"
          bodyClassName="space-y-3 p-3 xl:min-h-0 xl:flex-1 xl:overflow-y-auto"
        >
          <div className="relative">
            <Search className="pointer-events-none absolute left-3 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-slate-600" />
            <input
              value={query}
              onChange={(event) => setQuery(event.target.value)}
              placeholder="Search documents…"
              className="field pl-9 text-xs"
              disabled={loading}
              onKeyDown={(event: KeyboardEvent<HTMLInputElement>) => {
                if (event.key === 'Enter') event.currentTarget.blur()
              }}
            />
          </div>
          <label className="block">
            <span className="field-label">Category</span>
            <select
              value={category}
              onChange={(event) => setCategory(event.target.value)}
              className="field text-xs"
              disabled={loading}
            >
              {categories.map((item) => <option key={item}>{item}</option>)}
            </select>
          </label>
          <label className="block">
            <span className="field-label">Reference type</span>
            <select
              value={type}
              onChange={(event) => setType(event.target.value)}
              className="field text-xs"
              disabled={loading}
            >
              {types.map((item) => <option key={item}>{item}</option>)}
            </select>
          </label>
          <div className="divider" />
          <div>
            <p className="eyebrow mb-2">Category counts</p>
            <div className="space-y-1.5">
              {categories.slice(1).map((item) => {
                const count = documents.filter((doc) => doc.category === item).length
                return (
                  <button
                    key={item}
                    onClick={() => setCategory(item)}
                    disabled={loading}
                    className="flex w-full items-center justify-between rounded-md px-2 py-1.5 text-[11px] text-slate-400 hover:bg-white/[0.04] hover:text-slate-200"
                  >
                    <span className={cn(category === item && 'text-electric-400')}>{item}</span>
                    <span className="font-mono text-slate-600">{count}</span>
                  </button>
                )
              })}
            </div>
          </div>
        </Panel>

        <Panel
          title={`${filtered.length} document${filtered.length === 1 ? '' : 's'}`}
          subtitle="Select a record to inspect its metadata"
          className="xl:flex xl:h-[calc(100vh-215px)] xl:flex-col"
          bodyClassName="p-0 xl:min-h-0 xl:flex-1 xl:overflow-y-auto"
        >
          {loading ? (
            <div className="flex h-full items-center justify-center text-xs text-slate-500">
              Loading knowledge base…
            </div>
          ) : filtered.length === 0 ? (
            <EmptyState
              icon={<FileSearch className="h-5 w-5" />}
              title="No documents found"
              description="Try another search term or clear the filters."
            />
          ) : (
            <div className="divide-y divide-white/[0.05]">
              {filtered.map((doc) => {
                const Icon = TYPE_ICONS[doc.type]
                return (
                  <button
                    key={doc.id}
                    onClick={() => handleSelect(doc.id)}
                    className={cn(
                      'flex w-full items-start gap-3 px-4 py-2.5 text-left transition-colors',
                      selected?.id === doc.id
                        ? 'bg-electric-500/[0.08]'
                        : 'hover:bg-white/[0.02]',
                    )}
                  >
                    <span className={cn(
                      'mt-0.5 flex h-8 w-8 shrink-0 items-center justify-center rounded-md border',
                      selected?.id === doc.id
                        ? 'border-electric-500/30 bg-electric-500/10 text-electric-400'
                        : 'border-white/[0.07] bg-white/[0.03] text-slate-500',
                    )}>
                      <Icon className="h-4 w-4" />
                    </span>
                    <div className="min-w-0 flex-1">
                      <p className="truncate text-xs font-medium text-slate-100">{doc.title}</p>
                      <p className="mt-1 line-clamp-2 text-[11px] leading-relaxed text-slate-500">
                        {doc.summary}
                      </p>
                      <div className="mt-1.5 flex flex-wrap items-center gap-2 text-[10px] text-slate-600">
                        <span className="badge-neutral">{doc.type}</span>
                        <span>{doc.source}</span>
                        <span>·</span>
                        <span>{doc.year}</span>
                      </div>
                    </div>
                  </button>
                )
              })}
            </div>
          )}
        </Panel>

        <Panel
          title="Document preview"
          subtitle="Metadata and excerpt"
          className="xl:flex xl:h-[calc(100vh-215px)] xl:flex-col"
          bodyClassName="p-3 xl:min-h-0 xl:flex-1 xl:overflow-y-auto"
        >
          {loading || detailLoading ? (
            <div className="flex h-full items-center justify-center text-xs text-slate-500">
              Loading document…
            </div>
          ) : selected ? (
            <DocumentPreview document={selected} detail={detail} excerpt={excerpt} />
          ) : (
            <EmptyState
              icon={<BookOpen className="h-5 w-5" />}
              title="No document selected"
              description="Choose a record to preview it."
            />
          )}
        </Panel>
      </div>

      {error && (
        <div className="mt-4 rounded-lg border border-danger-400/30 bg-danger-400/10 p-3">
          <div className="flex items-start gap-2">
            <AlertTrianglePlaceholder />
            <div className="min-w-0">
              <p className="text-xs font-medium text-danger-400">
                Knowledge API unavailable — no sample data is being shown
              </p>
              <p className="mt-0.5 text-[10px] text-slate-500">{error}</p>
            </div>
          </div>
        </div>
      )}
    </div>
  )
}

function apiStatusBadgeClass(status: ApiStatus): string {
  switch (status) {
    case 'ok':
      return 'bg-success-500/10 border-success-500/20 text-success-400'
    case 'unavailable':
      return 'bg-warn-400/10 border-warn-400/20 text-warn-400'
    default:
      return 'bg-white/[0.05] border-white/10 text-slate-400'
  }
}

function AlertTrianglePlaceholder() {
  return (
    <span className="mt-0.5 h-4 w-4 text-danger-400 shrink-0">
      <svg
        width="16"
        height="16"
        viewBox="0 0 24 24"
        fill="none"
        stroke="currentColor"
        strokeWidth="2"
        strokeLinecap="round"
        strokeLinejoin="round"
      >
        <path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0" />
        <line x1="12" y1="9" x2="12" y2="13" />
        <line x1="12" y1="17" x2="12" y2="17" />
      </svg>
    </span>
  )
}

function DocumentPreview({
  document,
  detail,
  excerpt,
}: {
  document: KnowledgeDocument
  detail: RagDocumentDetail | null
  excerpt: string | null
}) {
  const Icon = TYPE_ICONS[document.type]
  const sections = detail?.sections ?? []
  const chunkCount = detail?.chunk_count ?? 0

  return (
    <div className="space-y-3">
      <div className="flex items-start gap-3">
        <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-lg border border-electric-500/25 bg-electric-500/10 text-electric-400">
          <Icon className="h-5 w-5" />
        </div>
        <div>
          <h3 className="text-sm font-semibold leading-snug text-white">{document.title}</h3>
          <p className="mt-1 text-[11px] text-slate-500">
            {document.category} · {chunkCount} chunks
          </p>
        </div>
      </div>

      <div className="grid grid-cols-2 gap-2">
        {[
          ['Source', document.source],
          ['Type', document.type],
          ['Year', String(document.year || '—')],
          ['Pages', String(document.pages)],
          ['Domain', document.category],
          ['Chunks', String(chunkCount)],
        ].map(([label, value]) => (
          <div key={label} className="rounded-md border border-white/[0.06] bg-white/[0.02] p-2">
            <p className="text-[9px] uppercase tracking-wider text-slate-600">{label}</p>
            <p className="mt-0.5 truncate text-[11px] text-slate-300">{value}</p>
          </div>
        ))}
      </div>

      <div>
        <p className="eyebrow mb-1.5">Authors</p>
        <p className="text-[11px] text-slate-300">{document.authors}</p>
      </div>

      {document.tags.length > 0 && (
        <div>
          <p className="eyebrow mb-1.5">Tags</p>
          <div className="flex flex-wrap gap-1.5">
            {document.tags.map((tag) => (
              <span key={tag} className="badge-neutral">#{tag}</span>
            ))}
          </div>
        </div>
      )}

      <div>
        <p className="eyebrow mb-1.5">Summary</p>
        <p className="text-[11px] leading-relaxed text-slate-400">{document.summary}</p>
      </div>

      {excerpt && (
        <div>
          <p className="eyebrow mb-1.5">Excerpt</p>
          <blockquote className="rounded-lg border-l-2 border-electric-500/40 bg-white/[0.02] px-3 py-2.5 text-[11px] italic leading-relaxed text-slate-400">
            {excerpt}
          </blockquote>
        </div>
      )}

      {sections.length > 0 && (
        <div>
          <p className="eyebrow mb-1.5">Sections</p>
          <div className="space-y-1">
            {sections.slice(0, 12).map((section) => (
              <div
                key={section.id}
                className="rounded-md border border-white/[0.06] bg-white/[0.02] p-2"
              >
                <p className="text-[10px] font-medium text-slate-300 truncate">
                  {section.heading}
                </p>
                <p className="text-[9px] text-slate-500">
                  p. {section.page_start ?? '—'}{' '}
                  {section.page_end != null && section.page_end !== section.page_start
                    ? `– ${section.page_end}`
                    : ''}
                </p>
              </div>
            ))}
            {sections.length > 12 && (
              <p className="text-[10px] text-slate-500 mt-1">
                …and {sections.length - 12} more sections
              </p>
            )}
          </div>
        </div>
      )}

    </div>
  )
}
