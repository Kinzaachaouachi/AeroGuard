import { useEffect, useMemo, useState } from 'react'
import { useNavigate, useSearchParams } from 'react-router-dom'
import { ArrowRight, FolderKanban, Layers3, Plus, Search, Trash2 } from 'lucide-react'
import { useApp } from '../app/store'
import { formatDate, formatRelative } from '../utils'
import type { DesignProject, ProjectStatus } from '../types'
import { EmptyState, Modal, PageHeader, Panel, ProjectStatusBadge } from '../components/ui'
import { COMPONENT_TYPES, summarizeRequirements } from '../features/requirements/requirements'

const STATUSES: Array<ProjectStatus | 'All statuses'> = [
  'All statuses',
  'Requirements',
  'Optimizing',
  'Results Ready',
  'Completed',
]

export default function Projects() {
  const navigate = useNavigate()
  const { projects, createProject, deleteProject, setActiveProject, showToast } = useApp()
  const [searchParams, setSearchParams] = useSearchParams()
  const [query, setQuery] = useState(searchParams.get('q') ?? '')
  const [status, setStatus] = useState<string>('All statuses')
  const [component, setComponent] = useState('All components')
  const [detail, setDetail] = useState<DesignProject | null>(null)
  const [toDelete, setToDelete] = useState<DesignProject | null>(null)

  useEffect(() => {
    setQuery(searchParams.get('q') ?? '')
  }, [searchParams])

  const filtered = useMemo(() => {
    const lower = query.trim().toLowerCase()
    return projects.filter((project) => {
      const matchesQuery = !lower || project.name.toLowerCase().includes(lower) || project.componentType.toLowerCase().includes(lower)
      const matchesStatus = status === 'All statuses' || project.status === status
      const matchesComponent = component === 'All components' || project.componentType === component
      return matchesQuery && matchesStatus && matchesComponent
    })
  }, [projects, query, status, component])

  const open = (project: DesignProject) => {
    setActiveProject(project.id)
    setDetail(null)
    if (project.stage === 'requirements') navigate('/design')
    else if (project.stage === 'workflow') navigate(`/workflow/${project.id}`)
    else if (project.stage === 'results') navigate(`/results/${project.id}`)
    else navigate(`/studio/${project.id}`)
  }

  const startNew = () => {
    createProject()
    navigate('/design')
  }

  const confirmDelete = () => {
    if (!toDelete) return
    deleteProject(toDelete.id)
    showToast('Brief removed', `${toDelete.name} was removed from this browser workspace.`, 'warning')
    setToDelete(null)
    setDetail(null)
    navigate('/projects', { replace: true })
  }

  return (
    <div className="animate-fade-in">
      <PageHeader
        eyebrow="Workspace"
        title="My Projects"
        description="Browse browser-tracked briefs and open their live Orchestration executions. Project metadata is stored in this browser; execution state and reports are read from the backend."
        actions={
          <button onClick={startNew} className="btn-solid">
            <Plus className="h-4 w-4" />
            New Design
          </button>
        }
      />

      <Panel title={`${filtered.length} brief${filtered.length === 1 ? '' : 's'}`} subtitle="Filter browser-tracked briefs by status, component or search term" bodyClassName="p-0">
        <div className="flex flex-wrap items-center gap-2 border-b border-white/[0.06] p-2.5">
          <div className="relative min-w-[200px] flex-1">
            <Search className="pointer-events-none absolute left-3 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-slate-600" />
            <input
              value={query}
              onChange={(event) => {
                setQuery(event.target.value)
                setSearchParams(event.target.value ? { q: event.target.value } : {}, { replace: true })
              }}
              placeholder="Search projects…"
              className="field pl-9 text-xs"
            />
          </div>
          <select value={status} onChange={(event) => setStatus(event.target.value)} className="field w-auto min-w-[140px] text-xs">
            {STATUSES.map((item) => <option key={item}>{item}</option>)}
          </select>
          <select value={component} onChange={(event) => setComponent(event.target.value)} className="field w-auto min-w-[150px] text-xs">
            <option>All components</option>
            {COMPONENT_TYPES.map((item) => <option key={item}>{item}</option>)}
          </select>
        </div>

        {filtered.length === 0 ? (
          <EmptyState
            icon={<FolderKanban className="h-5 w-5" />}
            title="No projects match your filters"
            description="Adjust the search term or create a new design."
            action={<button onClick={startNew} className="btn-primary btn-sm">New Design</button>}
          />
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full min-w-[860px] text-left">
              <thead>
                <tr className="border-b border-white/[0.06] text-[10px] uppercase tracking-wider text-slate-500">
                  <th className="px-4 py-2 font-medium">Project</th>
                  <th className="px-4 py-2 font-medium">Component type</th>
                  <th className="px-4 py-2 font-medium">Status</th>
                  <th className="px-4 py-2 font-medium">Created</th>
                  <th className="px-4 py-2 font-medium">Updated</th>
                  <th className="px-4 py-2.5 text-right font-medium">Actions</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-white/[0.04]">
                {filtered.map((project) => (
                  <tr key={project.id} className="text-xs transition-colors hover:bg-white/[0.02]">
                    <td className="px-4 py-2.5">
                      <button onClick={() => setDetail(project)} className="flex items-center gap-2.5 text-left font-medium text-slate-100 hover:text-electric-400">
                        <span className="flex h-7 w-7 items-center justify-center rounded-md border border-electric-500/20 bg-electric-500/[0.08] text-electric-400">
                          <Layers3 className="h-3.5 w-3.5" />
                        </span>
                        {project.name}
                      </button>
                    </td>
                    <td className="px-4 py-2.5 text-slate-400">{project.componentType || '—'}</td>
                    <td className="px-4 py-2.5"><ProjectStatusBadge status={project.status} /></td>
                    <td className="px-4 py-2.5 text-slate-500">{formatDate(project.createdAt)}</td>
                    <td className="px-4 py-2.5 text-slate-500">{formatRelative(project.updatedAt)}</td>
                    <td className="px-4 py-2.5">
                      <div className="flex items-center justify-end gap-1">
                        <button onClick={() => setDetail(project)} className="rounded-md px-2 py-1 text-[11px] text-slate-400 hover:bg-white/5 hover:text-white">Details</button>
                        <button onClick={() => open(project)} className="btn-ghost btn-sm">
                          {project.stage === 'requirements' ? 'Continue' : 'Open'}
                          <ArrowRight className="h-3 w-3" />
                        </button>
                        <button onClick={() => setToDelete(project)} className="rounded-md p-1.5 text-slate-600 hover:bg-danger-400/10 hover:text-danger-400" aria-label="Delete project">
                          <Trash2 className="h-3.5 w-3.5" />
                        </button>
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </Panel>

      <Modal
        open={!!detail}
        onClose={() => setDetail(null)}
        title={detail?.name ?? ''}
        subtitle={detail ? `${detail.componentType} · created ${formatDate(detail.createdAt)}` : ''}
        footer={
          detail && (
            <>
              <button onClick={() => setDetail(null)} className="btn-ghost">Close</button>
              <button onClick={() => open(detail)} className="btn-solid">
                {detail.stage === 'requirements' ? 'Continue design' : 'Open project'}
                <ArrowRight className="h-4 w-4" />
              </button>
            </>
          )
        }
      >
        {detail && (
          <div className="space-y-4">
            <div className="flex items-center gap-2">
              <ProjectStatusBadge status={detail.status} />
              <span className="badge-neutral">Stage: {detail.stage}</span>
            </div>
            <div>
              <p className="eyebrow mb-2">Requirements brief</p>
              <pre className="whitespace-pre-wrap rounded-lg border border-white/[0.06] bg-navy-950/50 p-3 font-mono text-[11px] leading-relaxed text-slate-400">
                {summarizeRequirements(detail.requirements)}
              </pre>
            </div>
          </div>
        )}
      </Modal>

      <Modal
        open={!!toDelete}
        onClose={() => setToDelete(null)}
        title="Delete project"
        subtitle="This removes the browser brief and its local execution reference. It does not delete the backend execution."
        footer={
          <>
            <button onClick={() => setToDelete(null)} className="btn-ghost">Cancel</button>
            <button onClick={confirmDelete} className="btn-danger">
              <Trash2 className="h-4 w-4" />
              Delete
            </button>
          </>
        }
      >
        <p className="text-sm text-slate-300">
          Remove <span className="font-semibold text-white">{toDelete?.name}</span> from this browser? Its persisted execution remains in the Orchestration database.
        </p>
      </Modal>
    </div>
  )
}
