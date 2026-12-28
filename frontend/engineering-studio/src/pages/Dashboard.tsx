import { ArrowRight, BookOpen, Box, Clock3, FolderKanban, Gauge, Layers3, Plus } from 'lucide-react'
import { useNavigate } from 'react-router-dom'
import { useEffect, useState } from 'react'
import { useApp } from '../app/store'
import { PageHeader, Panel, ProgressBar, ProjectStatusBadge, EmptyState, StatCard } from '../components/ui'
import { ragApi } from '../services/ragApi'
import { formatRelative } from '../utils'

export default function Dashboard() {
  const navigate = useNavigate()
  const { projects, createProject, setActiveProject } = useApp()
  const [knowledgeCount, setKnowledgeCount] = useState<number | null>(null)
  useEffect(() => {
    let active = true
    void ragApi.listDocuments({ limit: 1 }).then((response) => {
      if (active) setKnowledgeCount(response.total)
    }).catch(() => {
      if (active) setKnowledgeCount(null)
    })
    return () => { active = false }
  }, [])

  const active = projects.filter((project) => project.stage !== 'modeling')
  const executions = projects.flatMap((project) => project.executions ?? [])
  const activeExecutions = executions.filter((execution) => ['queued', 'running', 'waiting_for_approval', 'waiting_for_tool'].includes(execution.status)).length
  const completedReviews = executions.filter((execution) => execution.status === 'completed').length

  const recent = [...projects].sort((a, b) => +new Date(b.updatedAt) - +new Date(a.updatedAt)).slice(0, 3)

  const startDesign = () => {
    createProject()
    navigate('/design')
  }

  const openProject = (id: string, stage: string) => {
    setActiveProject(id)
    navigate(
      stage === 'requirements' ? '/design' : stage === 'workflow' ? `/workflow/${id}` : stage === 'results' ? `/results/${id}` : `/studio/${id}`,
    )
  }

  const hour = new Date().getHours()
  const greeting = hour < 12 ? 'Good morning' : hour < 18 ? 'Good afternoon' : 'Good evening'

  return (
    <div className="animate-fade-in">
      <PageHeader
        eyebrow="Mission overview"
        title={`${greeting}, A. Kowalski`}
        description="Live engineering requirements workspace. Start a brief or review work submitted to the Orchestration API."
        actions={
          <button onClick={startDesign} className="btn-solid">
            <Plus className="h-4 w-4" />
            New Design
          </button>
        }
      />

      <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
        <StatCard label="Tracked briefs" value={projects.length} icon={<FolderKanban className="h-4 w-4" />} detail="Browser workspace records" />
        <StatCard label="Active executions" value={activeExecutions} icon={<Gauge className="h-4 w-4" />} tone="cyan" detail="Reported by Orchestration" />
        <StatCard label="Completed reviews" value={completedReviews} icon={<Box className="h-4 w-4" />} tone="green" detail="Requirements executions" />
        <StatCard label="Knowledge documents" value={knowledgeCount ?? 'Unavailable'} icon={<BookOpen className="h-4 w-4" />} tone="amber" detail="Live RAG document API" />
      </div>

      <div className="mt-4 grid gap-4 xl:grid-cols-3">
        <Panel
          title="Active projects"
          subtitle="Designs currently in progress"
          className="xl:col-span-2"
          actions={
            <button onClick={() => navigate('/projects')} className="btn-ghost btn-sm">
              View all
              <ArrowRight className="h-3.5 w-3.5" />
            </button>
          }
          bodyClassName="p-0"
        >
          {active.length === 0 ? (
            <EmptyState
              icon={<FolderKanban className="h-5 w-5" />}
              title="No active projects"
              description="Start a new design to populate your workspace."
              action={<button onClick={startDesign} className="btn-primary btn-sm">Start a design</button>}
            />
          ) : (
            <div className="divide-y divide-white/[0.05]">
              {active.slice(0, 4).map((project) => {
                const progress = project.stage === 'requirements' ? 15 : project.stage === 'workflow' ? 45 + project.workflowStep * 3 : 92
                return (
                  <button
                    key={project.id}
                    onClick={() => openProject(project.id, project.stage)}
                    className="flex w-full items-center gap-4 px-4 py-2.5 text-left transition-colors hover:bg-white/[0.03]"
                  >
                    <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg border border-electric-500/20 bg-electric-500/[0.08] text-electric-400">
                      <Layers3 className="h-4 w-4" />
                    </div>
                    <div className="min-w-0 flex-1">
                      <div className="flex items-center gap-2">
                        <p className="truncate text-[13px] font-medium text-slate-100">{project.name}</p>
                        <ProjectStatusBadge status={project.status} />
                      </div>
                      <div className="mt-1.5 flex items-center gap-3">
                        <ProgressBar value={progress} className="max-w-[220px]" />
                        <span className="shrink-0 font-mono text-[10px] text-slate-500">{Math.min(100, Math.round(progress))}%</span>
                      </div>
                    </div>
                    <span className="hidden shrink-0 text-[11px] text-slate-500 sm:block">{formatRelative(project.updatedAt)}</span>
                    <ArrowRight className="h-3.5 w-3.5 shrink-0 text-slate-600" />
                  </button>
                )
              })}
            </div>
          )}
        </Panel>

        <Panel title="Execution activity" subtitle="Latest submissions stored by Orchestration" bodyClassName="p-0">
          <div className="divide-y divide-white/[0.05]">
            {projects.flatMap((project) => (project.executions ?? []).map((execution) => ({ project, execution })))
              .sort((a, b) => +new Date(b.execution.submittedAt) - +new Date(a.execution.submittedAt))
              .slice(0, 4).map(({ project, execution }) => (
                <button key={execution.executionId} onClick={() => { setActiveProject(project.id); navigate(`/workflow/${project.id}`) }} className="flex w-full items-center gap-3 px-4 py-3 text-left hover:bg-white/[0.03]">
                  <div className="flex h-7 w-7 items-center justify-center rounded-md border border-white/[0.07] bg-white/[0.03] text-slate-400"><Gauge className="h-3.5 w-3.5" /></div>
                  <div className="min-w-0 flex-1"><p className="truncate text-xs font-medium text-slate-200">{project.name}</p><p className="truncate text-[10px] text-slate-500">{execution.executionId} · {execution.status}</p></div>
                  <span className="flex items-center gap-1 text-[10px] text-slate-600"><Clock3 className="h-2.5 w-2.5" />{formatRelative(execution.submittedAt)}</span>
                </button>
              ))}
            {executions.length === 0 && <div className="p-4 text-xs text-slate-500">No live executions have been submitted from this browser yet.</div>}
          </div>
        </Panel>
      </div>

      <Panel title="Recent briefs" subtitle="Locally tracked briefs with live execution status" className="mt-4" bodyClassName="p-0">
        <div className="overflow-x-auto">
          <table className="w-full min-w-[680px] text-left">
            <thead>
              <tr className="border-b border-white/[0.06] text-[10px] uppercase tracking-wider text-slate-500">
                <th className="px-4 py-2 font-medium">Project</th>
                <th className="px-4 py-2 font-medium">Component</th>
                <th className="px-4 py-2 font-medium">Status</th>
                <th className="px-4 py-2 font-medium">Updated</th>
                <th className="px-4 py-2" />
              </tr>
            </thead>
            <tbody className="divide-y divide-white/[0.04]">
              {recent.map((project) => (
                <tr key={project.id} className="text-xs transition-colors hover:bg-white/[0.02]">
                  <td className="px-4 py-2.5 font-medium text-slate-200">{project.name}</td>
                  <td className="px-4 py-2.5 text-slate-400">{project.componentType || '—'}</td>
                  <td className="px-4 py-2.5"><ProjectStatusBadge status={project.status} /></td>
                  <td className="px-4 py-2.5 text-slate-500">{formatRelative(project.updatedAt)}</td>
                  <td className="px-4 py-2.5 text-right">
                    <button onClick={() => openProject(project.id, project.stage)} className="text-electric-400 hover:text-white">
                      Open <ArrowRight className="inline h-3 w-3" />
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Panel>
    </div>
  )
}
