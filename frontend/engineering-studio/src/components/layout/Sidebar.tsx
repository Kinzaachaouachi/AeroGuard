import { NavLink } from 'react-router-dom'
import {
  BookOpen,
  Box,
  CornerUpLeft,
  ChevronRight,
  FolderKanban,
  LayoutDashboard,
  Plane,
  Plus,
  Settings,
  ShieldCheck,
  Sliders,
} from 'lucide-react'
import { cn } from '../../utils'
import { useApp } from '../../app/store'
import { StatusDot } from '../ui'

const NAV_ITEMS = [
  { to: '/', label: 'Dashboard', icon: LayoutDashboard, end: true },
  { to: '/return', label: 'Return to AeroGuard', icon: CornerUpLeft, end: true },
  { to: '/design', label: 'New Design', icon: Plus, end: true },
  { to: '/projects', label: 'My Projects', icon: FolderKanban, end: false },
  { to: '/knowledge', label: 'Knowledge Base', icon: BookOpen, end: false },
  { to: '/settings', label: 'Settings', icon: Settings, end: false },
]

export function Sidebar({ mobileOpen, onClose }: { mobileOpen: boolean; onClose: () => void }) {
  const { createProject, projects } = useApp()
  const activeCount = projects.filter((project) => project.stage !== 'modeling').length

  return (
    <>
      {mobileOpen && <button aria-label="Close navigation" className="fixed inset-0 z-30 bg-navy-900/70 lg:hidden" onClick={onClose} />}
      <aside
        className={cn(
          'fixed inset-y-0 left-0 z-40 flex w-[272px] flex-col border-r border-white/[0.06] bg-navy-900/95 backdrop-blur-xl transition-transform duration-200 lg:translate-x-0',
          mobileOpen ? 'translate-x-0' : '-translate-x-full',
        )}
      >
        <div className="flex h-[72px] shrink-0 items-center gap-3 border-b border-white/[0.06] px-5">
          <div className="relative flex h-9 w-9 items-center justify-center rounded-lg border border-electric-500/40 bg-electric-500/10">
            <div className="absolute inset-0 rounded-lg bg-electric-500/10 blur-md" />
            <Plane className="relative h-[18px] w-[18px] text-electric-400" strokeWidth={1.8} />
          </div>
          <div>
            <p className="text-[15px] font-semibold leading-none tracking-tight text-white">AeroGuard</p>
            <p className="mt-1 text-[9px] font-medium uppercase tracking-[0.16em] text-slate-500">Structural Intelligence</p>
          </div>
        </div>

        <nav className="mt-4 flex-1 space-y-1 px-3">
          <p className="eyebrow mb-2 px-2">Workspace</p>
          {NAV_ITEMS.map((item) => (
            <NavLink
              key={item.to}
              to={item.to}
              end={item.end}
              onClick={() => {
                onClose()
                if (item.to === '/design') createProject()
              }}
              className={({ isActive }) =>
                cn(
                  'group flex items-center gap-3 rounded-lg px-3 py-2.5 text-[13px] font-medium transition-colors',
                  isActive
                    ? 'bg-electric-500/[0.12] text-electric-400 shadow-[inset_0_0_0_1px_rgba(43,140,255,0.18)]'
                    : 'text-slate-400 hover:bg-white/[0.04] hover:text-slate-100',
                )
              }
            >
              <item.icon className="h-[17px] w-[17px]" strokeWidth={1.8} />
              <span className="flex-1">{item.label}</span>
              {item.label === 'My Projects' && activeCount > 0 && (
                <span className="rounded bg-white/[0.07] px-1.5 py-0.5 font-mono text-[10px] text-slate-400">{activeCount}</span>
              )}
            </NavLink>
          ))}

          <div className="mt-6">
            <p className="eyebrow mb-2 px-2">Analysis</p>
            <div className="space-y-1 rounded-lg border border-white/[0.06] bg-white/[0.02] px-3 py-2.5">
              <div className="flex items-center justify-between text-[11px]">
                <span className="flex items-center gap-2 text-slate-400">
                  <Box className="h-3.5 w-3.5" /> Active designs
                </span>
                <span className="font-mono text-slate-300">{activeCount}</span>
              </div>
              <div className="mt-2 flex items-center justify-between text-[11px]">
                <span className="flex items-center gap-2 text-slate-400">
                  <ShieldCheck className="h-3.5 w-3.5" /> Solver engine
                </span>
                <span className="font-mono text-success-400">Ready</span>
              </div>
            </div>
          </div>

          <div className="mt-6">
            <p className="eyebrow mb-2 px-2">Developer tools</p>
            <NavLink
              to="/developer/rag-playground"
              end={false}
              onClick={onClose}
              className={({ isActive }) =>
                cn(
                  'group flex items-center gap-3 rounded-lg px-3 py-2.5 text-[13px] font-medium transition-colors',
                  isActive
                    ? 'bg-electric-500/[0.12] text-electric-400 shadow-[inset_0_0_0_1px_rgba(43,140,255,0.18)]'
                    : 'text-slate-400 hover:bg-white/[0.04] hover:text-slate-100',
                )
              }
            >
              <Sliders className="h-[17px] w-[17px]" strokeWidth={1.8} />
              <span className="flex-1">RAG Playground</span>
            </NavLink>
          </div>
        </nav>

        <div className="shrink-0 border-t border-white/[0.06] p-3">
          <div className="mb-3 flex items-center gap-2 rounded-lg border border-white/[0.06] bg-white/[0.02] px-3 py-2">
            <StatusDot tone="green" pulse />
            <span className="flex-1 text-[11px] text-slate-400">All systems operational</span>
            <span className="font-mono text-[10px] text-success-400">99.98%</span>
          </div>
          <div className="flex items-center gap-3 rounded-lg px-2 py-1.5">
            <div className="flex h-8 w-8 items-center justify-center rounded-full border border-electric-500/30 bg-electric-500/15 text-xs font-semibold text-electric-400">
              AK
            </div>
            <div className="min-w-0 flex-1">
              <p className="truncate text-xs font-medium text-slate-200">A. Kowalski</p>
              <p className="truncate text-[10px] text-slate-500">Structural Engineer</p>
            </div>
            <ChevronRight className="h-3.5 w-3.5 text-slate-600" />
          </div>
          <p className="mt-2 px-2 font-mono text-[9px] text-slate-600">v0.9.4 · prototype build</p>
        </div>
      </aside>
    </>
  )
}
