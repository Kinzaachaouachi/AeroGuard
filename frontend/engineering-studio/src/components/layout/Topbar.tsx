import { Bell, ChevronRight, Menu, Search } from 'lucide-react'
import { useLocation, useNavigate } from 'react-router-dom'
import { useState, type FormEvent } from 'react'
import { useApp } from '../../app/store'

const LABELS: Record<string, string> = {
  '': 'Dashboard',
  design: 'New Design',
  workflow: 'Agentic Workflow',
  results: 'Engineering Results',
  studio: '3D Modeling Studio',
  projects: 'My Projects',
  knowledge: 'Knowledge Base',
  settings: 'Settings',
  return: 'Return to AeroGuard',
  developer: 'Developer Tools',
}

export function Topbar({ onMenu }: { onMenu: () => void }) {
  const location = useLocation()
  const navigate = useNavigate()
  const { showToast } = useApp()
  const [query, setQuery] = useState('')

  const segment = location.pathname.split('/').filter(Boolean)[0] ?? ''
  const label = LABELS[segment] ?? 'Workspace'

  const onSearch = (event: FormEvent) => {
    event.preventDefault()
    navigate(query.trim() ? `/projects?q=${encodeURIComponent(query.trim())}` : '/projects')
  }

  return (
    <header className="sticky top-0 z-20 flex h-14 shrink-0 items-center gap-3 border-b border-white/[0.06] bg-navy-950/90 px-4 backdrop-blur-xl sm:px-5">
      <button onClick={onMenu} className="rounded-md p-2 text-slate-400 hover:bg-white/5 hover:text-white lg:hidden" aria-label="Open navigation">
        <Menu className="h-5 w-5" />
      </button>

      <div className="flex min-w-0 items-center gap-2 text-xs">
        <span className="hidden text-slate-500 sm:inline">Workspace</span>
        <ChevronRight className="hidden h-3 w-3 text-slate-700 sm:inline" />
        <span className="truncate font-medium text-slate-200">{label}</span>
      </div>

      <div className="ml-auto flex items-center gap-2">
        <form onSubmit={onSearch} className="relative hidden md:block">
          <Search className="pointer-events-none absolute left-3 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-slate-600" />
          <input
            value={query}
            onChange={(event) => setQuery(event.target.value)}
            placeholder="Search projects…"
            className="w-52 rounded-lg border border-white/[0.07] bg-white/[0.03] py-2 pl-9 pr-3 text-xs text-slate-200 placeholder:text-slate-600 focus:border-electric-500/50 focus:outline-none"
          />
        </form>

        <button
          onClick={() => showToast('No new notifications', 'The prototype has no live notification feed.', 'info')}
          className="relative rounded-lg border border-white/[0.07] bg-white/[0.03] p-2 text-slate-400 transition-colors hover:text-white"
          aria-label="Notifications"
        >
          <Bell className="h-4 w-4" />
          <span className="absolute right-1.5 top-1.5 h-1.5 w-1.5 rounded-full bg-electric-400" />
        </button>

      </div>
    </header>
  )
}
