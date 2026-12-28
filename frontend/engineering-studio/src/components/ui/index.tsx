import {
  AlertTriangle,
  Check,
  CheckCircle2,
  Circle,
  CircleDashed,
  Clock3,
  Loader2,
  X,
  XCircle,
} from 'lucide-react'
import type { ReactNode } from 'react'
import { cn } from '../../utils'
import type { AgentStatus, ProjectStatus, ToastMessage } from '../../types'
import { useApp } from '../../app/store'

export function Panel({
  title,
  subtitle,
  actions,
  children,
  className,
  bodyClassName,
}: {
  title?: string
  subtitle?: string
  actions?: ReactNode
  children: ReactNode
  className?: string
  bodyClassName?: string
}) {
  return (
    <section className={cn('panel', className)}>
      {(title || actions) && (
        <header className="panel-header">
          <div>
            {title && <h2 className="panel-title">{title}</h2>}
            {subtitle && <p className="panel-subtitle">{subtitle}</p>}
          </div>
          {actions}
        </header>
      )}
      <div className={cn('p-3', bodyClassName)}>{children}</div>
    </section>
  )
}

export function PageHeader({
  eyebrow,
  title,
  description,
  actions,
}: {
  eyebrow?: string
  title: string
  description?: string
  actions?: ReactNode
}) {
  return (
    <div className="mb-4 flex flex-wrap items-start justify-between gap-3">
      <div>
        {eyebrow && <p className="eyebrow mb-1.5">{eyebrow}</p>}
        <h1 className="text-2xl font-semibold tracking-tight text-white">{title}</h1>
        {description && <p className="mt-1.5 max-w-2xl text-sm text-slate-400">{description}</p>}
      </div>
      {actions && <div className="flex flex-wrap items-center gap-2">{actions}</div>}
    </div>
  )
}

export function StatCard({
  label,
  value,
  unit,
  icon,
  tone = 'blue',
  detail,
}: {
  label: string
  value: string | number
  unit?: string
  icon?: ReactNode
  tone?: 'blue' | 'green' | 'cyan' | 'amber' | 'neutral'
  detail?: string
}) {
  const toneClass = {
    blue: 'text-electric-400 bg-electric-500/10 border-electric-500/20',
    green: 'text-success-400 bg-success-500/10 border-success-500/20',
    cyan: 'text-cyanx-400 bg-cyanx-500/10 border-cyanx-500/20',
    amber: 'text-warn-400 bg-warn-400/10 border-warn-400/20',
    neutral: 'text-slate-300 bg-white/[0.05] border-white/10',
  }[tone]

  return (
    <div className="panel p-3">
      <div className="flex items-start justify-between gap-2">
        <span className="text-xs font-medium text-slate-400">{label}</span>
        {icon && <span className={cn('rounded-md border p-1', toneClass)}>{icon}</span>}
      </div>
      <div className="mt-2 flex items-baseline gap-1.5">
        <span className="font-mono text-xl font-semibold tracking-tight text-white">{value}</span>
        {unit && <span className="text-xs text-slate-500">{unit}</span>}
      </div>
      {detail && <p className="mt-1 text-[11px] text-slate-500">{detail}</p>}
    </div>
  )
}

export function StatusDot({ tone = 'green', pulse = false }: { tone?: 'green' | 'blue' | 'amber' | 'gray' | 'red'; pulse?: boolean }) {
  const color = {
    green: 'bg-success-400',
    blue: 'bg-electric-400',
    amber: 'bg-warn-400',
    gray: 'bg-slate-500',
    red: 'bg-danger-400',
  }[tone]
  return (
    <span className="relative flex h-2 w-2 shrink-0">
      {pulse && <span className={cn('absolute inline-flex h-full w-full animate-ping rounded-full opacity-40', color)} />}
      <span className={cn('relative inline-flex h-2 w-2 rounded-full', color)} />
    </span>
  )
}

export function ProjectStatusBadge({ status }: { status: ProjectStatus }) {
  const map: Record<ProjectStatus, { cls: string; tone: 'green' | 'blue' | 'amber' | 'gray' }> = {
    Draft: { cls: 'badge-neutral', tone: 'gray' },
    Requirements: { cls: 'badge-blue', tone: 'blue' },
    Optimizing: { cls: 'badge-amber', tone: 'amber' },
    'Results Ready': { cls: 'badge-green', tone: 'green' },
    Completed: { cls: 'badge-green', tone: 'green' },
  }
  const entry = map[status]
  return (
    <span className={entry.cls}>
      <StatusDot tone={entry.tone} pulse={status === 'Optimizing'} />
      {status}
    </span>
  )
}

export function AgentStatusIcon({ status }: { status: AgentStatus }) {
  if (status === 'completed') return <CheckCircle2 className="h-4 w-4 text-success-400" />
  if (status === 'running') return <Loader2 className="h-4 w-4 animate-spin text-electric-400" />
  if (status === 'failed') return <XCircle className="h-4 w-4 text-danger-400" />
  if (status === 'degraded') return <AlertTriangle className="h-4 w-4 text-warn-400" />
  if (status === 'not_requested') return <CircleDashed className="h-4 w-4 text-slate-700" />
  if (status === 'unavailable') return <CircleDashed className="h-4 w-4 text-slate-700" />
  return <Circle className="h-4 w-4 text-slate-600" />
}

export function ProgressBar({ value, tone = 'blue', className }: { value: number; tone?: 'blue' | 'green' | 'cyan'; className?: string }) {
  const fill = {
    blue: 'bg-electric-500',
    green: 'bg-success-500',
    cyan: 'bg-cyanx-500',
  }[tone]
  return (
    <div className={cn('h-1.5 w-full overflow-hidden rounded-full bg-white/[0.07]', className)}>
      <div className={cn('h-full rounded-full transition-all duration-500 ease-out', fill)} style={{ width: `${Math.min(100, Math.max(0, value))}%` }} />
    </div>
  )
}

export function Modal({
  open,
  onClose,
  title,
  subtitle,
  children,
  width = 'max-w-2xl',
  footer,
}: {
  open: boolean
  onClose: () => void
  title: string
  subtitle?: string
  children: ReactNode
  width?: string
  footer?: ReactNode
}) {
  if (!open) return null
  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center p-4">
      <button aria-label="Close dialog" className="absolute inset-0 bg-navy-950/80 backdrop-blur-sm" onClick={onClose} />
      <div className={cn('panel relative z-10 flex max-h-[88vh] w-full flex-col animate-fade-in bg-navy-900/95', width)}>
        <header className="flex items-start justify-between gap-4 border-b border-white/[0.07] px-5 py-4">
          <div>
            <h2 className="text-base font-semibold text-white">{title}</h2>
            {subtitle && <p className="mt-1 text-xs text-slate-400">{subtitle}</p>}
          </div>
          <button onClick={onClose} className="rounded-md p-1 text-slate-500 transition-colors hover:bg-white/5 hover:text-white" aria-label="Close">
            <X className="h-4 w-4" />
          </button>
        </header>
        <div className="flex-1 overflow-y-auto px-5 py-4">{children}</div>
        {footer && <footer className="flex justify-end gap-2 border-t border-white/[0.07] px-5 py-3">{footer}</footer>}
      </div>
    </div>
  )
}

export function Tabs<T extends string>({
  tabs,
  value,
  onChange,
}: {
  tabs: { id: T; label: string; icon?: ReactNode; badge?: string | number }[]
  value: T
  onChange: (id: T) => void
}) {
  return (
    <div className="flex gap-1 overflow-x-auto rounded-lg border border-white/[0.06] bg-navy-950/50 p-1">
      {tabs.map((tab) => (
        <button
          key={tab.id}
          onClick={() => onChange(tab.id)}
          className={cn(
            'flex shrink-0 items-center gap-2 rounded-md px-3 py-1.5 text-xs font-medium transition-colors',
            value === tab.id ? 'bg-electric-500/15 text-electric-400 shadow-[inset_0_0_0_1px_rgba(43,140,255,0.25)]' : 'text-slate-400 hover:bg-white/[0.04] hover:text-slate-200',
          )}
        >
          {tab.icon}
          {tab.label}
          {tab.badge !== undefined && (
            <span className="rounded bg-white/[0.08] px-1.5 py-0.5 font-mono text-[10px]">{tab.badge}</span>
          )}
        </button>
      ))}
    </div>
  )
}

export function NumberField({
  label,
  value,
  onChange,
  unit,
  step = 1,
  min = 0,
  placeholder,
}: {
  label: string
  value: number
  onChange: (value: number) => void
  unit?: string
  step?: number
  min?: number
  placeholder?: string
}) {
  return (
    <label className="block">
      <span className="field-label">{label}</span>
      <div className="relative">
        <input
          type="number"
          className={cn('field font-mono', unit && 'pr-14')}
          value={value || ''}
          min={min}
          step={step}
          placeholder={placeholder}
          onChange={(event) => onChange(Number(event.target.value))}
        />
        {unit && <span className="pointer-events-none absolute right-3 top-1/2 -translate-y-1/2 font-mono text-[11px] text-slate-500">{unit}</span>}
      </div>
    </label>
  )
}

export function TextField({
  label,
  value,
  onChange,
  placeholder,
  textarea = false,
  rows = 3,
}: {
  label: string
  value: string
  onChange: (value: string) => void
  placeholder?: string
  textarea?: boolean
  rows?: number
}) {
  return (
    <label className="block">
      <span className="field-label">{label}</span>
      {textarea ? (
        <textarea className="field resize-y leading-relaxed" rows={rows} value={value} placeholder={placeholder} onChange={(event) => onChange(event.target.value)} />
      ) : (
        <input className="field" value={value} placeholder={placeholder} onChange={(event) => onChange(event.target.value)} />
      )}
    </label>
  )
}

export function EmptyState({ icon, title, description, action }: { icon: ReactNode; title: string; description: string; action?: ReactNode }) {
  return (
    <div className="flex flex-col items-center justify-center px-6 py-14 text-center">
      <div className="mb-3 rounded-xl border border-white/[0.07] bg-white/[0.03] p-3 text-slate-500">{icon}</div>
      <h3 className="text-sm font-semibold text-slate-200">{title}</h3>
      <p className="mt-1 max-w-sm text-xs text-slate-500">{description}</p>
      {action && <div className="mt-4">{action}</div>}
    </div>
  )
}

export function SimulatedBadge() {
  return (
    <span className="badge border-cyanx-500/25 bg-cyanx-500/10 text-cyanx-400">
      <AlertTriangle className="h-3 w-3" />
      Simulated data
    </span>
  )
}

export function InfoRow({ label, value }: { label: string; value: ReactNode }) {
  return (
    <div className="flex items-start justify-between gap-4 border-b border-white/[0.05] py-1.5 last:border-0">
      <span className="text-xs text-slate-500">{label}</span>
      <span className="text-right text-xs font-medium text-slate-200">{value}</span>
    </div>
  )
}

export function CheckLine({ children, tone = 'pass' }: { children: ReactNode; tone?: 'pass' | 'warning' | 'fail' }) {
  const icon =
    tone === 'pass' ? (
      <Check className="h-3.5 w-3.5 text-success-400" />
    ) : tone === 'warning' ? (
      <AlertTriangle className="h-3.5 w-3.5 text-warn-400" />
    ) : (
      <XCircle className="h-3.5 w-3.5 text-danger-400" />
    )
  return (
    <div className="flex items-start gap-2 text-xs text-slate-300">
      <span className="mt-0.5">{icon}</span>
      <span>{children}</span>
    </div>
  )
}

export function ToastHost() {
  const { toasts, dismissToast } = useApp()
  if (toasts.length === 0) return null
  return (
    <div className="pointer-events-none fixed bottom-5 right-5 z-[60] flex w-80 flex-col gap-2">
      {toasts.map((toast) => (
        <ToastCard key={toast.id} toast={toast} onDismiss={() => dismissToast(toast.id)} />
      ))}
    </div>
  )
}

function ToastCard({ toast, onDismiss }: { toast: ToastMessage; onDismiss: () => void }) {
  const icon =
    toast.tone === 'success' ? <CheckCircle2 className="h-4 w-4 text-success-400" /> : toast.tone === 'warning' ? <AlertTriangle className="h-4 w-4 text-warn-400" /> : <Clock3 className="h-4 w-4 text-electric-400" />
  return (
    <div className="panel pointer-events-auto flex animate-fade-in items-start gap-3 bg-navy-900/95 p-3">
      <span className="mt-0.5">{icon}</span>
      <div className="min-w-0 flex-1">
        <p className="text-xs font-semibold text-slate-100">{toast.title}</p>
        {toast.description && <p className="mt-0.5 text-[11px] leading-relaxed text-slate-400">{toast.description}</p>}
      </div>
      <button onClick={onDismiss} className="text-slate-600 hover:text-white" aria-label="Dismiss">
        <X className="h-3.5 w-3.5" />
      </button>
    </div>
  )
}
