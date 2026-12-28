
import { Info } from 'lucide-react'
import { InfoRow, PageHeader, Panel } from '../components/ui'
import { getEnvironment } from '../config/env'

export default function Settings() {
  const environment = getEnvironment()

  return (
    <div className="animate-fade-in">
      <PageHeader
        eyebrow="Preferences"
        title="Settings"
        description="Workspace details and live service targets."
      />

      <div className="grid gap-4 xl:grid-cols-2">
        <Panel title="User profile" subtitle="Demonstration identity" bodyClassName="p-3">
          <div className="flex items-center gap-3">
            <div className="flex h-12 w-12 items-center justify-center rounded-full border border-electric-500/30 bg-electric-500/15 text-sm font-semibold text-electric-400">AK</div>
            <div>
              <p className="text-sm font-medium text-white">A. Kowalski</p>
              <p className="text-xs text-slate-500">Structural Engineer · Aerodynamics Group</p>
            </div>
          </div>
          <div className="divider my-3" />
          <InfoRow label="Workspace" value="AeroGuard Research" />
          <InfoRow label="Access level" value="Design Lead" />
          <InfoRow label="Session" value="Local prototype" />
          <div className="mt-3 rounded-md border border-white/[0.06] bg-white/[0.02] px-3 py-2 text-[11px] text-slate-500">
            Profile details are illustrative and are not authenticated.
          </div>
        </Panel>

        <Panel title="Service endpoints" subtitle="Configured targets; reachability is reported by each live request" bodyClassName="p-3">
          <InfoRow label="Orchestration API" value={environment.orchestrationApiUrl} />
          <InfoRow label="Knowledge API" value={environment.ragApiBaseUrl} />
          <InfoRow label="Request mode" value={environment.apiMode} />
          <p className="mt-3 text-[11px] text-slate-500">The application does not substitute generated sample responses when a service is unavailable.</p>
        </Panel>

        <Panel title="About AeroGuard" subtitle="Orchestration frontend" bodyClassName="p-3">
          <div className="mb-4 flex items-center gap-3">
            <div className="flex h-10 w-10 items-center justify-center rounded-lg border border-electric-500/30 bg-electric-500/10 text-electric-400">
              <Info className="h-5 w-5" />
            </div>
            <div>
              <p className="text-sm font-semibold text-white">AeroGuard</p>
              <p className="text-[11px] text-slate-500">AI-powered structural design intelligence</p>
            </div>
          </div>
          <InfoRow label="Version" value="0.9.4 (prototype)" />
          <InfoRow label="Stack" value="React · TypeScript · Vite" />
          <InfoRow label="Visualization" value="React Three Fiber · Recharts" />
          <InfoRow label="Data mode" value="Live API requests; browser-stored brief metadata" />
          <div className="mt-4 rounded-md border border-cyanx-500/20 bg-cyanx-500/[0.05] p-3 text-[11px] leading-relaxed text-cyanx-400">
            Requirements assessments and knowledge records are loaded from their APIs. Engineering results appear only when returned by the Orchestration backend.
          </div>
        </Panel>
      </div>

    </div>
  )
}
