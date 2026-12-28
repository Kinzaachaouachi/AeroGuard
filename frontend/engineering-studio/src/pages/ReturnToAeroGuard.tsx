import { ArrowLeft, ArrowRight, Compass, Plane } from 'lucide-react'
import { PageHeader, Panel } from '../components/ui'

export default function ReturnToAeroGuard() {
  return (
    <div className="animate-fade-in">
      <PageHeader
        eyebrow="Workspace navigation"
        title="Return to AeroGuard"
        description="Leave the engineering design studio and return to the main aviation research workspace."
      />

      <section className="studio-return-hero">
        <div>
          <span className="studio-return-kicker"><Plane size={15} /> AEROGUARD WORKSPACE</span>
          <h2>Continue with the research project.</h2>
          <p>Return to the project dashboard to open aviation research workflows, reports, and the shared knowledge base.</p>
          <a className="studio-return-action" href="/">
            <ArrowLeft size={16} /> Return to project dashboard <ArrowRight size={15} />
          </a>
        </div>
        <div className="studio-return-mark" aria-hidden="true"><Compass size={48} strokeWidth={1.2} /></div>
      </section>

      <div className="mt-4 grid gap-4 md:grid-cols-2">
        <Panel title="AeroGuard research" subtitle="Main project workspace">
          <p className="return-page-copy">Review investigation support, flight operations, aircraft checks, and engine health workflows from the project dashboard.</p>
        </Panel>
        <Panel title="Engineering design studio" subtitle="Current workspace">
          <p className="return-page-copy">Your design brief and engineering results stay available if you return to this studio later in the session.</p>
        </Panel>
      </div>
    </div>
  )
}
