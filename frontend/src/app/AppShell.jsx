import React from 'react';
import { Activity, ArrowUpRight, BookOpen, Compass, Gauge, Plane, Radar, Search, ShieldCheck, Sparkles } from 'lucide-react';

const designStudioUrl = import.meta.env?.VITE_AI_DESIGN_STUDIO_URL || 'http://127.0.0.1:5174/design';

const navigation = [
  { id: 'home', label: 'Project home', icon: Compass, group: 'Workspace' },
  { id: 'ai-design-studio', label: 'AI Design Studio', icon: Sparkles, group: 'Workspace', href: designStudioUrl },
  { id: 'objective1', label: 'Pilot state analysis', icon: Activity, group: 'Research objectives' },
  { id: 'historical', label: 'NTSB case investigation', icon: Search, group: 'Research objectives' },
  { id: 'narrative', label: 'Narrative review', icon: BookOpen, group: 'Research objectives' },
  { id: 'objective3', label: 'Flight delay & propagation', icon: Radar, group: 'Research objectives' },
  { id: 'objective4', label: 'Airplane A & B Checks', icon: ShieldCheck, group: 'Research objectives' },
  { id: 'objective5', label: 'Engine health assistant', icon: Gauge, group: 'Research objectives' },
];

const pendingObjectives = [6];

export default function AppShell({ page, onNavigate, serviceStatus, children }) {
  const current = navigation.find(item => item.id === page) || navigation[0];
  return <div className="app-shell">
    <aside className="sidebar">
      <button className="brand" onClick={() => onNavigate('home')} aria-label="AEROguard project home">
        <span className="brand-mark"><Plane size={20}/></span>
        <span className="brand-wordmark"><b>AERO<span>guard</span></b><small>AVIATION SAFETY RESEARCH</small></span>
      </button>
      <div className="sidebar-scroll">
        <div className="nav-group"><span className="nav-caption">WORKSPACE</span>
          <nav aria-label="Workspace navigation">{navigation.filter(item => item.group === 'Workspace').map(item => <NavItem key={item.id} item={item} active={page === item.id} onNavigate={onNavigate}/>)}</nav>
        </div>
        <div className="nav-group"><span className="nav-caption">RESEARCH OBJECTIVES</span>
          <nav aria-label="Implemented research objectives">{navigation.filter(item => item.group === 'Research objectives').map(item => <NavItem key={item.id} item={item} active={page === item.id} onNavigate={onNavigate}/>)}</nav>
          <div className="nav-pending" aria-label="Objective 6 is awaiting scope definition">
            {pendingObjectives.map(number => <div key={number} className="nav-item nav-item-pending" title={`Objective ${number}: scope not documented`}><span className="nav-number">0{number}</span><span>Objective {number}</span><span className="nav-soon">PENDING</span></div>)}
          </div>
        </div>
      </div>
      <div className="sidebar-footer">
        <div className="service-indicator"><i className={`service-dot service-dot-${serviceStatus}`}/><span>{serviceStatus === 'available' ? 'Research service connected' : serviceStatus === 'unavailable' ? 'Research service unavailable' : 'Checking service'}</span></div>
        <div className="sidebar-assurance"><ShieldCheck size={15}/><span>Research support. Findings require independent review.</span></div>
        <small>AEROguard · University research platform</small>
      </div>
    </aside>
    <main className="workspace">
      <header className="topbar">
        <div className="mobile-brand"><span className="brand-mark"><Plane size={17}/></span><b>AEROguard</b></div>
        <div className="breadcrumb"><span>WORKSPACE</span><b>/</b>{page === 'narrative' ? 'Objective 2 · Narrative review' : current.label}</div>
        <button className="topbar-home" onClick={() => onNavigate('home')} aria-label="Go to project home"><Compass size={16}/><span>Project home</span><ArrowUpRight size={14}/></button>
      </header>
      <div className="page-content">{children}</div>
    </main>
  </div>;
}

function NavItem({ item, active, onNavigate }) {
  const Icon = item.icon;
  if (item.href) return <a className="nav-item" href={item.href} aria-label={`Open ${item.label}`}>
    <Icon size={17} strokeWidth={1.8}/><span>{item.label}</span><ArrowUpRight size={14} aria-hidden="true"/>
  </a>;
  return <button aria-current={active ? 'page' : undefined} className={`nav-item${active ? ' active' : ''}`} onClick={() => onNavigate(item.id)}>
    <Icon size={17} strokeWidth={1.8}/><span>{item.label}</span>{active && <i aria-hidden="true"/>}
  </button>;
}
