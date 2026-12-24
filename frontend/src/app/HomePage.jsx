import React from 'react';
import { Activity, ArrowRight, ArrowUpRight, BookOpen, FileSearch, Gauge, Plane, Radar, ShieldCheck } from 'lucide-react';
import { Leaf } from 'lucide-react';

const objectives = [
  { number: '01', title: 'Pilot State & Behavioral Analysis', description: 'Explore experimental audio and video estimates from recorded flight-crew media, with optional tracking data.', icon: Activity, destination: 'objective1', state: 'available', action: 'Open pilot analysis' },
  { number: '02', title: 'Historical Aviation Accident Investigation', description: 'Search NTSB records, review accident evidence and hazard estimates, and prepare investigation reports.', icon: FileSearch, destination: 'historical', state: 'available', action: 'Explore accident records' },
  { number: '03', title: 'Flight Delay & Propagation', description: 'Predict hub departure delays from flight, weather and radar data, and follow how a delay carries to the aircraft\'s next leg.', icon: Radar, destination: 'objective3', state: 'available', action: 'Open delay prediction' },
  { number: '04', title: 'Airplane A & B Checks', description: 'Upload recorded aircraft video for model-assisted A and B check review.', icon: ShieldCheck, destination: 'objective4', state: 'available', action: 'Open A & B checks' },
  { number: '05', title: 'Engine Health Assistant', description: 'Review model-based anomaly indicators from engine imagery, sensor cycles, or both.', icon: Gauge, destination: 'objective5', state: 'available', action: 'Open engine health analysis' },
  { number: '06', title: 'Environmental Impact & Climate Copilot', description: 'Explore historical environmental estimates, cruise scenarios, sustainable fuels and scientific evidence.', icon: Leaf, destination: 'objective6', state: 'available', action: 'Open environmental workspace' },
];

export default function HomePage({ onNavigate, serviceStatus }) {
  return <div className="home-page">
    <section className="home-hero">
      <div className="hero-copy">
        <div className="hero-kicker"><span className="hero-kicker-mark"><Plane size={14}/></span> AVIATION SAFETY · RESEARCH PLATFORM</div>
        <h1>Evidence for a safer<br/><em>flight environment.</em></h1>
        <p>AEROguard brings aviation safety research and accident investigation workflows into one focused workspace.</p>
        <div className="hero-actions"><button className="hero-primary" onClick={() => onNavigate('historical')}>Explore accident records <ArrowRight size={16}/></button><span className={`hero-service hero-service-${serviceStatus}`}><i/> {serviceStatus === 'available' ? 'Research service connected' : serviceStatus === 'unavailable' ? 'Service unavailable' : 'Connecting to service'}</span></div>
      </div>
      <div className="hero-graphic" aria-hidden="true">
        <div className="radar-ring radar-ring-one"/><div className="radar-ring radar-ring-two"/><div className="radar-ring radar-ring-three"/>
        <div className="radar-center"><Plane size={25}/></div><span className="radar-tag radar-tag-top">FLIGHT SAFETY</span><span className="radar-tag radar-tag-bottom">EVIDENCE · ANALYSIS</span><i className="radar-point radar-point-a"/><i className="radar-point radar-point-b"/>
      </div>
      <div className="hero-index"><span>UNIFIED PROJECT</span><b>06</b><small>research objectives</small></div>
    </section>

    <section className="objectives-section" aria-labelledby="objectives-heading">
      <div className="objectives-heading"><div><span className="section-kicker">PROJECT FRAMEWORK</span><h2 id="objectives-heading">Research objectives</h2><p>Six research workflows are registered. Service and model availability are checked in their respective workspaces.</p></div><span className="objective-count"><b>06</b> / 06 REGISTERED</span></div>
      <div className="objective-grid">{objectives.map(item => {
        const Icon = item.icon;
        const content = <><div className="objective-card-top"><span className="objective-icon"><Icon size={18}/></span><span className={`objective-state objective-state-${item.state}`}><i/>{item.state === 'available' ? 'AVAILABLE' : 'SCOPE PENDING'}</span></div><div className="objective-number">OBJECTIVE {item.number}</div><h3>{item.title}</h3><p>{item.description}</p>{item.state === 'available' ? <span className="objective-action">{item.action}<ArrowUpRight size={15}/></span> : <span className="objective-pending-note">Awaiting module scope</span>}</>;
        return item.state === 'available'
          ? <button className="objective-card objective-card-live" key={item.number} onClick={() => onNavigate(item.destination)}>{content}</button>
          : <article className="objective-card objective-card-pending" key={item.number} aria-disabled="true">{content}</article>;
      })}</div>
    </section>

    <footer className="home-footnote"><ShieldCheck size={16}/><p><b>Research use.</b> Analytical outputs are estimates for review and do not establish clinical diagnoses, accident causes, or official findings.</p></footer>
  </div>;
}
