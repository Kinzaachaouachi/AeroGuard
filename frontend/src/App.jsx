import React, { lazy, Suspense, useEffect, useState } from 'react';
import AppShell from './app/AppShell.jsx';
import HomePage from './app/HomePage.jsx';
import ModuleErrorBoundary from './app/ModuleErrorBoundary.jsx';
import { api } from './shared/api/client.js';

const Objective1Analysis = lazy(() => import('./modules/objective1/Objective1Analysis.jsx'));
const Objective2Module = lazy(() => import('./modules/objective2/Objective2Module.jsx'));
const Objective3Prediction = lazy(() => import('./modules/objective3/Objective3Prediction.jsx'));
const Objective4Checks = lazy(() => import('./modules/objective4/Objective4Checks.jsx'));
const Objective5Module = lazy(() => import('./modules/objective5/Objective5Module.jsx'));
const Objective6Workspace = lazy(() => import('./modules/objective6/Objective6Workspace.jsx'));

export default function App() {
  const [page, setPage] = useState('home');
  const [health, setHealth] = useState(null);
  const [serviceStatus, setServiceStatus] = useState('checking');

  useEffect(() => {
    let active = true;
    api('/health').then(value => {
      if (active) { setHealth(value); setServiceStatus('available'); }
    }).catch(() => {
      if (active) { setHealth(null); setServiceStatus('unavailable'); }
    });
    return () => { active = false; };
  }, []);

  function navigate(next) { setPage(next); }

  return <AppShell page={page} onNavigate={navigate} serviceStatus={serviceStatus}>
    {page === 'home' ? <HomePage onNavigate={navigate} serviceStatus={serviceStatus}/> : page === 'objective1'
      ? <ModuleErrorBoundary key="objective1" moduleName="Pilot State Analysis"><Suspense fallback={<div className="inline-note" role="status">Opening Pilot State Analysis…</div>}><Objective1Analysis/></Suspense></ModuleErrorBoundary>
      : page === 'objective3'
      ? <ModuleErrorBoundary key="objective3" moduleName="Flight Delay & Propagation"><Suspense fallback={<div className="inline-note" role="status">Opening Flight Delay &amp; Propagation…</div>}><Objective3Prediction/></Suspense></ModuleErrorBoundary>
      : page === 'objective4'
      ? <ModuleErrorBoundary key="objective4" moduleName="Airplane A & B Checks"><Suspense fallback={<div className="inline-note" role="status">Opening Airplane A &amp; B Checks…</div>}><Objective4Checks/></Suspense></ModuleErrorBoundary>
      : page === 'objective5'
      ? <ModuleErrorBoundary key="objective5" moduleName="Engine Health Assistant"><Suspense fallback={<div className="inline-note" role="status">Opening Engine Health Assistant…</div>}><Objective5Module/></Suspense></ModuleErrorBoundary>
      : page === 'objective6'
      ? <ModuleErrorBoundary key="objective6" moduleName="Environmental Impact & Climate Copilot"><Suspense fallback={<div className="inline-note" role="status">Opening environmental workspace…</div>}><Objective6Workspace/></Suspense></ModuleErrorBoundary>
      : <ModuleErrorBoundary key="objective2" moduleName="Accident Investigation"><Suspense fallback={<div className="inline-note" role="status">Opening Accident Investigation…</div>}><Objective2Module page={page} health={health} onNavigate={navigate}/></Suspense></ModuleErrorBoundary>}
  </AppShell>;
}
