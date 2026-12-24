import test from 'node:test';
import assert from 'node:assert/strict';
import React from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { createServer } from 'vite';
import { fileURLToPath } from 'node:url';

const vite = await createServer({ root: fileURLToPath(new URL('..', import.meta.url)), configFile: false, cacheDir: './node_modules/.vite-test', optimizeDeps: { noDiscovery: true, include: [] }, server: { middlewareMode: true }, appType: 'custom' });
const [{ default: Card }, { default: PageIntro }, { default: ErrorMessage }, { default: Objective2Module }, objective1Module] = await Promise.all([
  vite.ssrLoadModule('/src/shared/components/Card.jsx'),
  vite.ssrLoadModule('/src/shared/components/PageIntro.jsx'),
  vite.ssrLoadModule('/src/shared/components/ErrorMessage.jsx'),
  vite.ssrLoadModule('/src/modules/objective2/Objective2Module.jsx'),
  vite.ssrLoadModule('/src/modules/objective1/Objective1Analysis.jsx'),
]);
const { default: Objective1Analysis, VisualVideoReview } = objective1Module;
const { HistoricalCase } = await vite.ssrLoadModule('/src/modules/objective2/components/InvestigationViews.jsx');
const [{ default: AppShell }, { default: HomePage }] = await Promise.all([
  vite.ssrLoadModule('/src/app/AppShell.jsx'),
  vite.ssrLoadModule('/src/app/HomePage.jsx'),
]);

test('shared card and page introduction render consistent semantic structure', () => {
  const html = renderToStaticMarkup(React.createElement(React.Fragment, null,
    React.createElement(Card, { title: 'Case record' }, React.createElement('p', null, 'Evidence')),
    React.createElement(PageIntro, { eyebrow: 'HISTORICAL RECORDS', title: 'Investigate an accident', description: 'Review the source record.' }),
  ));
  assert.match(html, /<section class="panel">/);
  assert.match(html, /<h2> Case record<\/h2>/);
  assert.match(html, /<h1>Investigate an accident<\/h1>/);
});

test('shared errors are announced to assistive technology', () => {
  const html = renderToStaticMarkup(React.createElement(ErrorMessage, { text: 'Connection failed' }));
  assert.match(html, /role="alert"/);
  assert.match(html, /Connection failed/);
});

test('standalone narrative review marks historical-only analysis unavailable', () => {
  const html = renderToStaticMarkup(React.createElement(Objective2Module, { page: 'narrative', health: null, onNavigate() {} }));
  assert.match(html, /Combined record analysis \(historical cases only\)/);
  assert.match(html, /<option value="multimodal" disabled=""/);
  assert.match(html, /available only for linked historical cases/);
});

test('Pilot State Analysis renders its initial upload state without crashing', () => {
  const html = renderToStaticMarkup(React.createElement(Objective1Analysis));
  assert.match(html, /Pilot State &amp; Behavioral Analysis/);
  assert.match(html, /id="objective1-video"/);
  assert.match(html, /Start analysis/);
  assert.match(html, /experimental research estimates/);
});

test('annotated video status remains a separate progress state until the server reports readiness', () => {
  const html = renderToStaticMarkup(React.createElement(VisualVideoReview, {
    jobId: 'job-1', visualization: { status: 'running', progress: 'Detecting faces in frame 90 of 300' },
  }));
  assert.match(html, /role="status"/);
  assert.match(html, /Detecting faces in frame 90 of 300/);
  assert.doesNotMatch(html, /<video/);
});

test('annotated video player uses the URL provided by the readiness response', () => {
  const html = renderToStaticMarkup(React.createElement(VisualVideoReview, {
    jobId: 'job-1', visualization: { status: 'completed', video_url: '/api/objective1/jobs/job-1/visualization/video', timeline: [] },
  }));
  assert.match(html, /src="http:\/\/localhost\/api\/objective1\/jobs\/job-1\/visualization\/video"/);
});

test('historical accident case view renders profile, analysis, and evidence sections', () => {
  const html = renderToStaticMarkup(React.createElement(HistoricalCase, {
    data: { event: { ev_id: '20150101X00001', ev_city: 'Benson', ev_state: 'AZ' } },
    onBack() {}, onReport() {}, onOpenCase() {}, onSelectMethod() {},
  }));
  assert.match(html, /Benson, AZ/);
  assert.match(html, /Hazard category estimates/);
  assert.match(html, /Official NTSB findings/);
});

test('project home lists all six registered workflows', () => {
  const html = renderToStaticMarkup(React.createElement(HomePage, { onNavigate() {}, serviceStatus: 'available' }));
  assert.match(html, /AEROguard/);
  assert.match(html, /Pilot State &amp; Behavioral Analysis/);
  assert.match(html, /Historical Aviation Accident Investigation/);
  assert.match(html, /Flight Delay &amp; Propagation/);
  assert.match(html, /OBJECTIVE 04/);
  assert.match(html, /Airplane A &amp; B Checks/);
  assert.match(html, /OBJECTIVE 05/);
  assert.match(html, /Engine Health Assistant/);
  assert.match(html, /OBJECTIVE 06/);
  assert.match(html, /Environmental Impact &amp; Climate Copilot/);
  assert.doesNotMatch(html, /Objective 4/);
  assert.doesNotMatch(html, /scope and objective title have not yet been documented/);
});

test('evaluation metrics are no longer present in application navigation or Objective 2 UI', () => {
  const html = renderToStaticMarkup(React.createElement(React.Fragment, null,
    React.createElement(AppShell, { page: 'home', onNavigate() {}, serviceStatus: 'available' }, React.createElement('div', null, 'Home')),
    React.createElement(Objective2Module, { page: 'performance', health: null, onNavigate() {} }),
  ));
  assert.doesNotMatch(html, /System evaluation|PERFORMANCE REVIEW|Macro ROC-AUC|Held-out temporal test/);
});

test.after(async () => { await vite.close(); });
