import test from 'node:test';
import assert from 'node:assert/strict';
import React from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { createServer } from 'vite';
import { fileURLToPath } from 'node:url';

const vite = await createServer({ root: fileURLToPath(new URL('..', import.meta.url)), configFile: false, cacheDir: './node_modules/.vite-test', optimizeDeps: { noDiscovery: true, include: [] }, server: { middlewareMode: true }, appType: 'custom' });
const [{ default: Card }, { default: PageIntro }, { default: ErrorMessage }, { default: Objective2Module }, objective1Module, objective4Module] = await Promise.all([
  vite.ssrLoadModule('/src/shared/components/Card.jsx'),
  vite.ssrLoadModule('/src/shared/components/PageIntro.jsx'),
  vite.ssrLoadModule('/src/shared/components/ErrorMessage.jsx'),
  vite.ssrLoadModule('/src/modules/objective2/Objective2Module.jsx'),
  vite.ssrLoadModule('/src/modules/objective1/Objective1Analysis.jsx'),
  vite.ssrLoadModule('/src/modules/objective4/Objective4Checks.jsx'),
]);
const { default: Objective1Analysis, VisualVideoReview } = objective1Module;
const { default: Objective4Checks, Objective4Results } = objective4Module;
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

test('Airplane A & B Checks renders a video-only upload page', () => {
  const html = renderToStaticMarkup(React.createElement(Objective4Checks));
  assert.match(html, /Airplane A &amp; B Checks/);
  assert.match(html, /id="objective4-video"/);
  assert.match(html, /Analyze video/);
  assert.doesNotMatch(html, /Advanced behavioral data/);
});

test('Airplane A & B Checks renders completed results as a readable report', () => {
  const html = renderToStaticMarkup(React.createElement(Objective4Results, {
    fileName: 'inspection.mp4',
    result: {
      job_id: 'job-123',
      experimental: true,
      image: {
        status: 'available',
        frames_analyzed: 12,
        frame_interval_seconds: 1,
        predicted_defects: [{ label: 'dent', frames_observed: 3, maximum_probability: 0.87 }],
        timeline: [{ timestamp_sec: 2, predictions: [{ label: 'dent', probability: 0.87 }] }],
      },
      audio: {
        status: 'available',
        segments_analyzed: 2,
        window_seconds: 3,
        hop_seconds: 1.5,
        segments: [{ start_sec: 0, end_sec: 3, engine_type: 'Turbofan', engine_confidence: 0.91, anomaly_detected: true, reconstruction_error: 0.42, class_threshold: 0.4 }],
      },
      fusion: { status: 'unvalidated', output_count: 23, paired_samples: 12, mean_logits: [0.2, -0.1] },
      disclaimer: 'Review all model outputs.',
    },
  }));

  assert.match(html, /Video analysis overview/);
  assert.match(html, /inspection\.mp4/);
  assert.match(html, /Visual observations/);
  assert.match(html, /Dent/);
  assert.match(html, /87\.0%/);
  assert.match(html, /Engine audio/);
  assert.match(html, /Turbofan/);
  assert.match(html, /Above research threshold/);
  assert.match(html, /Late-fusion model/);
  assert.match(html, /Unvalidated/);
  assert.match(html, /Output 01/);
  assert.match(html, /Review all model outputs/);
  assert.doesNotMatch(html, /<pre/);
});

test('Objective 4 results explain unavailable audio without hiding visual results', () => {
  const html = renderToStaticMarkup(React.createElement(Objective4Results, {
    result: {
      image: { status: 'available', frames_analyzed: 4, predicted_defects: [] },
      audio: { status: 'unavailable', error: 'No usable audio track was found in the video.' },
      fusion: { status: 'unavailable', reason: 'The image and audio branches must both return results before fusion can run.' },
    },
  }));

  assert.match(html, /No defect label passed the display threshold/);
  assert.match(html, /No usable audio track was found/);
  assert.match(html, /The image and audio branches must both return results/);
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
  assert.match(html, /src="http:\/\/localhost:8000\/api\/objective1\/jobs\/job-1\/visualization\/video"/);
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

test('project home assigns Airplane A & B Checks to Objective 4 and keeps Objective 5–6 pending', () => {
  const html = renderToStaticMarkup(React.createElement(HomePage, { onNavigate() {}, serviceStatus: 'available' }));
  assert.match(html, /AEROguard/);
  assert.match(html, /Pilot State &amp; Behavioral Analysis/);
  assert.match(html, /Historical Aviation Accident Investigation/);
  assert.match(html, /Flight Delay &amp; Propagation/);
  assert.match(html, /OBJECTIVE 04<\/div><h3>Airplane A &amp; B Checks/);
  assert.match(html, /OBJECTIVE 05<\/div><h3>Objective 5/);
  assert.match(html, /OBJECTIVE 06<\/div><h3>Objective 6/);
  assert.match(html, /lucide-shield-check[\s\S]*?OBJECTIVE 04/);
  assert.match(html, /lucide-database[\s\S]*?OBJECTIVE 06/);
});

test('navbar opens the Airplane A & B Checks page', () => {
  const html = renderToStaticMarkup(React.createElement(AppShell, {
    page: 'objective4', onNavigate() {}, serviceStatus: 'available',
  }, React.createElement('div', null, 'Objective 4 page')));
  assert.match(html, /aria-current="page" class="nav-item active"><svg[^>]*class="lucide lucide-shield-check"/);
  assert.match(html, /<span>Airplane A &amp; B Checks<\/span>/);
  assert.match(html, /Objective 5/);
  assert.match(html, /Objective 6/);
});

test('evaluation metrics are no longer present in application navigation or Objective 2 UI', () => {
  const html = renderToStaticMarkup(React.createElement(React.Fragment, null,
    React.createElement(AppShell, { page: 'home', onNavigate() {}, serviceStatus: 'available' }, React.createElement('div', null, 'Home')),
    React.createElement(Objective2Module, { page: 'performance', health: null, onNavigate() {} }),
  ));
  assert.doesNotMatch(html, /System evaluation|PERFORMANCE REVIEW|Macro ROC-AUC|Held-out temporal test/);
});

test.after(async () => { await vite.close(); });
