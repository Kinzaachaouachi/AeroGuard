# Objective 3 frontend module — flight delay & propagation prediction

Consumes `backend/services/objective3/API_CONTRACT.md` (prefix `/api/objective3`). Replays frozen
predictions from the production model (equal-weight average of an XGBoost regressor and a
cross-attention fusion network) over three recorded test days. Research prototype — not an
operational delay system. No placeholder/mock data is used in the rendered UI; every screen has
an explicit loading, empty, unavailable, or error state driven by real API responses.

## Files

- `Objective3Prediction.jsx` — entry component (default **and** named export
  `Objective3Prediction`). Renders: status banner (ready/level/LLM-configured, or an "unavailable"
  card listing missing assets) -> day picker -> airport picker -> flight list (tier filter +
  search, sorted by scheduled departure) -> flight detail (production prediction, next-leg
  propagation risk, XGBoost/fusion/production comparison table, actual outcome clearly labelled
  "actual, known after the fact", an aircraft-chain Recharts bar chart, top SHAP-style
  contribution reasons, decoded weather with radar-outage highlighting, and an Explain panel with
  LLM/template source badge, fallback-reason badge, and the number-check result). Shows a
  Level-B recomputation badge when `inference.recomputed` is present on the flight detail payload.
- `requests.js` — thin wrappers over `frontend/src/shared/api/client.js`'s `api()` for every
  endpoint (`fetchStatus`, `fetchDays`, `fetchAirports`, `fetchFlights`, `fetchFlightDetail`,
  `explainFlight`). `encodeFlightKey` percent-encodes the `|`-delimited flight key.
  `createObjective3Requests(apiFn)` is a factory so tests can inject a mock `apiFn`; the module
  default export `objective3Requests` is the one the component uses in production.
- `workflow.js` — pure, DOM-free state machine (`objective3Reducer` + `initialObjective3State`)
  modelling the day -> airport -> flight -> detail -> explain flow, plus pure formatting/selector
  helpers (`filterFlights`, `sortFlightsByDeparture`, `tierLabel`, `tierClass`, `formatPercent`,
  `formatMinutes`, `isRadarOutage`, `fallbackReasonLabel`, `explainSourceLabel`,
  `buildChainSeries`, `hasRecomputedInference`).
- `styles/objective3.css` — every selector scoped under `.objective3`; uses
  `frontend/src/shared/styles/tokens.css` custom properties; responsive down to narrow widths.
- `requests.test.js`, `workflow.test.js` — `node --test` unit tests (run via `npm test` from
  `frontend/`, which runs `node --test` and auto-discovers any `*.test.js` file, including these
  module-local ones).

## Registration (owner-performed; this module does not edit `App.jsx`/`AppShell.jsx`)

Add a lazy import next to the Objective 1/2 ones in `frontend/src/App.jsx`:

```jsx
const Objective3Prediction = lazy(() => import('./modules/objective3/Objective3Prediction.jsx'));
```

Add a branch in the `App` render, matching the existing `objective1`/`objective2` pattern:

```jsx
: page === 'objective3'
  ? <ModuleErrorBoundary key="objective3" moduleName="Flight Delay & Propagation"><Suspense fallback={<div className="inline-note" role="status">Opening Flight Delay & Propagation…</div>}><Objective3Prediction/></Suspense></ModuleErrorBoundary>
```

Add one navigation entry in `frontend/src/app/AppShell.jsx`'s `navigation` array (and drop `3`
from `pendingObjectives`):

```jsx
{ id: 'objective3', label: 'Flight delay & propagation', icon: Radar, group: 'Research objectives' },
```

`Radar` is **not** yet imported in `AppShell.jsx`: add it to that file's `lucide-react` import
(`import { Activity, ArrowUpRight, BookOpen, Compass, Plane, Radar, Search, ShieldCheck } from 'lucide-react';`)
and change `const pendingObjectives = [3, 4, 5, 6];` to `[4, 5, 6]`. In `App.jsx`, the branch
above goes between the `objective1` element and the final `: <ModuleErrorBoundary key="objective2" …>`
fallback (that fallback renders Objective 2 for every other page id). `frontend/src/app/HomePage.jsx`
has a matching `objectives` entry to flip from `pending` to `available` with `destination:
'objective3'` once the backend is wired in; that edit also belongs to the owner per the module
boundary rule.

## Notes / open issues

- The component assumes the `/status` response's `ready` flag gates the rest of the workflow; if
  `ready` is `false` it shows the missing-assets list and never calls `/days`, `/airports`,
  `/flights`, or `/flights/{key}`.
- Weather `metar`/`taf` rendering falls back from `raw` to `summary` to `unavailable` since the
  exact shape of those nested objects was not fully pinned down in `API_CONTRACT.md`; once the
  backend's real payload shape is confirmed this may need a small tweak to `WeatherColumn` in
  `Objective3Prediction.jsx`.
- `top_reasons` contribution bars use a fixed `contribution_min * 10` scale for the bar width
  (capped at 100%); this is a simple visual heuristic, not a calibrated axis.
- Not yet verified against a live backend (Objective 3 backend/service work was in progress in
  parallel) — verified by: `npm test` (19 new Objective 3 tests pass) and a standalone Vite/
  Rolldown bundle check of `Objective3Prediction.jsx` plus its full import graph (React, Recharts,
  lucide-react icons) from a scratch entry point outside this module.
