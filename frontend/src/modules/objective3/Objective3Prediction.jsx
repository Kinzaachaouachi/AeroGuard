import React, { useCallback, useEffect, useMemo, useReducer, useRef } from 'react';
import {
  AlertTriangle, Cloud, Compass, MessageSquareText, Plane, Radar, RefreshCw, Search, ShieldAlert, ShieldCheck, Sparkles,
} from 'lucide-react';
import {
  Bar, BarChart, CartesianGrid, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis,
} from 'recharts';
import { Card, ErrorMessage, PageIntro } from '../../shared/components/index.js';
import { objective3Requests } from './requests.js';
import {
  buildChainSeries, explainSourceLabel, fallbackReasonLabel, filterFlights, formatMinutes,
  formatNextLegRoute, formatPercent, formatSchedTime,
  initialObjective3State, isRadarOutage, objective3Reducer, radarStatusSummary,
  recomputedDiffRows, sortFlightsByDeparture, tierClass, tierLabel, weatherFieldRows,
} from './workflow.js';
import './styles/objective3.css';

const TIER_FILTERS = [
  { value: 'all', label: 'All flights' },
  { value: 'red', label: 'Red' },
  { value: 'orange', label: 'Orange' },
  { value: 'green', label: 'Green' },
];

export function Objective3Prediction() {
  const [state, dispatch] = useReducer(objective3Reducer, initialObjective3State);
  const mounted = useRef(true);
  useEffect(() => () => { mounted.current = false; }, []);

  const loadStatus = useCallback(() => {
    const controller = new AbortController();
    dispatch({ type: 'STATUS_LOADING' });
    objective3Requests.fetchStatus({ signal: controller.signal })
      .then(payload => { if (mounted.current) dispatch({ type: 'STATUS_LOADED', payload }); })
      .catch(error => { if (mounted.current) dispatch({ type: 'STATUS_ERROR', error }); });
    return () => controller.abort();
  }, []);

  const loadDays = useCallback(() => {
    const controller = new AbortController();
    dispatch({ type: 'DAYS_LOADING' });
    objective3Requests.fetchDays({ signal: controller.signal })
      .then(payload => { if (mounted.current) dispatch({ type: 'DAYS_LOADED', payload }); })
      .catch(error => { if (mounted.current) dispatch({ type: 'DAYS_ERROR', error }); });
    return () => controller.abort();
  }, []);

  useEffect(() => { loadStatus(); }, [loadStatus]);
  useEffect(() => {
    if (state.status.phase === 'loaded' && state.status.data?.ready) return loadDays();
    return undefined;
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [state.status.phase, state.status.data?.ready]);

  useEffect(() => {
    if (!state.selectedDay) return undefined;
    const controller = new AbortController();
    dispatch({ type: 'AIRPORTS_LOADING' });
    objective3Requests.fetchAirports(state.selectedDay.date, { signal: controller.signal })
      .then(payload => { if (mounted.current) dispatch({ type: 'AIRPORTS_LOADED', payload }); })
      .catch(error => { if (mounted.current) dispatch({ type: 'AIRPORTS_ERROR', error }); });
    return () => controller.abort();
  }, [state.selectedDay]);

  useEffect(() => {
    if (!state.selectedDay || !state.selectedAirport) return undefined;
    const controller = new AbortController();
    dispatch({ type: 'FLIGHTS_LOADING' });
    objective3Requests.fetchFlights(state.selectedAirport, state.selectedDay.date, { signal: controller.signal })
      .then(payload => { if (mounted.current) dispatch({ type: 'FLIGHTS_LOADED', payload }); })
      .catch(error => { if (mounted.current) dispatch({ type: 'FLIGHTS_ERROR', error }); });
    return () => controller.abort();
  }, [state.selectedDay, state.selectedAirport]);

  useEffect(() => {
    if (!state.selectedFlightKey) return undefined;
    const controller = new AbortController();
    dispatch({ type: 'DETAIL_LOADING' });
    objective3Requests.fetchFlightDetail(state.selectedFlightKey, { signal: controller.signal })
      .then(payload => { if (mounted.current) dispatch({ type: 'DETAIL_LOADED', payload }); })
      .catch(error => { if (mounted.current) dispatch({ type: 'DETAIL_ERROR', error }); });
    return () => controller.abort();
  }, [state.selectedFlightKey]);

  const requestExplanation = useCallback((forceTemplate = false) => {
    if (!state.selectedFlightKey) return;
    dispatch({ type: 'EXPLAIN_LOADING' });
    objective3Requests.explainFlight(state.selectedFlightKey, { forceTemplate })
      .then(payload => { if (mounted.current) dispatch({ type: 'EXPLAIN_LOADED', payload }); })
      .catch(error => { if (mounted.current) dispatch({ type: 'EXPLAIN_ERROR', error }); });
  }, [state.selectedFlightKey]);

  const requestRecompute = useCallback(() => {
    if (!state.selectedFlightKey) return;
    dispatch({ type: 'RECOMPUTE_LOADING' });
    objective3Requests.fetchFlightDetail(state.selectedFlightKey, { recompute: true })
      .then(payload => { if (mounted.current) dispatch({ type: 'RECOMPUTE_LOADED', payload }); })
      .catch(error => { if (mounted.current) dispatch({ type: 'RECOMPUTE_ERROR', error }); });
  }, [state.selectedFlightKey]);

  const visibleFlights = useMemo(
    () => sortFlightsByDeparture(filterFlights(state.flights.data?.flights, state)),
    [state.flights.data, state.filterTier, state.search],
  );

  const status = state.status;

  return (
    <div className="objective3">
      <PageIntro
        eyebrow="OBJECTIVE 3 · RESEARCH PROTOTYPE"
        title="Flight delay & propagation"
        description="Replays frozen predictions from the production model (an equal-weight average of an XGBoost regressor and a cross-attention fusion network) over three recorded test days. Research prototype only — not an operational delay system."
      />

      <StatusBanner status={status} onRetry={loadStatus} />

      {status.phase === 'loaded' && status.data?.ready && (
        <>
          <DayPicker days={state.days} selectedDay={state.selectedDay} onSelect={day => dispatch({ type: 'SELECT_DAY', day })} onRetry={loadDays} />

          {state.selectedDay && (
            <AirportPicker
              airports={state.airports}
              selectedAirport={state.selectedAirport}
              onSelect={airport => dispatch({ type: 'SELECT_AIRPORT', airport })}
              onRetry={() => dispatch({ type: 'SELECT_DAY', day: state.selectedDay })}
            />
          )}

          {state.selectedAirport && (
            <FlightList
              flightsState={state.flights}
              visibleFlights={visibleFlights}
              filterTier={state.filterTier}
              search={state.search}
              selectedFlightKey={state.selectedFlightKey}
              thresholds={state.flights.data?.thresholds}
              counts={state.flights.data?.counts}
              onFilter={tier => dispatch({ type: 'SET_FILTER_TIER', tier })}
              onSearch={value => dispatch({ type: 'SET_SEARCH', value })}
              onSelect={flightKey => dispatch({ type: 'SELECT_FLIGHT', flightKey })}
              onRetry={() => dispatch({ type: 'SELECT_AIRPORT', airport: state.selectedAirport })}
            />
          )}

          {state.selectedFlightKey && (
            <FlightDetail
              detailState={state.detail}
              explainState={state.explain}
              recomputeState={state.recompute}
              onRetry={() => dispatch({ type: 'SELECT_FLIGHT', flightKey: state.selectedFlightKey })}
              onExplain={requestExplanation}
              onRecompute={requestRecompute}
            />
          )}
        </>
      )}
    </div>
  );
}

function StatusBanner({ status, onRetry }) {
  if (status.phase === 'idle' || status.phase === 'loading') {
    return <div className="objective3-note" role="status">Checking Objective 3 service status…</div>;
  }
  if (status.phase === 'error') {
    return (
      <div className="objective3-status-block">
        <ErrorMessage text={status.error} />
        <button className="objective3-retry" onClick={onRetry}><RefreshCw size={14} /> Retry</button>
      </div>
    );
  }
  const data = status.data || {};
  if (!data.ready) {
    return (
      <Card title="Prediction data unavailable" icon={AlertTriangle} className="objective3-unavailable">
        <p>Required assets for Objective 3 are not present on this deployment, so no flights can be shown.</p>
        {Array.isArray(data.missing) && data.missing.length > 0 && (
          <ul className="objective3-missing-list">{data.missing.map(item => <li key={item}>{item}</li>)}</ul>
        )}
        <button className="objective3-retry" onClick={onRetry}><RefreshCw size={14} /> Check again</button>
      </Card>
    );
  }
  return (
    <div className="objective3-status-ok" role="status">
      <span className="objective3-pill"><ShieldCheck size={14} /> Service ready · Level {data.level || 'A'}</span>
      <span className="objective3-pill">{data.loaded ? 'Models loaded' : 'Models not yet loaded'}</span>
      <span className="objective3-pill">{data.llm?.configured ? `LLM configured (${data.llm.model || 'model unset'})` : 'LLM not configured — explanations fall back to templates'}</span>
      {data.production_run && <span className="objective3-pill objective3-pill-muted">Run: {data.production_run}</span>}
    </div>
  );
}

function DayPicker({ days, selectedDay, onSelect, onRetry }) {
  return (
    <Card title="1. Choose a replay day" icon={Compass} className="objective3-day-picker">
      {days.phase === 'loading' && <div className="objective3-note" role="status">Loading replay days…</div>}
      {days.phase === 'error' && <div className="objective3-status-block"><ErrorMessage text={days.error} /><button className="objective3-retry" onClick={onRetry}><RefreshCw size={14} /> Retry</button></div>}
      {days.phase === 'loaded' && (!days.data?.days || days.data.days.length === 0) && (
        <div className="objective3-empty">No replay days are available.</div>
      )}
      {days.phase === 'loaded' && days.data?.days?.length > 0 && (
        <div className="objective3-day-grid">
          {days.data.days.map(day => (
            <button
              key={day.date}
              type="button"
              className={`objective3-day-card${selectedDay?.date === day.date ? ' is-selected' : ''}`}
              aria-pressed={selectedDay?.date === day.date}
              onClick={() => onSelect(day)}
            >
              <span className="objective3-day-date">{day.date}</span>
              <span className={`objective3-day-kind objective3-day-kind-${day.kind || 'ordinary'}`}>{(day.kind || 'ordinary').replace('_', ' ')}</span>
              <span className="objective3-day-label">{day.label}</span>
              <span className="objective3-day-reason">{day.reason}</span>
              <span className="objective3-day-stats">{day.n_flights?.toLocaleString?.() ?? day.n_flights} flights · {formatPercent(day.late_rate)} late</span>
            </button>
          ))}
        </div>
      )}
    </Card>
  );
}

function AirportPicker({ airports, selectedAirport, onSelect, onRetry }) {
  return (
    <Card title="2. Choose a hub airport" icon={Plane} className="objective3-airport-picker">
      {airports.phase === 'loading' && <div className="objective3-note" role="status">Loading airports for this day…</div>}
      {airports.phase === 'error' && <div className="objective3-status-block"><ErrorMessage text={airports.error} /><button className="objective3-retry" onClick={onRetry}><RefreshCw size={14} /> Retry</button></div>}
      {airports.phase === 'loaded' && (!airports.data?.airports || airports.data.airports.length === 0) && (
        <div className="objective3-empty">No airports have flights recorded for this day.</div>
      )}
      {airports.phase === 'loaded' && airports.data?.airports?.length > 0 && (
        <div className="objective3-airport-grid" role="listbox" aria-label="Hub airports">
          {airports.data.airports.map(airport => (
            <button
              key={airport.code}
              type="button"
              role="option"
              aria-selected={selectedAirport === airport.code}
              className={`objective3-airport-card${selectedAirport === airport.code ? ' is-selected' : ''}`}
              onClick={() => onSelect(airport.code)}
            >
              <span className="objective3-airport-code">{airport.code}</span>
              <span className="objective3-airport-total">{airport.n_flights} flights</span>
              <span className="objective3-airport-counts">
                <span className="objective3-tier-green">{airport.n_green} green</span>
                <span className="objective3-tier-orange">{airport.n_orange} orange</span>
                <span className="objective3-tier-red">{airport.n_red} red</span>
              </span>
            </button>
          ))}
        </div>
      )}
    </Card>
  );
}

function FlightList({ flightsState, visibleFlights, filterTier, search, selectedFlightKey, thresholds, counts, onFilter, onSearch, onSelect, onRetry }) {
  return (
    <Card title="3. Choose a flight" icon={Search} className="objective3-flight-list">
      {thresholds && (
        <p className="objective3-threshold-note">Alert thresholds on this airport/day: green below {formatPercent(thresholds.orange)}, orange up to {formatPercent(thresholds.red)}, red at or above {formatPercent(thresholds.red)} probability of a 15+ minute delay.</p>
      )}
      <div className="objective3-flight-controls">
        <div className="objective3-filter-group" role="group" aria-label="Filter by alert tier">
          {TIER_FILTERS.map(option => (
            <button
              key={option.value}
              type="button"
              aria-pressed={filterTier === option.value}
              className={`objective3-filter-button${filterTier === option.value ? ' is-active' : ''}`}
              onClick={() => onFilter(option.value)}
            >
              {option.label}{counts && option.value !== 'all' ? ` (${counts[option.value] ?? 0})` : ''}
            </button>
          ))}
        </div>
        <label className="objective3-search-field">
          <span>Search flight number or tail</span>
          <input value={search} onChange={e => onSearch(e.target.value)} placeholder="e.g. 2746 or N652FR" />
        </label>
      </div>

      {flightsState.phase === 'loading' && <div className="objective3-note" role="status">Loading flights…</div>}
      {flightsState.phase === 'error' && <div className="objective3-status-block"><ErrorMessage text={flightsState.error} /><button className="objective3-retry" onClick={onRetry}><RefreshCw size={14} /> Retry</button></div>}
      {flightsState.phase === 'loaded' && visibleFlights.length === 0 && (
        <div className="objective3-empty">No flights match the current filters.</div>
      )}
      {flightsState.phase === 'loaded' && visibleFlights.length > 0 && (
        <ul className="objective3-flight-rows">
          {visibleFlights.map(flight => (
            <li key={flight.flight_key}>
              <button
                type="button"
                className={`objective3-flight-row ${tierClass(flight.alert)}${selectedFlightKey === flight.flight_key ? ' is-selected' : ''}`}
                aria-pressed={selectedFlightKey === flight.flight_key}
                onClick={() => onSelect(flight.flight_key)}
              >
                <span className="objective3-flight-main">
                  <b>{flight.airline}{flight.flight_number}</b>
                  <span>{flight.origin} → {flight.dest}</span>
                  <span>{formatSchedTime(flight.sched_dep_utc)}</span>
                </span>
                <span className="objective3-flight-tail">{flight.tail || 'tail unknown'}</span>
                <span className={`objective3-tier-badge ${tierClass(flight.alert)}`}>{tierLabel(flight.alert)}</span>
                <span className="objective3-flight-metric">{formatMinutes(flight.pred_delay_min)} · {formatPercent(flight.p_late15)} P(≥15m)</span>
              </button>
            </li>
          ))}
        </ul>
      )}
    </Card>
  );
}

function FlightDetail({ detailState, explainState, recomputeState, onRetry, onExplain, onRecompute }) {
  if (detailState.phase === 'loading' || detailState.phase === 'idle') {
    return <div className="objective3-note" role="status">Loading flight detail…</div>;
  }
  if (detailState.phase === 'error') {
    return <div className="objective3-status-block"><ErrorMessage text={detailState.error} /><button className="objective3-retry" onClick={onRetry}><RefreshCw size={14} /> Retry</button></div>;
  }
  const detail = detailState.data;
  if (!detail) return null;
  const { flight, prediction, actual, next_leg: nextLeg, weather, top_reasons: topReasons = [], inference } = detail;
  const chainSeries = buildChainSeries(detail);
  const levelB = inference?.level === 'B';

  return (
    <div className="objective3-detail">
      <Card title="4. Flight prediction" icon={ShieldAlert} className="objective3-prediction-card">
        <div className="objective3-detail-head">
          <h3>{flight?.airline}{flight?.flight_number} · {flight?.origin} → {flight?.dest}</h3>
          <span className={`objective3-tier-badge ${tierClass(detail.alert)}`}>{tierLabel(detail.alert)}</span>
        </div>
        <p className="objective3-threshold-note">Thresholds for this flight's airport/day: orange at {formatPercent(detail.thresholds?.orange)}, red at {formatPercent(detail.thresholds?.red)} probability of a 15+ minute delay.</p>
        {levelB && (
          <div className="objective3-recompute-block">
            <button
              type="button"
              className="objective3-secondary objective3-recompute-button"
              onClick={onRecompute}
              disabled={recomputeState?.phase === 'loading'}
            >
              <Sparkles size={13} />
              {recomputeState?.phase === 'loading' ? 'Recomputing with real models…' : 'Recompute with real models'}
            </button>
            <RecomputeResult recomputeState={recomputeState} />
          </div>
        )}

        <div className="objective3-metric-grid">
          <Metric label="Predicted delay" value={formatMinutes(prediction?.production?.delay_min)} />
          <Metric label="P(delay ≥ 15 min)" value={formatPercent(prediction?.production?.p_late15)} />
          <Metric label="Predicted next-leg delay" value={formatMinutes(prediction?.production?.next_delay_min)} />
        </div>

        <h4>Model comparison</h4>
        <table className="objective3-compare-table">
          <thead><tr><th>Model</th><th>Delay (min)</th><th>P(≥15m)</th><th>Next-leg delay (min)</th></tr></thead>
          <tbody>
            {['xgboost', 'fusion', 'production'].map(key => (
              <tr key={key} className={key === 'production' ? 'objective3-production-row' : ''}>
                <td>{key === 'xgboost' ? 'XGBoost' : key === 'fusion' ? 'Cross-attention fusion' : 'Production (average)'}</td>
                <td>{formatMinutes(prediction?.[key]?.delay_min)}</td>
                <td>{formatPercent(prediction?.[key]?.p_late15)}</td>
                <td>{formatMinutes(prediction?.[key]?.next_delay_min)}</td>
              </tr>
            ))}
          </tbody>
        </table>

        <h4>Actual outcome <span className="objective3-actual-flag">(actual, known after the fact)</span></h4>
        {actual ? (
          <div className="objective3-metric-grid">
            <Metric label="Actual departure delay" value={formatMinutes(actual.dep_delay_min)} />
            <Metric label="Actually delayed ≥ 15 min" value={actual.late15 === null || actual.late15 === undefined ? 'unavailable' : actual.late15 ? 'Yes' : 'No'} />
            <Metric label="Next-leg actual delay" value={formatMinutes(actual.next_dep_delay_min)} />
            {(actual.cancelled || actual.diverted) && (
              <Metric label="Disruption" value={[actual.cancelled && 'Cancelled', actual.diverted && 'Diverted'].filter(Boolean).join(', ')} />
            )}
          </div>
        ) : <div className="objective3-empty">Actual outcome unavailable.</div>}
      </Card>

      {nextLeg && (
        <Card title="Next-leg propagation risk" icon={Plane} className="objective3-next-leg-card">
          <p>The same tail's next scheduled leg: {formatNextLegRoute(nextLeg)}{nextLeg.sched_dep_utc ? ` at ${formatSchedTime(nextLeg.sched_dep_utc)}` : ' (schedule unavailable)'}.</p>
          <div className="objective3-metric-grid">
            <Metric label="Predicted delay" value={formatMinutes(nextLeg.pred_delay_min)} />
            <Metric label="Actual delay" value={formatMinutes(nextLeg.actual_dep_delay_min)} />
            <Metric label="In chain bundle" value={nextLeg.in_bundle ? 'Yes' : 'No'} />
          </div>
        </Card>
      )}

      <Card title="Aircraft chain" icon={Compass} className="objective3-chain-card">
        {chainSeries.length === 0 ? <div className="objective3-empty">No chain data available for this aircraft.</div> : (
          <div className="objective3-chart-wrap">
            <ResponsiveContainer width="100%" height={260}>
              <BarChart data={chainSeries}>
                <CartesianGrid strokeDasharray="3 3" />
                <XAxis dataKey="label" tick={{ fontSize: 12 }} />
                <YAxis tick={{ fontSize: 12 }} label={{ value: 'Delay (min)', angle: -90, position: 'insideLeft', fontSize: 12 }} />
                <Tooltip />
                <Legend />
                <Bar dataKey="actualDelayMin" name="Actual delay" fill="#286e9e" />
                <Bar dataKey="predictedDelayMin" name="Predicted delay" fill="#d18b19" />
              </BarChart>
            </ResponsiveContainer>
          </div>
        )}
      </Card>

      <Card title="Top contributing factors" icon={AlertTriangle} className="objective3-reasons-card">
        {topReasons.length === 0 ? <div className="objective3-empty">No contribution data available.</div> : (
          <ul className="objective3-reasons-list">
            {topReasons.map(reason => (
              <li key={reason.feature} className={reason.direction === 'raises' ? 'objective3-reason-raises' : 'objective3-reason-lowers'}>
                <span className="objective3-reason-label">{reason.label}</span>
                <span className="objective3-reason-value">value {reason.value}</span>
                <span className="objective3-reason-bar" style={{ width: `${Math.min(100, Math.abs(reason.contribution_min) * 10)}%` }} />
                <span className="objective3-reason-contribution">{formatMinutes(reason.contribution_min)} ({reason.direction})</span>
              </li>
            ))}
          </ul>
        )}
      </Card>

      <Card title="Decoded weather" icon={Cloud} className="objective3-weather-card">
        <div className="objective3-weather-grid">
          <WeatherColumn label="Origin" weather={weather?.origin} />
          <WeatherColumn label="Destination" weather={weather?.dest} />
        </div>
      </Card>

      <Card title="Explain this prediction" icon={MessageSquareText} className="objective3-explain-card">
        <div className="objective3-explain-actions">
          <button className="objective3-primary" onClick={() => onExplain(false)} disabled={explainState.phase === 'loading'}>
            {explainState.phase === 'loading' ? 'Requesting explanation…' : 'Explain'}
          </button>
          <button className="objective3-secondary" onClick={() => onExplain(true)} disabled={explainState.phase === 'loading'}>
            Use template only
          </button>
        </div>
        {explainState.phase === 'error' && <ErrorMessage text={explainState.error} />}
        {explainState.phase === 'loaded' && explainState.data && <ExplainResult explain={explainState.data} />}
      </Card>
    </div>
  );
}

export default Objective3Prediction;

function Metric({ label, value }) {
  return <div className="objective3-metric"><span className="objective3-metric-label">{label}</span><span className="objective3-metric-value">{value}</span></div>;
}

// Each of `weather.{origin,dest}.{metar,taf,radar}` is a bucket of
// `{ field_key: { label, unit, value } }` -- a set of decoded, readable fields, not a raw
// text string (see API_CONTRACT.md's `weather` shape and `workflow.js::weatherFieldRows`).
function WeatherColumn({ label, weather }) {
  if (!weather) return <div className="objective3-weather-column"><h4>{label}</h4><div className="objective3-empty">Weather unavailable.</div></div>;
  const radarOut = isRadarOutage(weather.radar);
  const metarRows = weatherFieldRows(weather.metar);
  const tafRows = weatherFieldRows(weather.taf);
  const radarRows = weatherFieldRows(weather.radar);
  return (
    <div className="objective3-weather-column">
      <h4>{label}</h4>
      <WeatherBucket title="METAR" rows={metarRows} />
      <WeatherBucket title="TAF" rows={tafRows} />
      <div className={`objective3-weather-bucket${radarOut ? ' objective3-radar-outage' : ''}`}>
        <h5>{radarOut && <Radar size={13} />} Radar <span className="objective3-weather-bucket-summary">({radarStatusSummary(weather.radar)}{radarOut ? ' — outage' : ''})</span></h5>
        {radarRows.length === 0 ? <p className="objective3-empty">No radar fields available.</p> : (
          <dl>{radarRows.map(row => <WeatherRow key={row.label} row={row} />)}</dl>
        )}
      </div>
    </div>
  );
}

function WeatherBucket({ title, rows }) {
  return (
    <div className="objective3-weather-bucket">
      <h5>{title}</h5>
      {rows.length === 0 ? <p className="objective3-empty">No {title} fields available.</p> : (
        <dl>{rows.map(row => <WeatherRow key={row.label} row={row} />)}</dl>
      )}
    </div>
  );
}

function WeatherRow({ row }) {
  return (<><dt>{row.label}</dt><dd>{row.value}</dd></>);
}

function RecomputeResult({ recomputeState }) {
  if (!recomputeState || recomputeState.phase === 'idle') return null;
  if (recomputeState.phase === 'loading') {
    return <p className="objective3-note" role="status">Recomputing with the real Level-B models…</p>;
  }
  if (recomputeState.phase === 'error') {
    return <ErrorMessage text={recomputeState.error} />;
  }
  const recomputed = recomputeState.data?.inference?.recomputed;
  const detail = recomputeState.data?.inference?.detail;
  if (!recomputed) {
    return (
      <div className="objective3-empty">
        Level-B recompute did not return a result{detail ? `: ${detail}` : '.'}
      </div>
    );
  }
  const diffRows = recomputedDiffRows(recomputed);
  return (
    <div className={`objective3-recompute-result ${recomputed.matches_frozen ? 'is-matched' : 'is-mismatched'}`}>
      <p>
        {recomputed.matches_frozen
          ? 'Recomputed prediction matches the frozen value within tolerance (1e-3 min / 1e-4 probability).'
          : 'Recomputed prediction is outside the stated tolerance for at least one output (see max differences below).'}
      </p>
      <table className="objective3-compare-table">
        <thead><tr><th>Model</th><th>Delay (min)</th><th>P(≥15m)</th><th>Next-leg delay (min)</th></tr></thead>
        <tbody>
          {['xgboost', 'fusion', 'production'].map(key => (
            <tr key={key} className={key === 'production' ? 'objective3-production-row' : ''}>
              <td>{key === 'xgboost' ? 'XGBoost' : key === 'fusion' ? 'Cross-attention fusion' : 'Production (average)'}</td>
              <td>{formatMinutes(recomputed[key]?.delay_min)}</td>
              <td>{formatPercent(recomputed[key]?.p_late15)}</td>
              <td>{formatMinutes(recomputed[key]?.next_delay_min)}</td>
            </tr>
          ))}
        </tbody>
      </table>
      {diffRows.length > 0 && (
        <details className="objective3-diff-details">
          <summary>Max absolute difference vs frozen predictions</summary>
          <ul className="objective3-diff-list">
            {diffRows.map(row => <li key={row.key}><code>{row.key}</code>: {row.value}</li>)}
          </ul>
        </details>
      )}
    </div>
  );
}

function ExplainResult({ explain }) {
  const fallback = fallbackReasonLabel(explain.fallback_reason);
  return (
    <div className="objective3-explain-result">
      <div className="objective3-explain-badges">
        <span className={`objective3-source-badge objective3-source-${explain.source}`}>{explainSourceLabel(explain)}</span>
        {fallback && <span className="objective3-fallback-badge"><AlertTriangle size={12} /> {fallback}</span>}
        {explain.cached && <span className="objective3-cached-badge">cached</span>}
      </div>
      <p className="objective3-explain-text">{explain.text}</p>
      <div className={`objective3-number-check ${explain.check?.passed ? 'is-passed' : 'is-failed'}`}>
        <b>Number check:</b> {explain.check?.passed ? 'All numbers in the text matched the underlying record.' : 'Some numbers in the text did not match the record.'}
        {explain.check?.unmatched?.length > 0 && <span> Unmatched: {explain.check.unmatched.join(', ')}</span>}
        {explain.check?.semantic_violations?.length > 0 && <span> Phrasing issues: {explain.check.semantic_violations.join('; ')}</span>}
      </div>
    </div>
  );
}
