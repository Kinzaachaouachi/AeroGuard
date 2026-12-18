import React, { useEffect, useRef, useState } from 'react';
import { BookOpen } from 'lucide-react';
import { api } from '../../shared/api/client.js';
import { Card, ErrorMessage, PageIntro } from '../../shared/components/index.js';
import { ExploreAccidents, HistoricalCase, NarrativeResults } from './components/InvestigationViews.jsx';
import ReportView from './pages/ReportView.jsx';
import { buildSearchParams } from './searchParams.js';
import './styles/case.css';
import './styles/discovery.css';
import './styles/redesign.css';
import './styles/refresh.css';

const EMPTY_FILTERS = { year: '', aircraft: '', location: '', event_type: '', severity: '', weather: '' };
const EMPTY_OPTIONS = { years: [], event_types: [], severity: [], weather: [] };
export default function Objective2Module({ page, health, onNavigate }) {
  const [query, setQuery] = useState('');
  const [results, setResults] = useState([]);
  const [filters, setFilters] = useState(EMPTY_FILTERS);
  const [filterOptions, setFilterOptions] = useState(EMPTY_OPTIONS);
  const [searchInfo, setSearchInfo] = useState({ total: 0, has_more: false });
  const [searchLoading, setSearchLoading] = useState(false);
  const [searchError, setSearchError] = useState('');
  const [searchRevision, setSearchRevision] = useState(0);
  const [viewCase, setViewCase] = useState(false);
  const [selected, setSelected] = useState(null);
  const [selectedMethod, setSelectedMethod] = useState('tfidf');
  const [narrative, setNarrative] = useState('');
  const [narrativeMethod, setNarrativeMethod] = useState('tfidf');
  const [data, setData] = useState(null);
  const [report, setReport] = useState(null);
  const [caseLoading, setCaseLoading] = useState(false);
  const [narrativeLoading, setNarrativeLoading] = useState(false);
  const [reportLoading, setReportLoading] = useState(false);
  const [loadMoreLoading, setLoadMoreLoading] = useState(false);
  const [error, setError] = useState('');
  const searchContext = JSON.stringify({ query, filters });
  const searchContextRef = useRef(searchContext);
  searchContextRef.current = searchContext;

  useEffect(() => {
    let active = true;
    api('/events/filters').then(value => { if (active) setFilterOptions(value); }).catch(() => { if (active) setFilterOptions(EMPTY_OPTIONS); });
    return () => { active = false; };
  }, []);

  useEffect(() => {
    setError(''); setSearchError(''); setReport(null);
    if (page !== 'historical' && page !== 'narrative') { setData(null); setViewCase(false); setSelected(null); }
    else if (page === 'narrative') { setViewCase(false); setSelected(null); }
  }, [page]);

  useEffect(() => {
    const controller = new AbortController();
    const params = buildSearchParams(query, filters, 0);
    let active = true;
    const timer = setTimeout(async () => {
      if (active) { setSearchLoading(true); setSearchError(''); }
      try {
        const response = await api(`/events/search?${params}`, { signal: controller.signal });
        if (active) { setResults(Array.isArray(response.results) ? response.results : []); setSearchInfo({ total: Number(response.total) || 0, has_more: !!response.has_more }); }
      } catch (requestError) {
        if (active && requestError.message !== 'The request was cancelled.') { setSearchError(requestError.message); setResults([]); setSearchInfo({ total: 0, has_more: false }); }
      } finally { if (active) setSearchLoading(false); }
    }, 180);
    return () => { active = false; clearTimeout(timer); controller.abort(); };
  }, [query, filters, searchRevision]);

  function navigate(next) {
    setError(''); setSearchError(''); setReport(null);
    if (next !== 'historical' && next !== 'narrative') { setData(null); setViewCase(false); setSelected(null); }
    else if (next === 'narrative') { setViewCase(false); setSelected(null); }
  }

  async function openHistorical(evId = selected?.ev_id, method = 'tfidf') {
    if (!evId || caseLoading) return;
    setCaseLoading(true); setError(''); setReport(null); setData(null); setSelectedMethod(method); setSelected({ ev_id: evId }); setViewCase(true);
    try { const result = await api('/investigation/historical', { method: 'POST', body: JSON.stringify({ ev_id: evId, hazard_method: method }) }); setSelected(result.event); setData(result); }
    catch (requestError) { setError(requestError.message); }
    finally { setCaseLoading(false); }
  }

  async function selectHistoricalMethod(method) {
    const activeMethod = data?.hazard_method === 'multimodal_nb04' ? 'multimodal' : data?.hazard_method;
    if (!selected?.ev_id || caseLoading || method === activeMethod) return;
    setCaseLoading(true); setError(''); setReport(null); setData(null); setSelectedMethod(method);
    try { const result = await api('/investigation/historical', { method: 'POST', body: JSON.stringify({ ev_id: selected.ev_id, hazard_method: method }) }); setData(result); setSelected(result.event); }
    catch (requestError) { setError(requestError.message); }
    finally { setCaseLoading(false); }
  }

  function openRetrievedCase(evId) {
    if (!evId) return;
    onNavigate('historical');
    setViewCase(true); setData(null); setSelected({ ev_id: evId }); setReport(null);
    openHistorical(evId);
    window.scrollTo({ top: 0, behavior: 'smooth' });
  }

  async function analyzeNarrative() {
    if (narrativeLoading || !narrative.trim()) return;
    setNarrativeLoading(true); setError(''); setReport(null); setData(null);
    try { setData(await api('/investigation/new-narrative', { method: 'POST', body: JSON.stringify({ narrative, hazard_method: narrativeMethod }) })); }
    catch (requestError) { setError(requestError.message); }
    finally { setNarrativeLoading(false); }
  }

  async function createReport(mode) {
    if (reportLoading || !data) return;
    setReportLoading(true); setError(''); setReport(null);
    try { setReport(await api('/investigation/report', { method: 'POST', body: JSON.stringify(mode === 'historical' ? { mode, ev_id: selected.ev_id, snapshot: data } : { mode, narrative, snapshot: data }) })); }
    catch (requestError) { setError(requestError.message); }
    finally { setReportLoading(false); }
  }

  async function loadMore() {
    if (loadMoreLoading || searchLoading) return;
    const requestContext = JSON.stringify({ query, filters });
    const params = buildSearchParams(query, filters, results.length);
    setLoadMoreLoading(true); setSearchError('');
    try {
      const next = await api(`/events/search?${params}`);
      if (searchContextRef.current === requestContext) { setResults(previous => [...previous, ...(Array.isArray(next.results) ? next.results : [])]); setSearchInfo({ total: Number(next.total) || 0, has_more: !!next.has_more }); }
    } catch (requestError) { if (searchContextRef.current === requestContext) setSearchError(requestError.message); }
    finally { setLoadMoreLoading(false); }
  }

  if (page === 'historical') return <>
    {!viewCase && <><PageIntro eyebrow="ACCIDENT EXPLORATION · HISTORICAL RECORDS" title="Discover an accident" description="Search descriptions, places, and aircraft. Narrow the archive with the available record filters."/>
      <ExploreAccidents query={query} setQuery={value => { setQuery(value); setSelected(null); setViewCase(false); }} filters={filters} setFilters={setFilters} options={filterOptions} results={results} total={searchInfo.total} hasMore={searchInfo.has_more} busy={searchLoading || loadMoreLoading} loading={searchLoading} error={searchError} retry={() => setSearchRevision(value => value + 1)} select={row => { setSelected(row); openHistorical(row.ev_id); }} loadMore={loadMore} advancedLookup={value => { setQuery(value); setSelected(null); setViewCase(false); }}/>
    </>}
    {error && <ErrorMessage text={error}/>}
    {viewCase && (data?.event ? <HistoricalCase data={data} multimodalCapability={health?.multimodal_hazard || {}} onSelectMethod={selectHistoricalMethod} onBack={() => { setViewCase(false); setReport(null); }} onReport={() => createReport('historical')} busy={reportLoading || caseLoading} onOpenCase={openRetrievedCase}/> : <div className="inline-empty" role="status">{caseLoading ? `Loading ${selectedMethod === 'multimodal' ? 'combined record analysis' : 'the accident record'}…` : error ? <>{error} <button className="button-outline" disabled={caseLoading} onClick={() => openHistorical(selected?.ev_id, selectedMethod)}>Retry</button>{selectedMethod === 'multimodal' && <button className="button-outline" disabled={caseLoading} onClick={() => openHistorical(selected?.ev_id, 'tfidf')}>Use narrative-based analysis instead</button>}</> : 'Select an accident record to open its investigation workspace.'}</div>)}
    {reportLoading && <div className="inline-note" role="status">Preparing report from the reviewed investigation…</div>}
    {report && <ReportView report={report} onClose={() => setReport(null)} onOpenCase={openRetrievedCase}/>}
  </>;
  if (page === 'narrative') return <>
    <PageIntro eyebrow="NARRATIVE REVIEW · NEW SUBMISSION" title="Review a factual narrative" description="Inspect extracted details and potential contributing factors while keeping the source text traceable."/>
    <Card title="Source narrative" icon={BookOpen} aside={<div className="narrative-method-control"><label>Selected analysis method <select value={narrativeMethod} onChange={event => setNarrativeMethod(event.target.value)}><option value="tfidf">Narrative-based analysis</option><option value="multimodal" disabled>Combined record analysis (historical cases only)</option></select></label><span className="count-label">{narrative.length.toLocaleString()} / 100,000</span></div>}>
      <textarea className="narrative-entry" value={narrative} maxLength={100000} onChange={event => setNarrative(event.target.value)} placeholder="Paste factual narrative text here…" aria-label="Factual narrative"/>
      <p className="inline-note">Combined record analysis is available only for linked historical cases with recorded accident details and occurrence sequence.</p>
      <div className="entry-footer"><span>Extracted values require direct support in the narrative text.</span><button className="button-primary" disabled={!narrative.trim() || narrativeLoading} onClick={analyzeNarrative}>{narrativeLoading ? 'Reviewing…' : 'Review narrative'} <span aria-hidden="true">→</span></button></div>
    </Card>
    {error && <ErrorMessage text={error}/>}
    {narrativeLoading && <div className="inline-note" role="status">Analyzing submitted narrative…</div>}
    {data && !data.event && <NarrativeResults data={data} onReport={() => createReport('new_narrative')} busy={reportLoading}/>}
    {reportLoading && <div className="inline-note" role="status">Preparing report from the reviewed narrative analysis…</div>}
    {report && <ReportView report={report} onClose={() => setReport(null)} onOpenCase={openRetrievedCase}/>}
  </>;
  return null;
}

