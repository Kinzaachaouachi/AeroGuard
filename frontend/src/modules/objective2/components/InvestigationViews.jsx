import React, { useMemo, useState } from 'react';
import { Activity, AlertTriangle, ArrowDownRight, ArrowRight, BarChart3, BookOpen, Check, ChevronDown, Clock3, Download, FileText, Gauge, MapPin, Search, Shield, SlidersHorizontal, Wind, X } from 'lucide-react';
import Card from '../../../shared/components/Card.jsx';
function Overview({ health, onNavigate }) {
  return <>
    <section className="overview-banner"><div className="banner-copy"><div className="eyebrow">AVIATION SAFETY · INVESTIGATION SUPPORT</div><h1>Build a clearer picture<br/><span>from the evidence.</span></h1><p>Historical accident records, occurrence analysis, narrative evidence, and case retrieval in a single investigator workspace.</p><button className="button-primary" onClick={() => onNavigate('historical')}>Start a case review <ArrowRight size={15}/></button></div><div className="banner-index"><span>OPERATIONAL RECORD</span><b>01</b><i/><small>Evidence-led review</small></div></section>
    <div className="overview-stats"><Stat value={health?.historical_events?.toLocaleString() || '17,973'} label="HISTORICAL RECORDS" note="Supplied NTSB event data"/><Stat value={health?.hazard_classes || '26'} label="HAZARD CATEGORIES" note="Available analytical classes"/><Stat value="38,041" label="OCCURRENCE RECORDS" note="Structured event sequences"/><Stat value="123,208" label="EVIDENCE SENTENCES" note="Traceable narrative excerpts"/></div>
    <div className="section-heading"><div><div className="eyebrow">INVESTIGATION CAPABILITIES</div><h2>Choose a review workflow</h2></div><span>Historical and narrative analysis</span></div>
    <div className="workflow-grid">
      <button className="workflow-card" onClick={() => onNavigate('historical')}><div className="workflow-top"><span className="workflow-icon"><Search size={18}/></span><span>01 / HISTORICAL</span></div><h3>Historical accident investigation</h3><p>Review accident context, structured occurrence chronology, narrative excerpts, and precomputed similar cases.</p><span className="workflow-link">Open case desk <ArrowRight size={15}/></span></button>
      <button className="workflow-card" onClick={() => onNavigate('narrative')}><div className="workflow-top"><span className="workflow-icon pale"><FileText size={18}/></span><span>02 / NARRATIVE</span></div><h3>New narrative review</h3><p>Submit factual text for category ranking and optional structured detail extraction with quoted evidence.</p><span className="workflow-link">Open narrative desk <ArrowRight size={15}/></span></button>
    </div>
    <div className="capability-strip"><Capability icon={Clock3} title="Structured occurrence analysis"/><Capability icon={BookOpen} title="Narrative evidence extraction"/><Capability icon={Search} title="Similar case retrieval"/><Capability icon={BarChart3} title="Temporal system evaluation"/></div>
    <div className="notice"><AlertTriangle size={16}/><p><b>Investigation support only.</b> Analytical findings are not confirmed causes and do not represent official NTSB conclusions.</p></div>
  </>;
}
function Stat({ value, label, note }) { return <div className="stat-card"><span>{label}</span><b>{value}</b><small>{note}</small></div>; }
function Capability({ icon: Icon, title }) { return <div className="capability"><Icon size={16}/><span>{title}</span></div>; }

function SearchBox({ query, setQuery, results, select, onSubmit, busy, selected }) {
  return <Card title="Locate an accident record" icon={Search} className="search-panel"><div className="search-control"><Search size={17}/><input value={query} onChange={e => setQuery(e.target.value)} onKeyDown={e => e.key === 'Enter' && selected && onSubmit()} placeholder="Search event ID, NTSB report, aircraft, location, or narrative"/><button className="button-primary" disabled={!selected || busy} onClick={onSubmit}>{busy ? 'Loading record…' : 'Open case'} <ArrowRight size={15}/></button>
    {results.length > 0 && <div className="search-results">{results.map(row => <button key={row.ev_id} onClick={() => select(row)}><span><b>{row.ntsb_no || row.ev_id}</b><small>{row.ev_id}</small></span><span>{row.ev_date || 'Date unavailable'} · {[row.ev_city, row.ev_state].filter(Boolean).join(', ')}</span><ArrowRight size={14}/></button>)}</div>}</div></Card>;
}
function SearchGuide() { return <div className="search-guide"><div className="guide-badge"><SlidersHorizontal size={17}/></div><div><b>Search across the supplied event archive</b><p>Results include event identifiers, accident metadata, aircraft details, and factual narrative text. Select a record to open its investigation workspace.</p></div><span>17,973 RECORDS</span></div>; }


function ExploreAccidents({ query, setQuery, filters, setFilters, options, results, total, hasMore, busy, loading, error, retry, select, loadMore, advancedLookup }) {
  const [advanced, setAdvanced] = useState(false);
  const [identifier, setIdentifier] = useState('');
  const filterLabels = { year: 'Year', aircraft: 'Aircraft', location: 'Location', event_type: 'Event type', severity: 'Recorded severity', weather: 'Weather' };
  const activeFilters = Object.entries(filters).filter(([, value]) => value.trim());
  const clearAll = () => {
    setQuery('');
    setFilters({ year: '', aircraft: '', location: '', event_type: '', severity: '', weather: '' });
  };
  const changeFilter = (key, value) => setFilters(prev => ({ ...prev, [key]: value }));
  return <>
    <section className="explore-search"><div className="search-lead"><Search size={18}/><span>SEARCH THE ACCIDENT ARCHIVE</span></div><div className="explore-search-row"><Search size={18}/><input value={query} onChange={e => setQuery(e.target.value)} placeholder="Describe an accident, location, aircraft, or event detail" aria-label="Search accident records"/><button className="button-primary" onClick={() => setQuery(query.trim())}>Search archive <ArrowRight size={15}/></button></div><p>Try phrases such as “engine failure”, “helicopter in Arizona”, or an aircraft manufacturer and type.</p>
      <div className="advanced-toggle"><button onClick={() => setAdvanced(!advanced)}><SlidersHorizontal size={14}/>{advanced ? 'Hide advanced identifier lookup' : 'Advanced: search by event ID or report number'}<ChevronDown size={14} className={advanced ? 'rotate' : ''}/></button></div>
      {advanced && <div className="advanced-lookup"><label htmlFor="identifier-lookup">Direct NTSB event ID or report number</label><div><input id="identifier-lookup" value={identifier} onChange={e => setIdentifier(e.target.value)} onKeyDown={e => e.key === 'Enter' && identifier.trim() && advancedLookup(identifier.trim())} placeholder="e.g. 20150101X15630 or WPR15FA072"/><button className="button-outline" disabled={!identifier.trim()} onClick={() => advancedLookup(identifier.trim())}>Find record</button></div></div>}
    </section>
    <section className="filter-bar"><div className="filter-heading"><SlidersHorizontal size={14}/><b>Refine results</b><button onClick={clearAll} disabled={!query && !activeFilters.length}>Clear all</button></div>
      <div className="filter-group"><h3>Accident record</h3><div className="filter-grid filter-grid-record">
        <FilterSelect label="Year" value={filters.year} options={options.years} onChange={v => changeFilter('year', v)}/>
        <FilterSelect label="Event type" value={filters.event_type} options={options.event_types} onChange={v => changeFilter('event_type', v)}/>
        <FilterSelect label="Recorded severity" value={filters.severity} options={options.severity} onChange={v => changeFilter('severity', v)}/>
      </div></div>
      <div className="filter-group"><h3>Aircraft and conditions</h3><div className="filter-grid filter-grid-context">
        <FilterText label="Aircraft" value={filters.aircraft} placeholder="Manufacturer or aircraft type" onChange={v => changeFilter('aircraft', v)}/>
        <FilterText label="Location" value={filters.location} placeholder="City, state, country" onChange={v => changeFilter('location', v)}/>
        <FilterSelect label="Weather" value={filters.weather} options={options.weather} onChange={v => changeFilter('weather', v)}/>
      </div></div>
      {(query || activeFilters.length > 0) && <div className="active-filters" aria-label="Active search filters"><b>Active search</b>{query && <button onClick={() => setQuery('')}><span>Search: {query}</span><X size={12}/></button>}{activeFilters.map(([key, value]) => <button key={key} onClick={() => changeFilter(key, '')}><span>{filterLabels[key]}: {value}</span><X size={12}/></button>)}</div>}
    </section>
    <div className="results-toolbar"><div><span className="eyebrow">ACCIDENT RECORDS</span><h2>{total.toLocaleString()} <small>matches</small></h2></div><span aria-live="polite">{loading ? 'Updating results… · ' : ''}Showing {results.length ? `1–${results.length}` : '0'} of {total.toLocaleString()}</span></div>
    {error ? <div className="no-results"><AlertTriangle size={20}/><b>Search could not be completed.</b><span>{error}</span><button className="button-outline" onClick={retry}>Retry search</button></div> : loading && !results.length ? <div className="inline-empty" role="status">Searching the historical archive…</div> : results.length ? <div className="accident-grid">{results.map(row => <AccidentResult key={row.ev_id} row={row} onSelect={() => select(row)}/>)}</div> : <div className="no-results"><Search size={20}/><b>No accident records match these search criteria.</b><span>Try a broader description or remove one or more filters.</span></div>}
    {hasMore && <div className="load-more"><button className="button-outline" disabled={busy} onClick={loadMore}>{busy ? 'Loading…' : 'Load more records'} <ArrowDownRight size={14}/></button></div>}
  </>;
}
function FilterSelect({ label, value, options = [], onChange }) { return <label className="filter-field"><span>{label}</span><select value={value} onChange={e => onChange(e.target.value)}><option value="">All</option>{options.map(option => <option key={option} value={option}>{option}</option>)}</select></label>; }
function FilterText({ label, value, placeholder, onChange }) { return <label className="filter-field"><span>{label}</span><input value={value} onChange={e => onChange(e.target.value)} placeholder={placeholder}/></label>; }
function AccidentResult({ row, onSelect }) {
  const aircraft = row.aircraft || {};
  const aircraftName = [aircraft.acft_make, aircraft.acft_model, aircraft.acft_series].filter(Boolean).join(' ');
  return <article className="accident-card"><div className="accident-card-top"><span>{row.ev_type || 'EVENT TYPE NOT RECORDED'}</span><span>{row.ev_year || row.event_year || String(row.ev_date || '').slice(0, 4) || 'YEAR UNAVAILABLE'}</span></div><div className="accident-report-id"><span>REPORT ID</span><b>{present(row.ntsb_no)}</b></div><h3>{[row.ev_city, row.ev_state, row.ev_country].filter(Boolean).join(', ') || 'Location not recorded'}</h3><p className="accident-date">{row.ev_date || 'Date not recorded'} <i/> {aircraftName || 'Aircraft not recorded'}</p><div className="accident-card-facts"><span><small>AIRCRAFT</small><b>{aircraftName || 'Not recorded'}</b></span><span><small>RECORDED SEVERITY</small><b>{present(row.ev_highest_injury)}</b></span></div><div className="accident-card-footer"><span>Event ID · {row.ev_id || 'Unavailable'}</span><button onClick={onSelect}>Investigate <ArrowRight size={14}/></button></div></article>;
}

function HistoricalCase({ data, onBack, onReport, busy, onOpenCase, onSelectMethod, multimodalCapability = {} }) {
  const e = data.event || {};
  const aircraft = data.aircraft || [];
  const aircraftSummary = aircraft.map((row, index) => {
    const detail = [row.acft_make, row.acft_model, row.acft_series].filter(Boolean).join(' ');
    return detail ? `Aircraft ${row.Aircraft_Key ?? index + 1}: ${detail}` : null;
  }).filter(Boolean).join('; ');
  const narrative = data.narrative || e.factual_narrative || '';
  const overview = narrative.split(/(?<=[.!?])\s+/).filter(Boolean).slice(0, 2).join(' ');
  const evidence = data.evidence || [];
  const modalityInfo = data.multimodal_analysis?.modalities || data.modality_availability || {};
  const analysis = data.multimodal_analysis;
  const sourceInfo = analysis?.source_information || {};
  const multimodal = data.hazard_method === 'multimodal_nb04';
  const multimodalReady = multimodalCapability.ready === true || multimodalCapability.model_status === 'initialized';
  const multimodalAssetsReady = multimodalCapability.assets_ready === true;
  const narrativeUsed = multimodal && modalityInfo.narrative?.status === 'available' && typeof sourceInfo.narrative_source === 'string' && sourceInfo.narrative_source.startsWith('narratives_cleaned.csv');
  const structuredUsed = multimodal && Array.isArray(sourceInfo.event_fields) && sourceInfo.event_fields.length > 0;
  const sequenceUsed = multimodal && Array.isArray(sourceInfo.occurrence_records) && sourceInfo.occurrence_records.length > 0;
  return <div className="case-workspace">
    <section className="case-header"><div className="case-location"><button className="back-link" onClick={onBack}>← Back to accident results</button><div className="case-kicker"><span>HISTORICAL CASE</span><i/>{e.ntsb_no || 'REPORT NUMBER UNAVAILABLE'}</div><h1>{[e.ev_city, e.ev_state, e.ev_country].filter(Boolean).join(', ') || 'Accident location unavailable'}</h1><p>{e.ev_date || 'Date unavailable'} <span>·</span> {aircraftSummary || 'Aircraft details unavailable'} <span>·</span> Event {e.ev_id}</p></div><div className="case-actions"><button className="button-outline" onClick={onReport} disabled={busy}><FileText size={15}/> Prepare report</button><div className="report-chip">NTSB · {e.ntsb_no || e.ev_id}</div></div></section>
    <div className="case-id-row"><span><b>CASE IDENTIFICATION</b><small>Event ID <code>{e.ev_id || '—'}</code></small></span><span><b>RECORD STATUS</b><small><i className="status-green"/> Historical record available</small></span><span><b>EVENT CLASS</b><small>{e.ev_type || 'Not recorded'}</small></span></div>
    <section className="executive"><div className="executive-label"><span>EXECUTIVE OVERVIEW</span><ArrowDownRight size={16}/></div><p>{overview || 'No factual narrative is available in the supplied record.'}</p><small>Excerpt from the supplied factual narrative. This overview does not add causal interpretation.</small></section>
    <div className="section-heading case-section-heading"><div><div className="eyebrow">CASE RECORD</div><h2>Accident profile</h2></div><span>Source: supplied NTSB data tables</span></div>
    <AccidentProfile event={e} aircraft={aircraft}/>
    <div className="section-heading case-section-heading"><div><div className="eyebrow">INVESTIGATION ANALYSIS</div><h2>How this case is analyzed</h2></div><span className="not-confirmed"><Shield size={13}/> Research estimates, not confirmed causes</span></div>
    <Card title="Analysis scope" icon={Activity} aside={<label className="method-select-label">Selected analysis <select value={multimodal ? 'multimodal' : 'tfidf'} disabled={busy} onChange={event => onSelectMethod?.(event.target.value)}><option value="tfidf">Narrative-based analysis</option><option value="multimodal" disabled={!multimodalCapability.enabled || !(multimodalAssetsReady || multimodalReady)}>Combined record analysis</option></select></label>}>
      <p className="analysis-method-note">Objective 2 reviews historical NTSB records and ranks hazard categories from the source narrative or, when selected and available, combined narrative, aircraft and event details, and recorded occurrence sequence. It supports evidence review; it does not determine accident cause.</p>
      <p className="analysis-method-note">Predicted probabilities are uncalibrated analytical estimates. They do not establish accident causes or represent official NTSB findings.</p>
      <div className="modality-grid">
        <InformationCard title="Accident narrative" detail="Factual account included in the accident record." used={multimodal ? narrativeUsed : true} selectedMethod={multimodal} sourceStatus={modalityInfo.narrative?.status}/>
        <InformationCard title="Aircraft and accident characteristics" detail="Recorded aircraft, event, and environmental details." used={structuredUsed} selectedMethod={multimodal} sourceStatus={modalityInfo.structured?.status}/>
        <InformationCard title="Recorded occurrence sequence" detail="Events recorded for each aircraft and their within-aircraft order." used={sequenceUsed} selectedMethod={multimodal} sourceStatus={modalityInfo.occurrence_sequence?.status}/>
      </div>
      {!multimodalCapability.enabled && <p className="inline-note">Combined record analysis is not enabled in this environment. Narrative-based analysis remains available.</p>}
      {multimodalCapability.enabled && !multimodalAssetsReady && !multimodalReady && <p className="inline-note">Combined record analysis assets are not ready. This case is currently reviewed with narrative-based analysis.</p>}
      {multimodal && <p className="inline-note">This result used combined record analysis. The modality cards below show which source types were included in this case.</p>}
      {data.multimodal_analysis && <>
        <details className="multimodal-source-details"><summary>View original source field values and provenance</summary><div className="source-value-groups"><section><b>Event record</b>{sourceInfo.event_fields?.map(item => <span key={item.field}>{item.field}<strong>{present(item.value)}</strong></span>)}</section><section><b>Aircraft records</b>{sourceInfo.aircraft_feature_values?.map(item => <span key={item.field}>{item.field}<strong>{present(item.value)}</strong></span>)}</section><section><b>Ordered occurrence records</b>{(sourceInfo.occurrence_records || []).map((item, index) => <span key={`${item.Occurrence_No}-${index}`}>Occurrence {item.Occurrence_No ?? index + 1}<strong>{item.Occurrence_Code ?? 'Code missing'} · phase {item.phase_no ?? 'missing'} · event {item.eventsoe_no ?? 'missing'} · defining {item.Defining_ev ?? 'missing'}</strong></span>)}</section></div></details>
        <HazardResults items={data.hazard_predictions || []} evidence={evidence}/>
        <p className="data-limit-note">{data.multimodal_analysis.interpretation}</p>
      </>}
      {data.hazard_method !== 'multimodal_nb04' && <HazardResults items={data.hazard_predictions || []} evidence={evidence}/>}
      {data.hazard_method !== 'multimodal_nb04' && <p className="data-limit-note">Narrative-based category probabilities are uncalibrated analytical estimates, not confirmed causes or official NTSB findings.</p>}
    </Card>
    <div className="section-heading case-section-heading"><div><div className="eyebrow">EVENT SEQUENCE</div><h2>Occurrence sequence by aircraft</h2></div><span>{data.chronology?.length || 0} source records</span></div>
    <Chronology items={data.chronology || []}/>
    <div className="section-heading case-section-heading"><div><div className="eyebrow">SOURCE MATERIAL</div><h2>Evidence and record completeness</h2></div><span>Supplied source fields</span></div>
    <div className="evidence-section-grid">
      <Card title="Factual narrative excerpts" icon={BookOpen}><EvidenceExplorer items={evidence}/><small className="source-note">Source: narrative evidence sentence records. Sentence number, aircraft key, and source field are retained.</small></Card>
      <Card title="Official NTSB findings" icon={Shield}><OfficialFindings data={data.official_findings}/></Card>
      <Card title="Environmental information" icon={Wind}><EnvironmentalInformation items={data.environmental_information || []}/></Card>
      <Card title="Missing or unavailable information" icon={AlertTriangle}><MissingInformation items={data.missing_information || []} severity={data.severity}/></Card>
    </div>
    <div className="section-heading case-section-heading"><div><div className="eyebrow">REFERENCE SET</div><h2>Similar historical cases</h2></div><span>{retrievalSourceLabel(data.similar_cases_source)}</span></div>
    <SimilarCases items={data.similar_cases || []} available={data.similar_cases_available} source={data.similar_cases_source} reason={data.similar_cases_reason} explanationNote={data.similar_cases_explanation_note} onOpenCase={onOpenCase}/>
    <div className="disclaimer"><AlertTriangle size={16}/><div><b>Research and investigation support</b><span>Potential contributing factors are analytical findings. They are not confirmed causes or official NTSB conclusions.</span></div></div>
  </div>;
}

function InformationCard({ title, detail, used, selectedMethod, sourceStatus }) {
  const usage = used ? 'Included in this analysis' : selectedMethod && (sourceStatus === 'missing' || sourceStatus === 'unavailable') ? 'Not included · source not returned' : selectedMethod ? 'Use not confirmed' : 'Not part of this analysis';
  return <article className={`modality-card ${used ? 'modality-available' : ''}`}><div className="modality-card-head"><b>{title}</b><span>{usage}</span></div><p>{detail}</p></article>;
}

function AccidentProfile({ event, aircraft }) {
  const aircraftRows = Array.isArray(aircraft) ? aircraft : (aircraft ? [aircraft] : []);
  const aircraftSummary = aircraftRows.map((row, index) => { const detail = [row.acft_make, row.acft_model, row.acft_series].filter(Boolean).join(' '); return detail ? `Aircraft ${row.Aircraft_Key ?? index + 1}: ${detail}` : null; }).filter(Boolean).join('; ');
  const cells = [
    ['Date', event.ev_date], ['Local time', event.ev_time, event.ev_tmzn], ['Location', [event.ev_city, event.ev_state, event.ev_country].filter(Boolean).join(', ')],
    ['Aircraft', aircraftSummary], ['Registration', aircraftRows.map(row => row.regis_no).filter(Boolean).join('; ')], ['Operation', aircraftRows.map(row => row.type_fly).filter(Boolean).join('; ')],
    ['Recorded NTSB event type', event.ev_type], ['Recorded NTSB injury classification', event.ev_highest_injury], ['Weather category', event.wx_cond_basic],
    ['Visibility', event.vis_sm, 'SM'], ['Wind', event.wind_vel_kts, 'kt'], ['Lighting', event.light_cond],
  ];
  return <div className="profile-grid">{cells.map(([label, value, unit]) => <div className="profile-cell" key={label}><span>{label}</span><b>{present(value, unit)}</b></div>)}</div>;
}
function present(value, unit = '') { return value !== null && value !== undefined && String(value).trim() ? `${value}${unit ? ` ${unit}` : ''}` : 'Not recorded'; }
function publicText(value) {
  return String(value || '')
    .replace(/\bm[o]del estimates\b/gi, 'analytical estimates')
    .replace(/\bseverity m[o]del\b/gi, 'severity assessment');
}

const STOP_TERMS = new Set(['about', 'above', 'after', 'again', 'against', 'among', 'because', 'before', 'being', 'between', 'could', 'during', 'from', 'having', 'hazard', 'into', 'more', 'other', 'over', 'predicted', 'result', 'some', 'such', 'that', 'their', 'there', 'these', 'they', 'this', 'through', 'under', 'were', 'which', 'while', 'with']);
function evidenceSentences(evidence, narrative) {
  if (Array.isArray(evidence) && evidence.length) return evidence.map(item => ({ text: String(item.sentence_text || ''), ref: item.sentence_no == null ? '' : `Source sentence ${item.sentence_no}` })).filter(item => item.text.trim());
  return String(narrative || '').split(/(?<=[.!?])\s+|\r?\n+/).map(text => ({ text: text.trim(), ref: 'Submitted narrative' })).filter(item => item.text);
}

function hazardEvidence(item, sentences) {
  const name = String(item.hazard_name || item.hazard_key || '');
  const tokens = [...new Set((name.toLowerCase().match(/[a-z0-9]{4,}/g) || []).filter(token => !STOP_TERMS.has(token)))];
  if (!tokens.length) return [];
  return sentences.map(sentence => {
    const text = sentence.text.toLowerCase();
    const matches = tokens.filter(token => text.split(/[^a-z0-9]+/).includes(token));
    const fullPhrase = name.length > 6 && text.includes(name.toLowerCase());
    return { ...sentence, matches, fullPhrase };
  }).filter(item => item.fullPhrase || item.matches.length >= 2).sort((a, b) => Number(b.fullPhrase) - Number(a.fullPhrase) || b.matches.length - a.matches.length).slice(0, 2);
}

function HazardResults({ items, evidence = [], narrative = '' }) {
  if (!items.length) return <div className="inline-empty">No analytical categories are available for this record.</div>;
  const visible = items.slice(0, 5);
  const remaining = items.slice(5);
  const sentences = evidenceSentences(evidence, narrative);
  const rows = predictions => predictions.map((item, index) => {
    const probability = Number(item.probability);
    const barWidth = Number.isFinite(probability) ? Math.max(0, Math.min(1, probability)) * 100 : 0;
    const cues = hazardEvidence(item, sentences);
    return <article className="hazard-result-row" key={`${item.class_id}-${item.rank || index}`}>
      <span className="hazard-result-rank">{String(item.rank || index + 1).padStart(2, '0')}</span>
      <div className="hazard-result-content"><div className="hazard-result-title"><b>{item.hazard_name || 'Unlabeled category'}</b><span>{item.hazard_key || 'Category code unavailable'} · {item.class_id ?? 'Category ID unavailable'}</span></div><p className="hazard-taxonomy-note">Taxonomy category: this label groups a type of reported hazard. It is an analytical class, not an explanation of this event.</p><div className="hazard-probability-track" role="meter" aria-label={`Predicted probability for ${item.hazard_name || 'hazard category'}`} aria-valuemin="0" aria-valuemax="1" aria-valuenow={Number.isFinite(probability) ? probability : 0} aria-valuetext={String(item.probability ?? 'Not recorded')}><i style={{ width: `${barWidth}%` }}/></div>{cues.length ? <div className="hazard-evidence-cues"><b>Possible text association · heuristic only</b>{cues.map((cue, cueIndex) => <blockquote key={`${cue.ref}-${cueIndex}`}>“{cue.text}” <small>{cue.ref} · overlapping terms: {cue.matches.join(', ')}</small></blockquote>)}<small>This keyword overlap is not model attribution, a verified finding, or proof of cause.</small></div> : <small className="hazard-evidence-none">No sentence-level keyword association met the display threshold; no cause is inferred.</small>}</div>
      <span className="hazard-result-value" title="Unrounded probability returned by the analysis">{item.probability === null || item.probability === undefined ? 'Not recorded' : String(item.probability)}</span>
    </article>;
  });
  return <div className="hazard-results"><div className="hazard-results-heading"><b>Ranked hazard categories</b><span>Predicted probability · exact returned value</span></div><div className="hazard-result-list">{rows(visible)}</div>{remaining.length > 0 && <details className="remaining-hazards"><summary>View all {items.length} categories · {remaining.length} more</summary><div className="hazard-result-list">{rows(remaining)}</div></details>}</div>;
}

function Chronology({ items }) {
  if (!items.length) return <div className="inline-empty">No occurrence sequence records are present for this event.</div>;
  const groups = items.reduce((acc, item) => { const key = item.Aircraft_Key == null ? 'unavailable' : String(item.Aircraft_Key); (acc[key] ||= []).push(item); return acc; }, {});
  return <div className="chronology-by-aircraft"><p className="data-limit-note">Occurrence numbers are shown within each aircraft only. They do not establish a globally ordered sequence across aircraft. No accident timestamps are supplied here.</p>{Object.entries(groups).map(([aircraftKey, rows]) => <section className="chron-aircraft" key={aircraftKey}><div className="chron-aircraft-heading"><h3>{aircraftKey === 'unavailable' ? 'Aircraft identifier unavailable' : `Aircraft ${aircraftKey}`}</h3><span>Occurrence order within this aircraft</span></div><div className="chronology">{rows.map((item, index) => <article className="chronology-row" key={`${aircraftKey}-${item.Occurrence_No}-${index}`}><div className="chron-num">{present(item.Occurrence_No)}</div><div className="chron-axis"><i/></div><div className="chron-details"><div className="chron-title"><h3>{item.Occurrence_Description || 'Occurrence description not recorded'}</h3>{item.Defining_ev && <span>DEFINING EVENT</span>}</div><div className="chron-data"><span>Aircraft key <b>{present(item.Aircraft_Key)}</b></span><span>Occurrence code <b>{present(item.Occurrence_Code)}</b></span><span>Flight phase <b>{phaseName(item.phase_no)}</b></span></div></div></article>)}</div></section>)}</div>;
}
function phaseName(value) { return value !== null && value !== undefined && String(value).trim() ? `Code ${value}` : 'Not recorded'; }

function EvidenceExplorer({ items }) {
  const [open, setOpen] = useState({});
  const groups = useMemo(() => items.reduce((acc, item) => { const key = item.source_field || 'Factual narrative'; (acc[key] ||= []).push(item); return acc; }, {}), [items]);
  if (!items.length) return <div className="inline-empty">No narrative evidence excerpts are available for this record.</div>;
  return <div className="evidence-explorer">{Object.entries(groups).map(([source, group]) => { const expanded = open[source] ?? Object.keys(groups).length === 1; return <section className="evidence-group" key={source}><button className="evidence-group-head" onClick={() => setOpen(prev => ({ ...prev, [source]: !expanded }))}><span><BookOpen size={15}/><b>{sourceLabel(source)}</b><small>{group.length} source sentences</small></span><ChevronDown size={16} className={expanded ? 'rotate' : ''}/></button>{expanded && <div className="evidence-rows">{group.map((item, index) => <details className="evidence-row" key={`${item.Aircraft_Key}-${item.sentence_no}-${index}`}><summary><span className="sentence-index">SENTENCE {present(item.sentence_no, '')}</span><span>{item.sentence_text}</span><ChevronDown size={14}/></summary><div className="evidence-full"><p>“{item.sentence_text}”</p><small>EVENT {item.ev_id} · AIRCRAFT KEY {present(item.Aircraft_Key)} · SENTENCE {present(item.sentence_no)} · SOURCE FIELD {sourceLabel(source)}</small></div></details>)}</div>}</section>; })}</div>;
}
function sourceLabel(value) { const labels = { narr_accf: 'Factual narrative (narr_accf)' }; return labels[value] || String(value || 'Factual narrative').replaceAll('_', ' ').replace(/\b\w/g, char => char.toUpperCase()); }

function OfficialFindings({ data }) {
  if (!data) return <div className="inline-empty">Individual NTSB finding statements are unavailable in this package.</div>;
  if (data.status === 'count_only') return <div className="record-note"><b>{data.recorded_count} finding records are counted in event metadata.</b><p>{data.reason}</p></div>;
  return <div className="inline-empty">No individual NTSB finding statements are supplied. Event metadata records no finding entries.</div>;
}

function EnvironmentalInformation({ items }) {
  if (!items.length) return <div className="inline-empty">No environmental measurements or classifications are recorded for this event.</div>;
  return <><div className="environment-grid">{items.map(item => <div className="environment-value" key={item.field}><span>{item.label}</span><b>{present(item.value)}</b></div>)}</div><small className="source-note">Source: supplied NTSB event metadata. These are recorded fields, not category-to-evidence links.</small></>;
}

function MissingInformation({ items, severity }) {
  return <>{items.length ? <details className="missing-information"><summary>{items.length} profile or evidence fields not recorded</summary><div>{items.map((item, index) => <div key={`${item.source}-${item.field}-${index}`}><b>{item.field}</b><span>{item.reason}</span><small>{item.source}</small></div>)}</div></details> : <div className="inline-empty">The displayed profile and evidence fields are present in the supplied records.</div>}<div className="record-note"><b>Separate severity estimate</b><p>{severity?.available ? 'Available as a separate estimate.' : publicText(severity?.reason || 'Unavailable.')} Recorded NTSB severity remains in the accident profile.</p></div></>;
}

function retrievalSourceLabel(source) {
  if (source === 'precomputed_validation') return 'Precomputed validation results';
  if (source === 'live_narrative_bm25') return 'Live narrative lexical search';
  return 'Retrieval unavailable';
}
function SimilarCases({ items, available, source, reason, explanationNote, onOpenCase }) {
  if (!available || !items.length) return <div className="retrieval-empty"><Search size={17}/><div><b>Similar cases unavailable</b><p>{reason || 'The supplied record does not have usable retrieval results.'}</p></div></div>;
  return <div className="similar-grid">{items.map(item => { const event = item.event || {}; const aircraft = (item.aircraft || []).map(row => [row.acft_make, row.acft_model, row.acft_series].filter(Boolean).join(' ')).filter(Boolean); const method = source || (item.similarity_method === 'live_narrative_bm25' ? 'live_narrative_bm25' : 'precomputed_validation'); const sharedTerms = item.shared_terms || []; return <article className="similar-card" key={`${item.rank}-${event.ev_id}`}><div className="similar-top"><span>{retrievalSourceLabel(method)} / {String(item.rank).padStart(2, '0')}</span><ArrowRight size={15}/></div><h3>{event.ntsb_no || event.ev_id || 'NTSB reference unavailable'}</h3><p><MapPin size={13}/>{[event.ev_date, event.ev_city, event.ev_state, event.ev_country].filter(Boolean).join(' · ') || 'Date and location not recorded'}</p><div className="similar-details"><span>Aircraft <b>{aircraft.join('; ') || 'Not recorded'}</b></span><span>Recorded severity <b>{present(event.ev_highest_injury)}</b></span><span>NTSB reference <b>{present(event.ntsb_no)}</b></span></div>{sharedTerms.length > 0 ? <div className="shared-terms"><b>Shared narrative terms</b><span>{sharedTerms.join(' · ')}</span></div> : <div className="similar-note">{item.similarity_reason || explanationNote || 'No per-case similarity explanation is present in the saved result.'}</div>}<button onClick={() => onOpenCase(event.ev_id)} disabled={!event.ev_id}>Open historical case</button></article>; })}</div>;
}

function NarrativeResults({ data, onReport, busy }) {
  const fields = data.field_status || {};
  const extracted = Object.entries(fields).filter(([, item]) => item.status === 'extracted');
  const missing = Object.entries(fields).filter(([, item]) => item.status === 'missing');
  const ambiguous = Object.entries(fields).filter(([, item]) => item.status === 'ambiguous');
  const unavailable = Object.entries(fields).filter(([, item]) => !['extracted', 'missing', 'ambiguous'].includes(item.status));
  return <div className="narrative-results"><div className="results-heading"><div><div className="eyebrow">INVESTIGATION ANALYSIS</div><h2>Submission review</h2></div><button className="button-outline" onClick={onReport} disabled={busy}><FileText size={15}/> Prepare report</button></div>
    <Card title="Narrative overview" icon={BookOpen}><p className="source-overview">{data.cleaned_narrative}</p><span className="source-note">USER-SUPPLIED SOURCE TEXT · ORIGINAL WORDING PRESERVED</span></Card>
    <Card title="Extracted accident information" icon={SlidersHorizontal} aside={<span className={`status-pill ${data.extraction_status === 'completed' ? 'good' : ''}`}>{String(data.extraction_status || 'unavailable').replaceAll('_', ' ')}</span>}>
      {data.extraction_status === 'unavailable' && <p className="inline-note">{data.extraction_message || 'Structured extraction is not configured. Narrative category review remains available.'}</p>}
      {data.extraction_status === 'failed' && <p className="inline-note">Extraction did not complete. Review the source text; no structured values are presented as extracted.</p>}
      {data.extraction_status === 'partial' && <p className="inline-note">Some returned fields did not pass validation. Review the validation details before using extracted information.</p>}
      {extracted.length ? <><p className="inline-note">Quotes are checked for exact occurrence and format. Their meaning has not been independently verified.</p><div className="extracted-grid">{extracted.map(([name, item]) => <div className="extracted-item" key={name}><span>{sourceLabel(name)}</span><b>{item.value}</b><blockquote>{item.evidence}</blockquote><small>VERBATIM SOURCE EXCERPT</small></div>)}</div></> : <div className="inline-empty">No extracted structured fields are available.</div>}
      {missing.length > 0 && <details className="missing-fields"><summary>Not mentioned in the narrative · {missing.length}</summary><div>{missing.map(([name]) => <span key={name}>{sourceLabel(name)} <b>Not mentioned</b></span>)}</div></details>}
      {ambiguous.length > 0 && <details className="missing-fields"><summary>Ambiguous or conflicting text · {ambiguous.length}</summary><div>{ambiguous.map(([name]) => <span key={name}>{sourceLabel(name)} <b>Ambiguous</b></span>)}</div></details>}
      {unavailable.length > 0 && <details className="missing-fields"><summary>Could not be extracted · {unavailable.length}</summary><div>{unavailable.map(([name, item]) => <span key={name}>{sourceLabel(name)} <b>{item.status || 'Unavailable'}</b></span>)}</div></details>}
      {data.extraction_errors?.length > 0 && <details className="missing-fields"><summary>Validation issues · {data.extraction_errors.length}</summary><div>{data.extraction_errors.map((error, index) => <span key={index}>{error}</span>)}</div></details>}
    </Card>
    <Card title="Hazard category estimates" icon={Activity}><HazardResults items={data.hazard_predictions || []} narrative={data.submitted_narrative || data.cleaned_narrative || ''}/><p className="data-limit-note">These are uncalibrated analytical estimates, not confirmed causes or official NTSB findings. Text associations are heuristic keyword cues, not verified category-to-sentence attribution.</p></Card>
    {data.preprocessing_consistency?.status === 'unresolved' && <p className="inline-note">Hazard category estimates use the full narrative. The supplied held-out evaluation used outcome-masked narratives, and its exact masking rules are unavailable; evaluation and live input preprocessing therefore are not confirmed to match.</p>}
    {extracted.some(([, item]) => /weather|wind|visibility|sky|light|wx|temp/i.test(JSON.stringify(item))) && <Card title="Environmental information" icon={Wind}><div className="extracted-grid">{extracted.filter(([name]) => /weather|wind|visibility|sky|light|wx|temp/i.test(name)).map(([name, item]) => <div className="environment-item" key={name}><span>{sourceLabel(name)}</span><b>{item.value}</b><small>Evidence: {item.evidence}</small></div>)}</div></Card>}
    <div className="disclaimer"><AlertTriangle size={16}/><div><b>Investigator review required</b><span>Extracted facts and analytical findings require independent verification. They do not establish causes or official conclusions.</span></div></div>
  </div>;
}
export { Overview, ExploreAccidents, HistoricalCase, NarrativeResults, AccidentProfile, Chronology, EvidenceExplorer, EnvironmentalInformation, HazardResults, SimilarCases, MissingInformation, present, publicText, sourceLabel };
