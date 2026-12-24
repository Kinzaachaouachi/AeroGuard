import React,{useCallback,useEffect,useState} from 'react';
import { Activity, ArrowLeft, ArrowRight, ArrowUpRight, BookOpen, Download, Gauge, Leaf, Plane, RefreshCw, SlidersHorizontal } from 'lucide-react';
import { Card, ErrorMessage, PageIntro } from '../../shared/components/index.js';
import { objective6Requests as requests } from './requests.js';
import { WORKFLOWS,addReport } from './environmentalWorkflow.js';
import Objective6Sustainability from './Objective6Sustainability.jsx';
import { OverviewMetrics,FlightAnalysis,FuelReliability,ClimateImpact,SustainableFuels,ClimateCopilot,ReportCentre } from './EnvironmentalWorkflows.jsx';
import './objective6.css';
import './workspace.css';

const ICONS={flights:Plane,fuel:Gauge,simulation:SlidersHorizontal,climate:Activity,saf:Leaf,copilot:BookOpen,reports:Download};
const pageName=id=>WORKFLOWS.find(w=>w.id===id)?.title||'Overview';

export default function Objective6Workspace(){
 const [page,setPage]=useState('overview'),[visited,setVisited]=useState([]),[data,setData]=useState(null),[status,setStatus]=useState(null),[loading,setLoading]=useState(true),[error,setError]=useState(''),[reports,setReports]=useState([]);
 const onReport=useCallback(r=>setReports(items=>addReport(items,r)),[]);
 const connect=useCallback(async(signal)=>{
  setError('');setLoading(true);
  try{
   const s=await requests.status({signal});if(signal?.aborted)return;setStatus(s);
   if(s.status!=='ready'){setData(null);setError(s.message||'Operations is unavailable.');return}
   const d=await requests.data({signal});if(!signal?.aborted)setData(d);
  }catch(e){if(!signal?.aborted){setData(null);setStatus(null);setError(e.message)}}finally{if(!signal?.aborted)setLoading(false)}
 },[]);
 useEffect(()=>{const ctl=new AbortController();connect(ctl.signal);return ()=>ctl.abort()},[connect]);
 function go(id){
  setPage(id);if(id!=='overview')setVisited(v=>v.includes(id)?v:[...v,id]);window.scrollTo({top:0,behavior:'auto'});
 }
 const ready=status?.status==='ready'&&!!data;
 function renderPage(id){
  if(!ready)return <Card title={pageName(id)} icon={Activity}><div className="inline-note">Start the local Operations and Objective 6 API services, then refresh the Overview connection. No placeholder results are shown.</div><button className="button-outline" type="button" onClick={()=>connect()} disabled={loading}><RefreshCw size={15}/> Refresh connection</button></Card>;
  switch(id){
   case 'flights':return <FlightAnalysis data={data}/>;
   case 'fuel':return <FuelReliability data={data} onReport={onReport}/>;
   case 'simulation':return <Objective6Sustainability onReport={onReport}/>;
   case 'climate':return <ClimateImpact data={data} onReport={onReport}/>;
   case 'saf':return <SustainableFuels data={data} onReport={onReport}/>;
   case 'copilot':return <ClimateCopilot data={data} onReport={onReport}/>;
   case 'reports':return <ReportCentre reports={reports} onReport={onReport}/>;
   default:return null;
  }
 }
 return <div className="objective6-native objective6-workspace">
  {page==='overview'&&<>
   <PageIntro eyebrow="RESEARCH OBJECTIVE 06" title="Environmental Impact & Climate Copilot" description="Explore historical environmental data, evaluate aircraft fuel consumption, compare cruise scenarios, assess sustainable aviation fuels and consult scientific evidence."/>
   <section className="o6-hero"><div><span className="o6-hero-kicker"><Leaf size={16}/> SUSTAINABILITY RESEARCH</span><h2>A more sustainable flight environment.</h2><p>Evidence from the AeroGuard scientific workflow. Historical estimates and exploratory scenarios, not operational flight guidance.</p><button className="hero-primary" type="button" onClick={()=>go('simulation')}>Compare cruise scenarios <ArrowRight size={15}/></button></div><div className="o6-hero-status"><span className={'status-pill '+(ready?'good':'')}>{loading?'Checking service':ready?'Operations connected':'Service unavailable'}</span><strong>V9.1</strong><small>Local scientific engine</small><button type="button" className="button-outline" onClick={()=>connect()} disabled={loading}><RefreshCw size={15}/> Check connection</button></div></section>
   {error&&<><ErrorMessage text="The local environmental service is unavailable. Start Operations V9.1 and the Objective 6 API."/><details className="o6-details"><summary>Original diagnostic</summary><p>{error}</p></details></>}
   <section aria-label="Environmental workflows" className="o6-workflows"><div className="o6-section-head"><div><span className="eyebrow">OBJECTIVE WORKSPACE</span><h2>Environmental analysis workflows</h2></div><span className="count-label">7 workflows</span></div><div className="o6-workflow-grid">
    {WORKFLOWS.map(w=>{const Icon=ICONS[w.id];return <button type="button" key={w.id} className="objective-card objective-card-live o6-workflow" onClick={()=>go(w.id)}><div className="objective-card-top"><span className="objective-icon"><Icon size={20}/></span></div><h3>{w.title}</h3><p>{w.description}</p><span className="objective-action">Open workspace <ArrowUpRight size={15}/></span></button>})}
   </div></section>
   <section aria-label="Environmental overview"><div className="o6-section-head"><div><span className="eyebrow">HISTORICAL DATA</span><h2>Environmental overview</h2></div></div><OverviewMetrics data={data}/></section>
   <p className="o6-muted">University research prototype · No operational certification. Coverage describes available estimates, not scientific accuracy.</p>
  </>}
  {page!=='overview'&&<div className="o6-inner-nav"><button type="button" className="button-outline" onClick={()=>go('overview')}><ArrowLeft size={16}/> Back to Overview</button><span className="o6-muted">Objective 6 / {pageName(page)}</span></div>}
  {visited.map(id=><div className="o6-page" key={id} hidden={page!==id}>{renderPage(id)}</div>)}
 </div>;
}
