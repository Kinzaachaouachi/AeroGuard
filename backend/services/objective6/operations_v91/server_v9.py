"""AeroGuard local, single-operator demonstration. No fake engine results."""
import os, sys, json, math, csv, re, uuid, traceback, importlib, threading, webbrowser
from pathlib import Path
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import urlparse, parse_qs
from io import BytesIO
from datetime import datetime
from presentation_v7 import make_presentation
from simulation_v6 import REFERENCES, FUEL_NAMES, fuel_name, number
from simulation_v7 import NAMES, build_aircraft_catalog, archive_catalog
from simulation_v8 import simulate_extended
from analysis_v9 import check_humidity, original_effects, sweep, enrich, csv_bytes, History, sensitivity_points
ROOT=Path(__file__).resolve().parent
ASSETS=ROOT/'assets'
NAME='AeroGuard_SO5B_COPILOT_V1'
D=json.loads((ASSETS/'validated_results.json').read_text(encoding='utf-8'))
K=json.loads((ASSETS/'environmental_kpis.json').read_text(encoding='utf-8'))

def csv_data(name):
    with (ASSETS/name).open(encoding='utf-8-sig') as f:
        rows=list(csv.DictReader(f))
    for r in rows:
        for k,v in r.items():
            if not v: r[k]=None; continue
            try:
                x=float(v);r[k]=x if math.isfinite(x) else None
            except ValueError: pass
    return rows
AIR=csv_data('E9_environmental_aircraft_profiles.csv')
INV=csv_data('E9_global_environmental_inventory.csv')
REPORTS={}
HISTORY=History(ROOT/'history_v9'/'simulations.json')
_SIM_CATALOG=None

def load_sim_catalog():
    """No scientific engine is loaded until a catalog request is made."""
    global _SIM_CATALOG
    if _SIM_CATALOG is not None:return _SIM_CATALOG
    runtime=engine()
    from openap import prop
    from importlib.metadata import version
    fe=runtime.flight_engine
    archive_types={str(r['aircraft_type']) for r in AIR if r.get('aircraft_type')}
    # D1 reference table is loaded by the installed SO5-B engine (B6.3).
    df=getattr(runtime,'d1_tool_references',None)
    if df is None:
        import pandas as pd
        path=find_engine()/'data'/'d1_tool_references.parquet'
        if path.is_file():df=pd.read_parquet(path)
    if df is not None and 'aircraft_type' in df.columns:archive_types.update(str(x) for x in df['aircraft_type'].dropna())
    aircraft=build_aircraft_catalog(fe,prop,archive_types)
    extended=[];counts={};rejects={};warning=None
    try:
        if df is None:raise ValueError('Fichier B6.3 d1_tool_references.parquet introuvable.')
        extended,counts,rejects=archive_catalog(fe,df,aircraft)
    except Exception as exc:warning=str(exc)
    refs=[dict(r,origin='original_so5a') for r in REFERENCES]+extended
    for a in aircraft:
        ac=a['aircraft_type']
        a['original_references']=sum(r['aircraft_type']==ac for r in REFERENCES)
        a['extended_references']=sum(r['aircraft_type']==ac for r in extended)
        a['d1_intervals']=counts.get(ac,0)
    try:openap_version=version('openap')
    except Exception:openap_version='Non disponible'
    for a in aircraft:a['openap_version']=openap_version
    _SIM_CATALOG=dict(aircraft=aircraft,references=refs,archive_intervals=int(len(df)) if df is not None else 0,
        archive_warning=warning,archive_rejections=rejects,openap_version=openap_version)
    return _SIM_CATALOG

def selected_aircraft(ac):
    rows=load_sim_catalog()['aircraft']
    a=next((r for r in rows if r['aircraft_type']==ac),None)
    if not a:raise ValueError('Type d’appareil absent du catalogue local.')
    if not a['available']:raise ValueError('Appareil non disponible : '+a['reason'])
    return a


def find_engine():
    dirs=[ROOT/NAME,ROOT.parent/NAME,ROOT/'engine'/NAME,ROOT/'engine']
    if os.getenv('AEROGUARD_ENGINE_DIR'):dirs.insert(0,Path(os.environ['AEROGUARD_ENGINE_DIR']))
    return next((p.resolve() for p in dirs if (p/'copilot.py').is_file() and (p/'scientific_tool_engine.py').is_file()),None)

def engine(full=False):
    path=find_engine()
    if not path: raise ValueError('Le moteur scientifique complet doit être installé pour cette action. Les résultats déjà calculés restent consultables.')
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',CUDA_VISIBLE_DEVICES='')
    if str(path) not in sys.path:sys.path.insert(0,str(path))
    return importlib.import_module('copilot' if full else 'scientific_tool_engine')

def run_tool(name,args):
    try:r=engine().execute_scientific_tool(name,args)
    except ValueError:raise
    except Exception as e:raise ValueError('Le moteur local ne peut pas démarrer. Vérifiez son installation dans le terminal.') from e
    if not r.get('success'):
        details=(r.get('result') or {})
        reasons=details.get('rejection_reasons',[]) if isinstance(details,dict) else []
        messages={'INVALID_ATMOSPHERE':'Atmosphère non valide','ALTITUDE_ABOVE_CEILING':'Plafond du modèle dépassé',
            'MACH_LIMIT_EXCEEDED':'Vitesse Mach hors limite','VMO_LIMIT_EXCEEDED':'Vitesse CAS hors limite',
            'MASS_OUTSIDE_BOUNDS':'Masse hors bornes','ISA_REQUEST_MISMATCH':'Température ISA incohérente',
            'MODELED_THRUST_LIMIT_EXCEEDED':'Poussée requise supérieure à la poussée modélisée disponible',
            'INVALID_GROUND_SPEED':'Vitesse au sol non valide','INVALID_FUEL_ESTIMATE':'Estimation de carburant non valide'}
        if reasons:raise ValueError('Scénario refusé : '+ '; '.join(messages.get(k,'Contrôle scientifique non satisfait') for k in reasons)+'. Modifiez les hypothèses et relancez la comparaison.')
        raise ValueError('Le moteur a refusé cette demande. Vérifiez les paramètres et le domaine de validité.')
    return r['result']

def num(x):
    if isinstance(x,bool):raise ValueError('Valeur numérique attendue.')
    x=float(x)
    if not math.isfinite(x):raise ValueError('Valeur numérique finie requise.')
    return x

def fmt(x,d=2):
    return 'Non disponible' if x is None else f'{float(x):,.{d}f}'.replace(',',' ').replace('.',',')

def result(title,mode,metrics,description,source,limits,rows=None,columns=None,answer=None,refs=None,chart=None,parameters=None,presentation=None,simulation_analysis=None):
    r=dict(title=title,mode=mode,metrics=metrics,description=description,source=source,limits=limits,rows=rows or [],columns=columns or [],answer=answer or '',refs=refs or [],chart=chart or [],parameters=parameters or [])
    if presentation is not None:r['presentation']=presentation
    if simulation_analysis is not None:r['simulation_analysis']=simulation_analysis
    token=uuid.uuid4().hex;REPORTS[token]=r
    if len(REPORTS)>200:REPORTS.pop(next(iter(REPORTS)))
    return dict(r,report_id=token)

def sim_view(s,mode):
    f=s['fuel_comparison']
    labels={'REFERENCE':'Référence','FLIGHT_ONLY':'Profil modifié (Jet A-1)','SAF_ONLY':'SAF seul','FLIGHT_AND_SAF':'Profil + SAF'}
    cases=f['situations']; ref=cases['REFERENCE']; custom=s.get('simulation_method')=='OPENAP_CUSTOM_EXPERIMENTAL'; extended=s.get('simulation_method')=='OPENAP_ARCHIVE_EXPERIMENTAL'; experimental=custom or extended
    screen=s.get('conventional_fuel_contrail_screen',{})
    saving=s['reference_fuel_kg']-s['scenario_fuel_kg']; avoided=f['combined_abatement_kg']; cost=f['incremental_cost_usd']
    refmass=s.get('reference_mass_kg',s['assumed_mass_kg']) if experimental else next((r['medium_mass_kg'] for r in REFERENCES if r['baseline_id']==s['baseline_id']),None)
    newmass=s['assumed_mass_kg']
    refduration=s['reference_profile']['duration_min'] if experimental else s['duration_min']-s['duration_change_min'] if s.get('duration_change_min') is not None else None
    def signed(n,d=2):
        if round(n,d)==0:n=0
        return ('+' if n>0 else '')+fmt(n,d)
    def change(n,unit):return ('hausse de '+fmt(n)+' '+unit if n>1e-8 else 'baisse de '+fmt(-n)+' '+unit if n< -1e-8 else 'inchangé')
    desc=(
        f"Sur {fmt(s['distance_km'])} km, le profil modifié consomme {fmt(s['scenario_fuel_kg'])} kg, contre {fmt(s['reference_fuel_kg'])} kg pour la référence. "
        f"Carburant : {change(-saving,'kg')} ({signed(-s['fuel_savings_pct'])} %). "
        f"Profil + SAF : CO₂e de cycle de vie {change(-avoided,'kg')} ; coût du carburant {change(cost,'$')}."
    )
    rows=[]; chart=[]; interpretation=[]
    for k in labels:
        v=cases[k]; pct=100*(v['lifecycle_co2e_kg']-ref['lifecycle_co2e_kg'])/ref['lifecycle_co2e_kg']; delta=v['fuel_cost_usd']-ref['fuel_cost_usd']
        rows.append([labels[k],fmt(v['fuel_kg']),fmt(v['lifecycle_co2e_kg']),fmt(v['fuel_cost_usd']),signed(pct)+' %',signed(delta)+' $'])
        chart.append({'label':labels[k],'value':v['lifecycle_co2e_kg']})
        if k!='REFERENCE':interpretation.append([labels[k],f"CO₂e : {change(v['lifecycle_co2e_kg']-ref['lifecycle_co2e_kg'],'kg')} ({signed(pct)} %). Coût : {change(delta,'$')}."])
    unchanged_profile=(abs(s['altitude_delta_ft'])<1e-9 and abs(s['tas_delta_kt'])<1e-9
        and abs(s.get('isa_delta_k',0))<1e-9 and refmass==newmass)
    no_saf=(float(f['saf_fraction'])==0)
    # Keep all canonical cases for traceability; only merge truly equivalent cases.
    groups={k:[k] for k in labels}
    if unchanged_profile and no_saf: groups={'REFERENCE':list(labels)}
    elif unchanged_profile: groups={'REFERENCE':['REFERENCE','FLIGHT_ONLY'],'SAF_ONLY':['SAF_ONLY','FLIGHT_AND_SAF']}
    elif no_saf: groups={'REFERENCE':['REFERENCE','SAF_ONLY'],'FLIGHT_ONLY':['FLIGHT_ONLY','FLIGHT_AND_SAF']}
    def equivalent(keys):
        return all(math.isclose(float(cases[k][field]),float(cases[keys[0]][field]),rel_tol=1e-10,abs_tol=1e-8)
                   for k in keys for field in ('fuel_kg','lifecycle_co2e_kg','fuel_cost_usd'))
    if not all(equivalent(keys) for keys in groups.values()):groups={k:[k] for k in labels}
    display_rows=[]; series={title:[] for title in ('fuel','co2','cost')}
    for k,keys in groups.items():
        name=' / '.join(labels[key] for key in keys)
        row=rows[list(labels).index(k)][:]
        row[0]=name;display_rows.append(row)
        for title,field in [('fuel','fuel_kg'),('co2','lifecycle_co2e_kg'),('cost','fuel_cost_usd')]:
            series[title].append({'label':name,'value':cases[k][field]})
    group_note=('Les quatre cas sont conservés. Les cas identiques sont regroupés dans les graphiques '
                'parce que le profil ou le mélange ne change pas.' if len(groups)<4 else '')
    effect_rows=[]
    for effect in s.get('individual_effects') or []:
        if effect['status']=='rejected':
            effect_rows.append([effect['label'],'Non évalué','—','—',effect['reason']])
        else:
            effect_rows.append([effect['label'],fmt(effect['fuel_kg'])+' kg',signed(effect['delta_kg'])+' kg',
                                signed(effect['delta_pct'])+' %','Inchangé' if effect['status']=='unchanged' else 'Calculé'])
    if unchanged_profile and no_saf:focus='Aucun paramètre ni mélange modifié : les quatre cas sont identiques.'
    elif unchanged_profile:focus='Profil identique : l’écart de CO₂e et de coût provient uniquement du mélange SAF.'
    elif no_saf:focus='Aucun SAF : l’écart provient uniquement du profil modifié.'
    else:focus='Le profil et le mélange SAF varient ; les effets peuvent interagir.'
    def tied_min(field):
        best=min(v[field] for v in cases.values())
        return ' / '.join(labels[k] for k in labels if math.isclose(cases[k][field],best,rel_tol=1e-9,abs_tol=1e-8))
    interpretation.extend([
        ['Émissions les plus faibles',tied_min('lifecycle_co2e_kg')+' (parmi les quatre cas étudiés).'],
        ['Coût carburant le plus faible',tied_min('fuel_cost_usd')+' (parmi les quatre cas étudiés).'],
        ['Origine des écarts',focus],
        ['Ce que signifie le gain',('Masse identique pour les deux profils.' if refmass==newmass else 'Attention : la masse supposée change de '+fmt(refmass,0)+' à '+fmt(newmass,0)+' kg. Le gain n’est pas attribuable à la seule altitude ou vitesse.')+' Les effets des paramètres du profil sont groupés ; les quatre cas isolent le mélange SAF, pas chaque paramètre de vol.']
    ])
    def pcr_label(v):return 'Favorables' if v==1 else 'Non favorables' if v==0 else 'Non évaluées'
    def flag(v):return 'Oui' if v==1 else 'Non' if v==0 else 'Non évalué'
    pcr_rows=[['Conditions PCR (traînées persistantes)',pcr_label(screen.get('reference_pcr')),pcr_label(screen.get('scenario_pcr'))]]
    if experimental and screen:
        a,b=screen['reference'],screen['scenario']
        pcr_rows.extend([['Formation initiale (SAC)',flag(a['sac']),flag(b['sac'])],['Sursaturation par rapport à la glace (ISSR)',flag(a['issr']),flag(b['issr'])],
        ['Humidité relative sur glace',fmt(a['rhi_pct'],1)+' %' if a['rhi_pct'] is not None else 'Non évaluée',fmt(b['rhi_pct'],1)+' %' if b['rhi_pct'] is not None else 'Non évaluée']])
        pcr_note=('Humidité historique issue des données météo B6.3, maintenue constante : ' if extended else 'Hypothèse : ')+fmt(screen['humidity_gkg'],3)+' g de vapeur d’eau par kg d’air humide, constante pour les deux profils ; atmosphère reconstruite et carburant conventionnel. PCR = SAC et ISSR. Aucun effet propre au SAF ni météo réelle.'
        if not screen['both_evaluated']:
            pcr_note+=' Non évalué ne signifie pas non favorable.'
            for title,row in [('Référence',a),('Variante',b)]:
                if not row['valid']:pcr_note+=' '+title+' : '+row.get('reason','Contrôle atmosphérique non satisfait.')
    elif experimental:pcr_note=('PCR non évalué : '+s['pcr_error'] if s.get('pcr_error') else 'PCR non évalué : humidité spécifique absente ou hors plage.')+' Cela ne signifie pas absence de traînée.'
    else:
        pcr_note='Évaluation SO5-A avec météo reconstruite et carburant conventionnel. PCR = conditions de formation initiale (SAC) et de persistance (ISSR), pas une traînée observée.'
        if screen.get('comparable_sensitivity_cases') is not None:pcr_note+=' Cas de sensibilité comparables : '+str(screen['comparable_sensitivity_cases'])+'/9.'
    params=[['Appareil',s.get('aircraft_name',NAMES.get(s['aircraft_type'],s['aircraft_type']))+' ('+s['aircraft_type']+')'],
        ['Origine','Profil hypothétique sans référence historique' if custom else ('Reconstruction B6.3 · '+s['baseline_id'] if extended else 'Segment SO5-A '+s['baseline_id'])],
        ['Distance commune',fmt(s['distance_km'])+' km'],
        ['Altitude initiale / modifiée',fmt(s['altitude_ft']-s['altitude_delta_ft'],0)+' / '+fmt(s['altitude_ft'],0)+' ft'],
        ['Vitesse vraie initiale / modifiée',fmt(s['tas_kt']-s['tas_delta_kt'],2)+' / '+fmt(s['tas_kt'],2)+' kt'],
        ['Masse supposée initiale / modifiée',fmt(refmass,0)+' / '+fmt(newmass,0)+' kg'],
        ['Durée initiale / modifiée',fmt(refduration)+' / '+fmt(s['duration_min'])+' min'],
        ['Carburant',fuel_name(f['fuel_pathway'])+' · '+fmt(f['saf_fraction']*100,1)+' % SAF']]
    if f.get('saf_required_kg') is not None:params.append(['Mélange du profil modifié',fmt(f['saf_required_kg'])+' kg SAF + '+fmt(f['jet_required_kg'])+' kg Jet A-1'])
    if experimental:
        params.extend([['Écart ISA initial / modifié',fmt(s['isa_k'],1)+' / '+fmt(s['isa_k']+s.get('isa_delta_k',0),1)+' K'],['Hypothèse de vent','Nul pour les deux profils'],['Humidité spécifique',fmt(screen['humidity_gkg'],3)+' g/kg' if screen else 'Non renseignée'],['Propriétés / masse',s.get('properties_source','SO5-A')]])
        if s.get('openap_version'):params.append(['Version OpenAP',s['openap_version']])
        params.extend([['Mach initial / modifié',fmt(s['reference_profile']['mach'],3)+' / '+fmt(s['scenario_profile']['mach'],3)],['Ratio de poussée (référence / variante)',fmt(100*s['reference_profile']['thrust_ratio'],1)+' % / '+fmt(100*s['scenario_profile']['thrust_ratio'],1)+' %']])
        if extended:
            a=s['archive_reference']
            params.extend([['Segment / vol d’origine',str(a['sample_id'])+' / '+a['flight_id']],['Durée historique observée',fmt(a['duration_min'])+' min'],['Source de la TAS',a['tas_source']]])
    else:params.append(['Variation de température ISA',fmt(s['isa_delta_k'],1)+' K'])
    limits=['Croisière uniquement ; étude exploratoire, non certifiée, pas une consigne de vol.',
        'CO₂e sur le cycle de vie du carburant ; les effets climatiques des traînées ne sont pas intégrés au total. Prix et intensités carbone : hypothèses SO5-A/SO4.',
        'Le SAF ne supprime pas les émissions de combustion ; son bénéfice étudié est celui du cycle de vie.']
    if experimental:
        limits+=['Extension scientifique V7, restitution V9. Vent nul, masse constante dans chaque profil ; atmosphère reconstruite. Pas de D1/OOD ni d’intervalle d’incertitude ; pas de validation des marges de décrochage.']
        if extended:limits+=['Données historiques B6.3, sélection A1.2 et contrôle physique ; durée recalculée à vent nul. Pas une reproduction du vol réel ni une nouvelle référence SO5-A validée.']
    else:limits+=['Référence et variante modélisées : masses supposées, météo reconstruite.']
    return result('Comparaison de croisière — '+('profil personnalisé' if custom else 'reconstruction historique expérimentale' if extended else 'référence historique SO5-A'),mode,[
        ['Carburant du profil modifié',fmt(s['scenario_fuel_kg'])+' kg'],
        ['Économie de carburant' if saving>=0 else 'Carburant supplémentaire',fmt(abs(saving))+' kg'],
        ['CO₂e évité' if avoided>=0 else 'CO₂e supplémentaire',fmt(abs(avoided))+' kg'],
        ['Réduction CO₂e cycle de vie' if avoided>=0 else 'Hausse CO₂e cycle de vie',fmt(abs(f['combined_reduction_pct']))+' %'],
        ['Surcoût carburant' if cost>=0 else 'Économie de coût',fmt(abs(cost))+' $']],
        desc,'SO5-A / OpenAP, comparaison SAF et criblage PCR ; '+('extension expérimentale V7 sans référence historique.' if custom else 'extension V7 / B6.3, critères A1.2.' if extended else 'références SO5-A originales.'),limits,
        rows,['Scénario','Carburant (kg)','CO₂e (kg)','Coût ($)','Δ CO₂e (%)','Δ coût ($)'],chart=chart,parameters=params,
        simulation_analysis={'interpretation':interpretation,'pcr_rows':pcr_rows,'pcr_note':pcr_note,'display_rows':display_rows,'series':series,'group_note':group_note,'focus':focus,'effect_rows':effect_rows})

def enriched_view(s,mode):
    r=enrich(sim_view(s,mode),s)
    r['calculated_at']=datetime.now().astimezone().isoformat()
    REPORTS[r['report_id']]=r
    return r

def predict_view(p,u,mode):
    rows=[[label,fmt(u[k]['fuel_lower_kg']),fmt(u[k]['fuel_upper_kg'])] for label,k in [('Absolue','absolute_interval'),('Normalisée','normalized_interval')]]
    return result('Estimation de consommation',mode,[['Carburant estimé',fmt(p['predicted_fuel_kg'])+' kg'],['CO₂ de combustion',fmt(p['combustion_co2_kg'])+' kg'],['Durée du segment',fmt(p['duration_min'])+' min']],f"Pour cet intervalle de {fmt(p['duration_min'])} min, le modèle D1 estime {fmt(p['predicted_fuel_kg'])} kg de carburant et {fmt(p['combustion_co2_kg'])} kg de CO₂ de combustion. Les bornes montrent l’incertitude exploratoire de l’estimation (niveau nominal {u['absolute_interval']['nominal_level_pct']} %, pas une probabilité garantie). Plus l’intervalle est large, moins l’estimation est précise." ,'SO2-C D1 (aviation + météo), SO2-D calibration, SO5-B B6.3.',['La consommation estimée n’est pas une mesure réelle.','Le niveau nominal ne constitue pas une garantie de couverture.','Inférence sur références historiques supportées uniquement.'],rows,['Méthode de calibration','Borne basse (kg)','Borne haute (kg)'],parameters=[['Référence technique',str(p['sample_id'])],['Appareil',p['aircraft_type']],['Durée',fmt(p['duration_min'])+' min'],['Niveau nominal',str(u['absolute_interval']['nominal_level_pct'])+' %']])

def saf_view(s,mode,params):
    a=s.get('summary',s)
    keys=[('avoided_co2e_t','CO₂e évité',' t'),('saf_blend_pct','Part de SAF',' %'),('total_fuel_t','Carburant étudié',' t'),('incremental_cost_musd','Surcoût',' M$'),('reduction_pct','Réduction du cycle de vie',' %'),('remaining_co2e_t','CO₂e restant',' t')]
    m=[[label,fmt(a[k])+unit] for k,label,unit in keys if a.get(k) is not None]
    if not m: raise ValueError('Format de sortie non reconnu.')
    rows=[]
    allocations=s.get('allocations_t')
    if isinstance(allocations,dict):
        rows=[[fuel_name(k),fmt(v)] for k,v in allocations.items()]
        if a.get('jet_required_t') is not None:rows.append(['Jet A-1 conventionnel',fmt(a['jet_required_t'])])
    elif isinstance(s.get('allocation'),list):
        for row in s['allocation']:
            name=row.get('pathway',row.get('fuel_pathway'))
            amount=next((row[k] for k in ['fuel_t','allocated_fuel_t','saf_t','allocation_t'] if k in row),None)
            if name is not None and amount is not None:rows.append([fuel_name(name),fmt(amount)])
    summary='Le modèle recherche la réduction maximale du CO₂e de cycle de vie sous les contraintes de budget, de mélange et de ressources du scénario.'
    if a.get('total_fuel_t') is not None and abs(a['total_fuel_t']-D['saf']['total_fuel_t'])>1e-7:
        summary+=' La demande diffère du cas de référence : les résultats représentent un scénario hypothétique.'
    if a.get('saf_required_t') is not None and a.get('jet_required_t') is not None:
        summary+=f" Pour cette demande, le calcul alloue {fmt(a['saf_required_t'])} tonnes de SAF et {fmt(a['jet_required_t'])} tonnes de Jet A-1."
    if a.get('incremental_cost_musd') is not None:
        summary+=f" Surcoût estimé : {fmt(a['incremental_cost_musd'])} millions de dollars, par rapport au carburant conventionnel."
    if a.get('avoided_co2e_t') is not None:
        summary+=f" Émissions de cycle de vie évitées : {fmt(a['avoided_co2e_t'])} tonnes de CO₂e (modélisées, non mesurées)."
    if s.get('request_budget_musd') is not None and a.get('incremental_cost_musd') is not None:
        budget=s['request_budget_musd']
        summary+=f" Budget saisi : {fmt(budget)} M$. Marge de budget : {fmt(budget-a['incremental_cost_musd'])} M$."
    if a.get('saf_blend_pct') is not None:
        summary+=f" Part SAF du mélange : {fmt(a['saf_blend_pct'])} %. Un budget plus élevé ne garantit pas une allocation plus grande : les contraintes de mélange et de ressources restent applicables."

    return result('Plan de carburants durables',mode,m,summary,'SO4 / optimisation linéaire ; vérification numérique B6.2.',['Périmètre : scénario de demande en carburant, non une prévision de vols complets.','Prix, ressources, intensités carbone et rendements sont des hypothèses.','Disponibilité réelle et certification des carburants non vérifiées.'],rows,['Filière','Quantité (t)'] if rows else [],parameters=params)

def flight_data(aircraft,query):
    try:import pyarrow.parquet as pq
    except ImportError:raise ValueError('La consultation par vol nécessite pyarrow. Exécutez python -m pip install pyarrow.')
    columns=['flight_id','aircraft_type','observed_intervals','co2_kg_total_available','co2_coverage_pct','pcr_favorable_pct']
    table=pq.read_table(ASSETS/'environmental_flights.parquet',columns=columns)
    q=query.casefold();out=[];total=0
    for r in table.to_pylist():
        if aircraft and r['aircraft_type']!=aircraft:continue
        if q and q not in str(r['flight_id']).casefold():continue
        total+=1
        if len(out)<100:
            out.append({k:(None if isinstance(v,float) and not math.isfinite(v) else v) for k,v in r.items()})
    return {'rows':out,'total':total}

def action(a,p):
    live=bool(p.get('live'))
    if a=='humidity_check':
        if not live:raise ValueError('Contrôle atmosphérique local requis.')
        return check_humidity(engine().flight_engine,p,selected_aircraft(p.get('aircraft_type')))
    if a=='history_list':
        return {'items':list(reversed(list(HISTORY.read().values())))}
    if a=='history_save':
        token=p.get('report_id')
        if not isinstance(token,str) or token not in REPORTS:raise ValueError('Résultat introuvable. Relancez la simulation.')
        return HISTORY.save(token,REPORTS[token])
    if a=='history_remove':
        token=p.get('report_id');items=HISTORY.read()
        if not isinstance(token,str) or token not in items:raise ValueError('Simulation enregistrée introuvable.')
        del items[token];HISTORY.write(items);return {'ok':True}
    if a in ('simulation','simulation_custom','simulation_archive') and p.get('sweep_axis'):
        if not live:raise ValueError('L’analyse de sensibilité exige le moteur local.')
        if a=='simulation_custom' and p['sweep_axis'] not in ('altitude','speed'):raise ValueError('Masse et ISA restent fixes dans le mode personnalisé.')
        sensitivity_points(p['sweep_axis'],p.get('sweep_step'))
    if a=='co2':
        fuel=num(p['fuel']);
        if fuel<0:raise ValueError('La masse doit être positive ou nulle.')
        return result('Bilan de combustion Jet A-1','Calcul local',[['Carburant',fmt(fuel)+' kg'],['CO₂ de combustion',fmt(fuel*3.16)+' kg']], 'Facteur de conversion : 3,16 kg CO₂ par kg de Jet A-1.','SO3 / SO5-B, facteur de combustion Jet A-1.', ['CO₂ de combustion uniquement. Ne représente ni le CO₂e de cycle de vie ni les effets non-CO₂.'],parameters=[['Carburant',fmt(fuel)+' kg']])
    if a=='prediction':
        sample=int(p.get('sample_id',107223));level=int(p.get('level',90))
        if live: x=run_tool('predict_reference_fuel',{'sample_id':sample});u=run_tool('get_fuel_uncertainty',{'sample_id':sample,'nominal_level':level})
        else:
            if sample!=107223 or level!=90:raise ValueError('Seul le segment 107223 au niveau 90 % est disponible en consultation enregistrée. Activez le moteur pour un autre choix.')
            x,u=D['prediction'],D['uncertainty']
        return predict_view(x,u,'Calcul en direct' if live else 'Résultat enregistré')
    if a=='references':
        args={'limit':20,'offset':int(p.get('offset',0))}
        if p.get('aircraft'):args['aircraft_type']=p['aircraft']
        return run_tool('list_prediction_references',args)
    if a=='sim_catalog':
        return load_sim_catalog()
    if a=='custom_limits':
        return selected_aircraft(p.get('aircraft_type'))
    if a=='simulation_custom':
        if not live:raise ValueError('Le mode personnalisé exige un calcul avec le moteur scientifique local.')
        props=selected_aircraft(p.get('aircraft_type'))
        fe=engine().flight_engine
        s=simulate_extended(fe,p,props)
        if p.get('sweep_axis'):s['sweep']=sweep(s,p['sweep_axis'],p.get('sweep_step'),fe=fe,props=props)
        return enriched_view(s,'Calcul expérimental en direct')
    if a=='simulation_archive':
        if not live:raise ValueError('La reconstruction historique exige le moteur local.')
        ref=next((r for r in load_sim_catalog()['references'] if r.get('origin')=='archive_experimental' and r['baseline_id']==p.get('baseline_id')),None)
        if ref is None:raise ValueError('Référence historique expérimentale inconnue.')
        props=selected_aircraft(ref['aircraft_type'])
        fe=engine().flight_engine
        s=simulate_extended(fe,p,props,ref)
        if p.get('sweep_axis'):s['sweep']=sweep(s,p['sweep_axis'],p.get('sweep_step'),fe=fe,props=props)
        return enriched_view(s,'Calcul expérimental en direct')
    if a=='simulation':
        args=dict(baseline_id=p.get('baseline_id','BASE_0004'),altitude_delta_ft=num(p.get('altitude_delta_ft',500)),tas_delta_kt=num(p.get('tas_delta_kt',5)),mass_scenario=p.get('mass_scenario','MEDIUM'),isa_delta_k=num(p.get('isa_delta_k',0)),pathway=p.get('pathway','HEFA_UCO'),saf_fraction=num(p.get('saf_fraction',.25)))
        if args['baseline_id'] not in {r['baseline_id'] for r in REFERENCES}:raise ValueError('Référence historique non disponible.')
        for key,label,lo,hi in [('altitude_delta_ft','Variation altitude (ft)',-2000,2000),('tas_delta_kt','Variation vitesse (kt)',-20,20),('isa_delta_k','Variation ISA (K)',-5,5),('saf_fraction','Part SAF',0,.5)]:
            number(label,args[key],lo,hi)
        if args['mass_scenario'] not in ('LIGHT','MEDIUM','HEAVY'):raise ValueError('Hypothèse de masse inconnue.')
        if args['pathway'] not in FUEL_NAMES:raise ValueError('Filière SAF inconnue.')
        if args['pathway']=='JET_A1' and args['saf_fraction']!=0:raise ValueError('Jet A-1 seul exige 0 % de SAF.')
        if live:s=run_tool('simulate_flight_profile',args)
        else:
            if args!=dict(baseline_id='BASE_0004',altitude_delta_ft=500,tas_delta_kt=5,mass_scenario='MEDIUM',isa_delta_k=0,pathway='HEFA_UCO',saf_fraction=.25):raise ValueError('Ce nouveau scénario nécessite le moteur OpenAP. Le cas enregistré peut être consulté avec les paramètres initiaux.')
            s=D['simulation']
        if p.get('individual_effects') is True:
            if not live:raise ValueError('Les effets isolés exigent le moteur local.')
            s=dict(s,individual_effects=original_effects(run_tool,args,s))
        if p.get('sweep_axis'):
            s=dict(s,sweep=sweep(s,p['sweep_axis'],p.get('sweep_step'),run=run_tool,args=args))
        return enriched_view(s,'Calcul en direct' if live else 'Résultat enregistré')
    if a=='saf':
        fuel=num(p.get('total_fuel_t',D['saf']['total_fuel_t']));budget=num(p.get('budget_musd',15))
        if fuel<=0 or budget<0:raise ValueError('La demande doit être positive et le budget ne peut pas être négatif.')
        if live:s=run_tool('optimize_saf_allocation',dict(total_fuel_t=fuel,budget_musd=budget,objective='max_abatement'))
        else:
            if abs(fuel-D['saf']['total_fuel_t'])>1e-7 or budget!=15:raise ValueError('Une nouvelle optimisation nécessite le moteur scientifique. Le cas enregistré correspond au budget de 15 M$.')
            s=D['saf']
        return saf_view(dict(s,request_budget_musd=budget),'Calcul en direct' if live else 'Résultat enregistré',[['Demande',fmt(fuel)+' t'],['Budget additionnel',fmt(budget)+' M$']])
    if a=='chat_status':
        return {'groq_ready':bool(os.getenv('GROQ_API_KEY','').strip()),'engine_present':bool(find_engine())}
    if a=='chat':
        q=str(p.get('question','')).strip()
        if not q or len(q)>1500:raise ValueError('Saisissez une question de 1 à 1 500 caractères.')
        if not os.getenv('GROQ_API_KEY','').strip():raise ValueError('Configurez GROQ_API_KEY dans le terminal avant de lancer l’application.')
        c=engine(True);c.ALLOW_PROJECT_DATA=False
        r=c.climate_copilot(q,verbose=False)
        if r['status']!='ANSWER_GENERATED':
            status=r['status']
            reasons={
                'API_ERROR':'GroqCloud est indisponible, la clé est refusée, le quota est atteint ou le modèle ne répond pas. Consultez le terminal (code HTTP), sans partager votre clé.',
                'CITATION_REVIEW_REQUIRED':'La réponse n’a pas passé le contrôle des références scientifiques. Les éléments non vérifiés ne sont pas affichés.',
                'ANSWER_TRUNCATED':'La réponse a été tronquée. Essayez une question plus courte.',
                'EMPTY_ANSWER':'Le modèle n’a pas produit de réponse.',
                'MAX_API_CALLS_REACHED':'Le nombre maximal d’appels a été atteint.',
                'TOOL_BUDGET_EXCEEDED':'Le nombre maximal d’outils a été atteint.'
            }
            raise ValueError(reasons.get(status,'La réponse n’a pas pu être validée.')+' ['+status+']')
        view=make_presentation(r['answer'],r.get('references',[]),r.get('trace',[]))
        if view['missing']:
            raise ValueError('La réponse contient des références non vérifiées. Reformulez la question. [CITATION_REVIEW_REQUIRED]')
        return result('Synthèse de l’assistant AeroGuard','Réponse en direct',[],q,'SO5-B / Climate Copilot, GroqCloud et preuves récupérées.',['Identifiants des citations contrôlés ; exactitude scientifique de chaque affirmation non garantie.','Ne pas utiliser comme instruction opérationnelle.'],answer=view['answer'],presentation=view)
    if a=='chat_example':
        # Archived evidence, never reported as a live tool execution.
        raw='Le critère de Schmidt-Appleman décrit les conditions thermodynamiques favorables à la formation initiale. La sursaturation par rapport à la glace (ISSR) favorise la persistance. Le screening PCR combine ces conditions. [C:EXTDOC_000717_CH0001]\n\n1 000 kg de Jet A-1 × 3,16 = 3 160 kg de CO₂ de combustion. [T2]'
        refs=[{'citation_id':'C:EXTDOC_000717_CH0001','type':'document','title':'Pycontrails v0.66.1 — régions de traînées persistantes'},{'citation_id':'T2','type':'scientific_tool','tool':'Calcul du CO₂ de combustion (Jet A-1)','source':'SO3 / SO5-A — facteur de combustion Jet A-1'}]
        view=make_presentation(raw,refs)
        return result('Exemple de consultation scientifique','Résultat enregistré',[['CO₂ de combustion', '3 160 kg']], 'Question enregistrée : conditions des traînées persistantes et CO₂ de 1 000 kg de Jet A-1.','SO5-B B7.2 et B8 / documents Pycontrails.',['Exemple archivé, pas une nouvelle réponse du LLM.','Conditions favorables ne prouvent pas une traînée réelle.'],answer=view['answer'],presentation=view)
    if a=='reset':
        if 'copilot' in sys.modules:sys.modules['copilot'].reset_copilot_memory()
        return {'ok':True}
    if a=='flights':return flight_data(str(p.get('aircraft','')),str(p.get('query','')))
    raise ValueError('Action inconnue.')

# PDF rendered locally from the exact server-side displayed record.
def pdf_bytes(r):
    from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,KeepTogether,PageBreak
    from reportlab.lib.styles import getSampleStyleSheet,ParagraphStyle
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.graphics.shapes import Drawing,Rect,String
    from xml.sax.saxutils import escape
    import unicodedata
    def plain(x):
        x=str(x).replace('CO₂','CO2').replace('×','x').replace('−','-').replace('–','-').replace('—','-').replace('\u202f',' ').replace('\u00a0',' ')
        x=x.translate(str.maketrans('₀₁₂₃₄₅₆₇₈₉','0123456789'))
        x=x.replace('Δ','Écart').replace('**','').replace('≤','<=').replace('≥','>=').replace('≈','~').replace('√','sqrt')
        return x.encode('cp1252','replace').decode('cp1252')
    def par(s,style='BodyText'):return Paragraph(escape(plain(s)).replace('\n','<br/>'),styles[style])
    styles=getSampleStyleSheet();styles.add(ParagraphStyle(name='Brand',fontName='Helvetica-Bold',fontSize=11,textColor=colors.HexColor('#147D73'),spaceAfter=12));styles['Title'].textColor=colors.HexColor('#16354B');styles['Heading2'].textColor=colors.HexColor('#1D6279');styles['BodyText'].leading=15;styles['BodyText'].spaceAfter=7
    b=BytesIO();doc=SimpleDocTemplate(b,pagesize=A4,rightMargin=43,leftMargin=43,topMargin=42,bottomMargin=43,title=plain(r['title']))
    story=[par('AEROGUARD / SUSTAINABILITY','Brand'),par(r['title'],'Title'),par(f"Note d’aide à la décision | {r['mode']} | {datetime.now():%d/%m/%Y %H:%M}"),Spacer(1,8),par('Synthèse','Heading2'),par(r['description'])]
    if r.get('simulation_analysis'):
        # Two deliberate pages for the bounded four-case comparison.
        a=r['simulation_analysis']
        styles.add(ParagraphStyle(name='Compact',parent=styles['BodyText'],fontSize=9.2,leading=11.5,spaceAfter=2))
        styles.add(ParagraphStyle(name='SmallHeader',parent=styles['Heading2'],fontSize=12,leading=14,spaceBefore=6,spaceAfter=4))
        def compact(x):return par(x,'Compact')
        def tab(rows,widths,header=False):
            t=Table([[compact(v) for v in row] for row in rows],colWidths=widths,repeatRows=1 if header else 0)
            t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#DCEEF1' if header else '#EAF4F3')),
                ('ROWBACKGROUNDS',(0,1 if header else 0),(-1,-1),[colors.HexColor('#F1F6F8'),colors.white]),
                ('VALIGN',(0,0),(-1,-1),'TOP'),('TOPPADDING',(0,0),(-1,-1),2),('BOTTOMPADDING',(0,0),(-1,-1),2)]))
            return t
        story=[par('AEROGUARD / SUSTAINABILITY','Brand'),par(r['title'],'Title'),compact(f"{r['mode']} | {datetime.fromisoformat(r['calculated_at']):%d/%m/%Y %H:%M}" if r.get('calculated_at') else r['mode']),
            par('Synthèse','SmallHeader'),compact(r['description']),tab(r['metrics'],[310,190]),
            par('Comparaison des quatre scénarios','SmallHeader'),
            KeepTogether([tab([r['columns']]+r['rows'],[132,68,73,71,79,77],True)]),
            compact('Les écarts sont calculés avant arrondi : un écart de 0,01 peut apparaître entre valeurs affichées. CO2e : cycle de vie du carburant.')]
        dr=Drawing(500,21*len(r['chart'])+6); maximum=max(x['value'] for x in r['chart']) or 1
        for i,x in enumerate(r['chart']):
            y=21*(len(r['chart'])-i-1)+3;dr.add(String(0,y+4,plain(x['label']),fontSize=8.5));dr.add(Rect(160,y,260*x['value']/maximum,12,fillColor=colors.HexColor('#287D83'),strokeColor=None));dr.add(String(426,y+3,fmt(x['value']),fontSize=8.5))
        story.extend([par('CO2e de cycle de vie (kg)','SmallHeader'),dr,par('Interprétation comparative','SmallHeader')])
        story.extend(compact(k+' : '+v) for k,v in a['interpretation'])
        story.extend([PageBreak(),par('AEROGUARD / SUSTAINABILITY','Brand'),par('Hypothèses et limites','Heading2'),
            tab([['Paramètre','Valeur']]+r['parameters'],[211,289],True),
            par('Conditions favorables aux traînées (PCR)','SmallHeader'),
            KeepTogether([tab([['Critère','Référence','Profil modifié']]+a['pcr_rows'],[224,138,138],True)]),compact(a['pcr_note']),
            par('Périmètre et précautions','SmallHeader')])
        story.extend(compact('• '+v) for v in r['limits'])
        story.extend([KeepTogether([par('Source scientifique','SmallHeader'),compact(r['source'])])])
        if a.get('canonical_cases'):
            story.extend([PageBreak(),par('AEROGUARD / SUSTAINABILITY','Brand'),par('Comparaison multicritère','Heading2')])
            for field,title,unit in [('fuel_kg','Consommation de carburant','kg'),('fuel_cost_usd','Coût du carburant','$')]:
                dr=Drawing(500,21*4+6);maximum=max(c[field] for c in a['canonical_cases']) or 1
                for i,c in enumerate(a['canonical_cases']):
                    y=21*(3-i)+3;dr.add(String(0,y+4,plain(c['label']),fontSize=8.5))
                    dr.add(Rect(160,y,260*c[field]/maximum,12,fillColor=colors.HexColor('#287D83'),strokeColor=None))
                    dr.add(String(426,y+3,fmt(c[field]),fontSize=8.5))
                story.extend([par(title+' ('+unit+')','SmallHeader'),dr])
            story.extend([par('Critères et compromis','SmallHeader'),tab([['Critère','Cas étudiés']]+a['objectives'],[142,358],True),
                compact('Non dominé : aucun des quatre cas ne présente à la fois des résultats au moins aussi faibles sur les trois critères et un résultat strictement plus faible sur au moins un critère. Aucun classement opérationnel.'),
                par('Comparaison des profils constants','SmallHeader'),tab([['Profil','Altitude (ft)','TAS (kt)']]+[[x['label'],fmt(x['altitude_ft'],0),fmt(x['tas_kt'],2)] for x in a['profile_pair']],[160,170,170],True)])
        if a.get('effect_rows'):
            story.extend([PageBreak(),par('AEROGUARD / SUSTAINABILITY','Brand'),
                par('Sensibilité : un paramètre à la fois','Heading2'),
                compact('Chaque calcul modifie uniquement le paramètre indiqué à partir du profil de référence. Même distance ; Jet A-1. Les effets ne sont pas additifs et ne constituent pas des recommandations.'),
                tab([['Paramètre','Carburant','Écart (kg)','Écart (%)','Statut']]+a['effect_rows'],[95,74,74,66,191],True),
                compact('Les résultats refusés ne sont pas estimés. Étude expérimentale, non opérationnelle.')])
        if a.get('sweep'):
            sw=a['sweep']
            if not a.get('effect_rows'):story.extend([PageBreak(),par('AEROGUARD / SUSTAINABILITY','Brand')])
            story.extend([par('Balayage de sensibilité','Heading2'),
            compact('Hypothèses autour de la référence, à distance identique, Jet A-1 ; tous les autres paramètres de la référence restent constants. Ni optimisation ni intervalle d’incertitude.'),
            tab([['Variation ('+sw['unit']+')','Carburant (kg)','Écart (kg)','Statut']]+[[(x['delta'] if isinstance(x['delta'],str) else fmt(x['delta'],2)),fmt(x.get('fuel_kg')),fmt(x.get('delta_kg')),x.get('reason','Référence' if x['status']=='reference' else 'Calculé')] for x in sw['points']],[82,100,90,228],True)])
            from reportlab.graphics.shapes import Line
            points=sw['points'];height=23*len(points)+9
            dr=Drawing(500,height);maximum=max([1]+[abs(x['delta_kg']) for x in points if 'delta_kg' in x])
            dr.add(Line(250,3,250,height-2,strokeColor=colors.HexColor('#78939E')))
            for i,x in enumerate(points):
                y=23*(len(points)-i-1)+4
                label=x['delta'] if isinstance(x['delta'],str) else fmt(x['delta'],2)+' '+sw['unit']
                dr.add(String(0,y+3,plain(label),fontSize=8.5))
                if 'delta_kg' in x:
                    d=x['delta_kg'];w=155*abs(d)/maximum
                    if w:dr.add(Rect(250-w if d<0 else 250,y,w,11,fillColor=colors.HexColor('#287D83' if d<0 else '#BA7E3C'),strokeColor=None))
                    dr.add(String(415,y+3,fmt(d)+' kg',fontSize=8.5))
                else:dr.add(String(415,y+3,'Non evalué',fontSize=8.5))
            story.append(KeepTogether([par('Écart de carburant par rapport à la référence','SmallHeader'),dr]))
        def sim_footer(c,doc):
            c.setStrokeColor(colors.HexColor('#D6E5EA'));c.line(43,35,552,35)
            c.setFont('Helvetica',8);c.setFillColor(colors.HexColor('#52697A'))
            c.drawString(43,22,'AeroGuard | Analyse exploratoire - non certifiee');c.drawRightString(552,22,str(doc.page))
        doc.build(story,onFirstPage=sim_footer,onLaterPages=sim_footer)
        return b.getvalue()
    if r['metrics']:
        data=[[par(k),par(v)] for k,v in r['metrics']]; t=Table(data,colWidths=[280,220]);t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,-1),colors.HexColor('#EAF4F3')),('LINEBELOW',(0,0),(-1,-1),.5,colors.white),('VALIGN',(0,0),(-1,-1),'TOP'),('TOPPADDING',(0,0),(-1,-1),8),('BOTTOMPADDING',(0,0),(-1,-1),5)]));story.extend([t,Spacer(1,12)])
    if r['parameters']:
        story.append(par('Paramètres de la demande','Heading2'));story.extend(par(k+' : '+v) for k,v in r['parameters'])
    if r['rows']:
        story.append(par('Comparaison des résultats','Heading2'));n=len(r['columns']);data=[[par(c) for c in r['columns']]]+[[par(v) for v in row] for row in r['rows']];t=Table(data,colWidths=[500/n]*n,repeatRows=1);t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#DCEEF1')),('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,colors.HexColor('#F1F6F8')]),('VALIGN',(0,0),(-1,-1),'TOP')]));story.append(t)
    if r['chart']:
        dr=Drawing(500,26*len(r['chart'])+10);maximum=max(x['value'] for x in r['chart']) or 1
        for i,x in enumerate(r['chart']):
            y=26*(len(r['chart'])-i-1)+4;dr.add(String(0,y+5,plain(x['label']),fontSize=9));dr.add(Rect(120,y,280*x['value']/maximum,15,fillColor=colors.HexColor('#287D83'),strokeColor=None));dr.add(String(405,y+4,fmt(x['value']),fontSize=9))
        story.append(KeepTogether([par('Comparatif CO2e sur le cycle de vie (kg)','Heading2'),dr]))
    if r['answer']:story.extend([par('Éléments de réponse','Heading2'),par(r['answer'])])
    v=r.get('presentation')
    if v:
        if v['calculations']:
            story.append(par('Résultats des calculs exécutés','Heading2'))
            for calc in v['calculations']:
                story.extend([par(calc['label']+' : '+calc['value']),par(calc['formula']),par(calc['detail'])])
        if v['documents']:
            story.append(par('Sources scientifiques citées','Heading2'))
            for d in v['documents']:
                story.append(par('['+d['label']+'] '+d['title']))
                if d['pages']: story.append(par('Page(s) : '+', '.join(d['pages'])))
                if d['url']:
                    from xml.sax.saxutils import quoteattr
                    story.append(Paragraph('<link href='+quoteattr(d['url'])+' color="#176c91">Consulter la référence</link>',styles['BodyText']))
                story.append(par('Identifiants techniques : '+', '.join(d['chunks'])))
        if v['tools']:
            story.append(par('Outils scientifiques','Heading2'))
            for t in v['tools']:
                status='Exécuté avec succès' if t['success'] is True else ('Échec' if t['success'] is False else 'Preuve enregistrée ; exécution non vérifiée ici')
                story.append(par('['+t['label']+'] '+t['name']+' — '+status+((' · '+t['source']) if t['source'] else '')))
        if v['retrieved_unused']: story.append(par(str(v['retrieved_unused'])+' fragment(s) récupéré(s) mais non cité(s).'))
        story.extend(par(n) for n in v['notes'])
        for i,formula in enumerate(v['unsupported'],1):
            story.append(par('Formule technique '+str(i)+' : '+formula))

    story.append(par('Périmètre et précautions','Heading2'));story.extend(par('• '+s) for s in r['limits']);story.extend([par('Sources','Heading2'),par(r['source'])]);story.extend(par(s) for s in r['refs'])
    def footer(c,doc):c.setStrokeColor(colors.HexColor('#D6E5EA'));c.line(43,35,552,35);c.setFont('Helvetica',8);c.setFillColor(colors.HexColor('#52697A'));c.drawString(43,22,'AeroGuard | Analyse exploratoire - non certifiee');c.drawRightString(552,22,str(doc.page))
    doc.build(story,onFirstPage=footer,onLaterPages=footer);return b.getvalue()

class Handler(BaseHTTPRequestHandler):
    def send_data(self,body,kind='application/json; charset=utf-8',code=200,filename=None):
        self.send_response(code);self.send_header('Content-Type',kind);self.send_header('Content-Length',str(len(body)));self.send_header('Cache-Control','no-store');self.send_header('X-Content-Type-Options','nosniff');
        if filename:self.send_header('Content-Disposition',f'attachment; filename="{filename}"')
        self.end_headers();self.wfile.write(body)
    def js(self,x,code=200):self.send_data(json.dumps(x,ensure_ascii=False,allow_nan=False).encode(),code=code)
    def do_GET(self):
        p=urlparse(self.path).path
        if p=='/api/data':return self.js({'kpis':K,'aircraft':AIR,'inventory':INV,'engine_present':bool(find_engine()),'groq_ready':bool(os.getenv('GROQ_API_KEY','').strip()),'saf_fuel':D['saf']['total_fuel_t'],'portfolio':D['summary']['portfolio'],'sim_references':REFERENCES,'fuel_names':FUEL_NAMES})
        if p.startswith('/csv/') or p.startswith('/pdf/'):
            token=p.split('/')[-1]
            try:r=HISTORY.read().get(token) or REPORTS.get(token)
            except (ValueError,OSError):return self.js({'error':'Historique local illisible.'},500)
            if not r:return self.js({'error':'Rapport introuvable. Régénérez le résultat.'},404)
            try:
                if p.startswith('/csv/'):
                    if not r.get('simulation_analysis',{}).get('canonical_cases'):return self.js({'error':'Export CSV indisponible.'},400)
                    return self.send_data(csv_bytes(r),'text/csv; charset=utf-8',filename='AeroGuard_V9_'+token[:8]+'.csv')
                filename='AeroGuard_V9_simulation_'+token[:8]+'.pdf' if r.get('simulation_analysis') else 'AeroGuard_rapport.pdf'
                return self.send_data(pdf_bytes(r),'application/pdf',filename=filename)
            except Exception:traceback.print_exc();return self.js({'error':'Génération PDF impossible. Vérifiez ReportLab.'},500)
        files={'/':('web/index.html','text/html; charset=utf-8'),'/style.css':('web/style_v9.css','text/css; charset=utf-8'),'/app.js':('web/app_v9.js','application/javascript; charset=utf-8'),'/xai.png':('assets/d1_ig_features.png','image/png'),'/modalities.png':('assets/d1_ig_modalities.png','image/png')}
        if p in files:
            f,t=files[p];return self.send_data((ROOT/f).read_bytes(),t)
        return self.js({'error':'Page introuvable'},404)
    def do_POST(self):
        if self.headers.get('Origin') not in (None,'http://127.0.0.1:8765','http://localhost:8765'):return self.js({'error':'Origine non autorisée'},403)
        try:
            if self.path!='/api/action':return self.js({'error':'Page introuvable'},404)
            length=int(self.headers.get('Content-Length','0'))
            if length>20000:raise ValueError('Demande trop grande.')
            p=json.loads(self.rfile.read(length));return self.js(action(p['action'],p))
        except (ValueError,KeyError,TypeError) as e:return self.js({'error':str(e)},400)
        except Exception:traceback.print_exc();return self.js({'error':'Action indisponible. Consultez le terminal pour le diagnostic.'},500)

if __name__=='__main__':
    url='http://127.0.0.1:8765';server=HTTPServer(('127.0.0.1',8765),Handler);print('AeroGuard : '+url,flush=True)
    if '--no-browser' not in sys.argv:threading.Timer(.6,lambda:webbrowser.open(url)).start()
    try:server.serve_forever()
    except KeyboardInterrupt:server.server_close()
