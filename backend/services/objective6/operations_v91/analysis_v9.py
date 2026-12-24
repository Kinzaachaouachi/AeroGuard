"""V9 presentation/analysis features; V8 scientific kernel unchanged."""
import math
import json
import csv
import os
import tempfile
from io import StringIO
from pathlib import Path
from datetime import datetime, timezone
from simulation_v8 import profile, evaluate_pcr_detailed, M_PER_FT, MS_PER_KT, finite
from simulation_v6 import number

FIELDS = [('fuel_kg','Carburant'),('lifecycle_co2e_kg','CO₂e cycle de vie'),('fuel_cost_usd','Coût carburant')]
CASES = ['REFERENCE','FLIGHT_ONLY','SAF_ONLY','FLIGHT_AND_SAF']
LABELS = ['Référence','Profil modifié (Jet A-1)','SAF seul','Profil + SAF']

def check_humidity(fe, p, props):
    """Exact installed atmosphere and PCR filter, no fuel/drag calculation."""
    q=p.get('humidity_gkg')
    if q in (None,''):return {'status':'missing','message':'Humidité non renseignée : PCR non évalué.'}
    q=number('Humidité spécifique (g/kg)',q,0,5)
    h=number('Altitude (ft)',p.get('altitude_ft'),props['min_altitude_ft'],props['max_altitude_ft'])
    v=number('TAS (kt)',p.get('tas_kt'),props['min_tas_kt'],props['max_tas_kt'])
    isa=number('Écart ISA',p.get('isa_k'),-5,5)
    dh=number('Variation altitude',p.get('altitude_delta_ft'),-2000,2000)
    dv=number('Variation vitesse',p.get('tas_delta_kt'),-20,20)
    h2=number('Altitude variante',h+dh,props['min_altitude_ft'],props['max_altitude_ft'])
    v2=number('TAS variante',v+dv,props['min_tas_kt'],props['max_tas_kt'])
    states=[]
    for a,b in ((h,v),(h2,v2)):
        x=fe.reconstruct_atmosphere(a*M_PER_FT,b*MS_PER_KT,isa)
        if not all(finite(x.get(k)) and x[k]>0 for k in ('temperature_k','pressure_pa')):
            raise ValueError('Atmosphère reconstruite non valide.')
        states.append(x)
    screen=evaluate_pcr_detailed(fe,*states,q)
    return {'status':'accepted' if screen['both_evaluated'] else 'rejected',
            'message':'Filtre atmosphérique accepté pour les deux profils.' if screen['both_evaluated'] else 'Au moins un état atmosphérique est rejeté. Le carburant peut néanmoins être calculé ; le PCR rejeté reste non évalué.',
            'reference':screen['reference'],'scenario':screen['scenario']}

def objective_summary(s):
    cases=s['fuel_comparison']['situations']
    rows=[]
    for field,label in FIELDS:
        vals=[float(cases[k][field]) for k in CASES]
        low=min(vals)
        rows.append([label,' / '.join(LABELS[i] for i,v in enumerate(vals) if math.isclose(v,low,rel_tol=1e-9,abs_tol=1e-8))])
    def dominates(a,b):
        av=[float(cases[a][k]) for k,_ in FIELDS]; bv=[float(cases[b][k]) for k,_ in FIELDS]
        return all(x<=y or math.isclose(x,y,rel_tol=1e-9,abs_tol=1e-8) for x,y in zip(av,bv)) and any(x<y and not math.isclose(x,y,rel_tol=1e-9,abs_tol=1e-8) for x,y in zip(av,bv))
    rows.append(['Compromis non dominés',' / '.join(LABELS[i] for i,k in enumerate(CASES) if not any(dominates(other,k) for other in CASES if other!=k))])
    return rows

def effect_row(label, amount, base):
    if not finite(amount) or amount<=0:raise ValueError('Consommation isolée non valide.')
    return dict(label=label,status='estimated',fuel_kg=amount,delta_kg=amount-base,delta_pct=(amount-base)/base*100)

def original_effects(run,args,s):
    base=s['reference_fuel_kg']; out=[]
    zero=dict(args,altitude_delta_ft=0,tas_delta_kt=0,isa_delta_k=0,mass_scenario='MEDIUM',pathway='JET_A1',saf_fraction=0)
    for label,key in [('Masse supposée','mass_scenario'),('Altitude','altitude_delta_ft'),('Vitesse vraie','tas_delta_kt'),('Écart ISA','isa_delta_k')]:
        value=args[key]
        if value==zero[key]:
            out.append(dict(label=label,status='unchanged',fuel_kg=base,delta_kg=0.,delta_pct=0.));continue
        try:
            q=run('simulate_flight_profile',dict(zero,**{key:value}))
            if not math.isclose(q['reference_fuel_kg'],base,rel_tol=1e-9,abs_tol=1e-7):raise ValueError('Référence différente lors du calcul isolé.')
            if not math.isclose(q['distance_km'],s['distance_km'],rel_tol=1e-9,abs_tol=1e-7):raise ValueError('Distance différente lors du calcul isolé.')
            out.append(effect_row(label,q['scenario_fuel_kg'],base))
        except Exception as e:
            out.append(dict(label=label,status='rejected',reason=str(e) if isinstance(e,ValueError) else 'Calcul isolé indisponible.'))
    return out

def sensitivity_points(axis,step):
    if axis=='mass':return ['LIGHT','MEDIUM','HEAVY']
    if axis not in ('altitude','speed','isa'):raise ValueError('Axe de sensibilité inconnu.')
    step=number('Pas de sensibilité',step,.5 if axis=='isa' else 1,1000 if axis=='altitude' else 2.5 if axis=='isa' else 10)
    return [-2*step,-step,0.,step,2*step]

def sweep(s,axis,step,fe=None,props=None,run=None,args=None):
    points=sensitivity_points(axis,step);base=s['reference_fuel_kg'];out=[]
    if axis in ('mass','isa') and s.get('simulation_method')=='OPENAP_CUSTOM_EXPERIMENTAL':raise ValueError('Masse et ISA restent fixes dans le mode personnalisé.')
    models=(fe.Drag(props['aircraft_type']),fe.Thrust(props['aircraft_type']),fe.FuelFlow(props['aircraft_type'])) if fe is not None else None
    for delta in points:
        central=delta=='MEDIUM' if axis=='mass' else delta==0
        display={'LIGHT':'Légère','MEDIUM':'Moyenne','HEAVY':'Élevée'}.get(delta) if axis=='mass' else delta
        try:
            if central:amount=base
            elif fe is not None:
                ref=s['reference_profile']
                q=profile(fe,props,props['mass_options_kg'][delta] if axis=='mass' else ref['mass_kg'],ref['altitude_ft']+(delta if axis=='altitude' else 0),
                          ref['tas_kt']+(delta if axis=='speed' else 0),number('Écart ISA modifié',s['isa_k']+(delta if axis=='isa' else 0),-25,25),s['distance_km'],'Point isolé',models)
                amount=q['fuel_kg']
            else:
                q=dict(args,altitude_delta_ft=0,tas_delta_kt=0,isa_delta_k=0,mass_scenario='MEDIUM',pathway='JET_A1',saf_fraction=0)
                q[{'altitude':'altitude_delta_ft','speed':'tas_delta_kt','mass':'mass_scenario','isa':'isa_delta_k'}[axis]]=delta
                r=run('simulate_flight_profile',q)
                if not math.isclose(r['reference_fuel_kg'],base,rel_tol=1e-9,abs_tol=1e-7) or not math.isclose(r['distance_km'],s['distance_km'],rel_tol=1e-9,abs_tol=1e-7):raise ValueError('Référence ou distance différente.')
                amount=r['scenario_fuel_kg']
            point=effect_row(str(delta),amount,base);point['status']='reference' if central else 'estimated'
        except Exception as e:
            point=dict(status='rejected',reason=str(e) if isinstance(e,ValueError) else 'Calcul indisponible.')
        out.append(dict(point,delta=display))
    return {'axis':axis,'unit':{'altitude':'ft','speed':'kt','isa':'K','mass':'hypothèse'}[axis],'points':out}

def enrich(r,s):
    a=r['simulation_analysis'];f=s['fuel_comparison'];cases=f['situations']
    a.update(objectives=objective_summary(s),
             canonical_cases=[{'label':LABELS[i],**{k:float(cases[c][k]) for k,_ in FIELDS}} for i,c in enumerate(CASES)],
             profile_pair=[{'label':'Référence','altitude_ft':s['altitude_ft']-s['altitude_delta_ft'],'tas_kt':s['tas_kt']-s['tas_delta_kt']},
                           {'label':'Variante','altitude_ft':s['altitude_ft'],'tas_kt':s['tas_kt']}],
             sweep=s.get('sweep'),distance_km=s['distance_km'],aircraft_type=s['aircraft_type'],
             baseline_id=s.get('baseline_id'),saved_at=None)
    return r

def csv_bytes(r):
    a=r['simulation_analysis']; out=StringIO(newline='')
    w=csv.writer(out,delimiter=';')
    w.writerow(['AeroGuard V9',r['title'],r['mode']])
    w.writerow(['Paramètre','Valeur']);w.writerows(r['parameters']);w.writerow([])
    w.writerow(['Scénario','Carburant (kg)','CO2e cycle de vie (kg)','Coût ($)'])
    for c in a['canonical_cases']:w.writerow([c['label']]+[c[k] for k,_ in FIELDS])
    w.writerow([]);w.writerow(['Conditions PCR']);w.writerows(a['pcr_rows']);w.writerow([a['pcr_note']])
    if a['effect_rows']:w.writerow([]);w.writerow(['Effets isolés','Carburant','Écart kg','Écart %','Statut']);w.writerows(a['effect_rows'])
    if a.get('sweep'):
        sw=a['sweep'];w.writerow([]);w.writerow(['Variation '+sw['unit'],'Carburant kg','Écart kg','Statut','Motif'])
        for p in sw['points']:w.writerow([p['delta'],p.get('fuel_kg',''),p.get('delta_kg',''),p['status'],p.get('reason','')])
    w.writerow([]);w.writerow(['Source',r['source']]);w.writerows([x] for x in r['limits'])
    return out.getvalue().encode('utf-8-sig')

class History:
    """Explicitly saved snapshots, local single operator. Atomic replacement."""
    def __init__(self,path):self.path=Path(path)
    def read(self):
        if not self.path.exists():return {}
        data=json.loads(self.path.read_text(encoding='utf-8'))
        if not isinstance(data,dict):raise ValueError('Historique V9 illisible.')
        return data
    def write(self,data):
        self.path.parent.mkdir(parents=True,exist_ok=True)
        fd,tmp=tempfile.mkstemp(dir=self.path.parent,prefix='.history-',suffix='.tmp')
        try:
            with os.fdopen(fd,'w',encoding='utf-8') as f:json.dump(data,f,ensure_ascii=False,allow_nan=False,indent=2)
            os.replace(tmp,self.path)
        finally:
            if os.path.exists(tmp):os.unlink(tmp)
    def save(self,token,r):
        if not r.get('simulation_analysis',{}).get('canonical_cases'):raise ValueError('Seules les simulations V9 peuvent être conservées.')
        data=self.read()
        if token not in data:
            if len(data)>=200:raise ValueError('Historique plein (200 simulations).')
            snapshot=json.loads(json.dumps(r,ensure_ascii=False,allow_nan=False))
            snapshot['saved_at']=datetime.now(timezone.utc).isoformat()
            snapshot['report_id']=token;data[token]=snapshot;self.write(data)
        return data[token]
