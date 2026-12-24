"""V8: same V7 calculation and bounds, clearer diagnostics, optional counterfactuals."""
import math
import re
from collections import Counter
from simulation_v6 import (REFERENCES, MASS_ASSUMPTIONS, FUEL_NAMES, fuel_name,
    evaluate_custom_pcr, number, _checked_positive, _properties as original_properties)

M_PER_FT=.3048
MS_PER_KT=1852/3600
DISTANCE=(50,270)
ARCHIVE_DISTANCE=(1,1200)
ALTITUDE=(25000,45000)
TAS=(250,550)
ISA=(-25,25) # V7 archive reconstruction; custom remains -5..5
NAMES={'A19N':'Airbus A319neo','A20N':'Airbus A320neo','A21N':'Airbus A321neo',
'A306':'Airbus A300-600','A318':'Airbus A318','A319':'Airbus A319','A320':'Airbus A320',
'A321':'Airbus A321','A332':'Airbus A330-200','A333':'Airbus A330-300','A339':'Airbus A330-900',
'A343':'Airbus A340-300','A359':'Airbus A350-900','A35K':'Airbus A350-1000','A388':'Airbus A380-800',
'B37M':'Boeing 737 MAX 7','B38M':'Boeing 737 MAX 8','B39M':'Boeing 737 MAX 9','B3XM':'Boeing 737 MAX 10',
'B734':'Boeing 737-400','B737':'Boeing 737-700','B738':'Boeing 737-800','B739':'Boeing 737-900',
'B744':'Boeing 747-400','B748':'Boeing 747-8','B752':'Boeing 757-200','B763':'Boeing 767-300',
'B772':'Boeing 777-200','B773':'Boeing 777-300','B77L':'Boeing 777-200LR','B77W':'Boeing 777-300ER',
'B788':'Boeing 787-8','B789':'Boeing 787-9','B78X':'Boeing 787-10','MD11':'McDonnell Douglas MD-11',
'C550':'Cessna Citation II','E145':'Embraer ERJ 145','E170':'Embraer E170','E190':'Embraer E190',
'E195':'Embraer E195','E75L':'Embraer E175 (long wing)','GLF6':'Gulfstream G650'}

def code(x):
    return str(x).strip().upper()

def display_name(ac, p=None):
    return NAMES.get(ac, str((p or {}).get('aircraft') or ac))

def finite(x):
    try:return math.isfinite(float(x))
    except (ValueError,TypeError):return False

def physical_properties(fe, prop, ac, native):
    if ac not in native:raise ValueError('Aucun modèle OpenAP natif pour cet appareil. Aucune substitution.')
    raw=prop.aircraft(ac)
    props={k:_checked_positive(k,raw[src]) for k,src in
      [('aircraft_ceiling_m','ceiling'),('aircraft_maximum_mach','mmo'),
       ('aircraft_vmo_kt','vmo'),('aircraft_oew_kg','oew'),('aircraft_mtow_kg','mtow')]}
    lo,hi=props['aircraft_oew_kg'],props['aircraft_mtow_kg']
    if not lo<hi:raise ValueError('OEW / MTOW incohérents.')
    masses={k:lo+f*(hi-lo) for k,f in [('LIGHT',.25),('MEDIUM',.5),('HEAVY',.75)]}
    # Preserve the four original study mass envelopes exactly, no other reference dependence.
    if ac in MASS_ASSUMPTIONS:
        orig=original_properties(fe,ac)
        for key,v in orig.items():
            if key.startswith('aircraft_') and not math.isclose(props[key],v,rel_tol=1e-6):
                raise ValueError('Propriétés OpenAP différentes de la version étudiée dans SO5-A.')
        masses=dict(MASS_ASSUMPTIONS[ac])
        if abs(masses['LIGHT']-orig['lower_mass_kg'])>1e-6 or abs(masses['HEAVY']-orig['upper_mass_kg'])>1e-6:
            raise ValueError('Hypothèses SO5-A incompatibles avec le moteur installé.')
    max_alt=min(ALTITUDE[1], math.floor(props['aircraft_ceiling_m']/M_PER_FT))
    if max_alt<ALTITUDE[0]:raise ValueError('Plafond inférieur au périmètre de croisière de cette étude.')
    cruise=raw.get('cruise') or {}
    m=cruise.get('mach')
    if not finite(m) or not 0<float(m)<props['aircraft_maximum_mach']+1e-6:m=.9*props['aircraft_maximum_mach']
    return dict(props,aircraft_type=ac,aircraft_name=display_name(ac,raw),
        mass_options_kg=masses,min_mass_kg=masses['LIGHT'],max_mass_kg=masses['HEAVY'],
        default_mass_kg=masses['MEDIUM'],min_altitude_ft=ALTITUDE[0],max_altitude_ft=max_alt,
        min_tas_kt=TAS[0],max_tas_kt=TAS[1],cruise_mach=float(m),
        min_distance_km=DISTANCE[0],max_distance_km=DISTANCE[1],
        source='SO5-A A2' if ac in MASS_ASSUMPTIONS else 'OpenAP natif · hypothèses de masse A2 extrapolées')

def profile(fe, p, mass, h, v, isa, distance, label, models=None):
    h=number(label+' : altitude (ft)',h,p['min_altitude_ft'],p['max_altitude_ft'])
    v=number(label+' : vitesse vraie (kt)',v,p['min_tas_kt'],p['max_tas_kt'])
    mass=number(label+' : masse (kg)',mass,p['min_mass_kg'],p['max_mass_kg'])
    hm=h*M_PER_FT
    a=fe.reconstruct_atmosphere(hm,v*MS_PER_KT,isa)
    if any(not finite(x) for x in a.values()):raise ValueError(label+' : atmosphère non valide.')
    for k in ('temperature_k','pressure_pa','density_kgm3'):_checked_positive(k,a[k])
    if not 0<float(a['mach'])<=p['aircraft_maximum_mach']:raise ValueError(f'{label} : Mach hors limite du modèle ({float(a["mach"]):.3f} ; maximum {p["aircraft_maximum_mach"]:.3f}).')
    if not 0<float(a['cas_kt'])<=p['aircraft_vmo_kt']:raise ValueError(f'{label} : vitesse CAS hors limite du modèle ({float(a["cas_kt"]):.1f} kt ; maximum {p["aircraft_vmo_kt"]:.1f} kt).')
    if abs(float(fe.effective_isa_deviation(hm,a['temperature_k']))-isa)>.1:raise ValueError(label+' : reconstruction ISA incohérente.')
    ac=p['aircraft_type']
    drag,thrust,fuel=models or (fe.Drag(ac),fe.Thrust(ac),fe.FuelFlow(ac))
    req=_checked_positive('Poussée requise',fe.scalar(drag.clean(mass=mass,tas=v,alt=h,vs=0,dT=isa)))
    avail=_checked_positive('Poussée disponible',fe.scalar(thrust.cruise(tas=v,alt=h,dT=isa)))
    ratio=req/avail
    if ratio>1:
        raise ValueError(f'{label} : poussée requise supérieure à la poussée modélisée disponible '
                         f'({100*ratio:.1f} % de la poussée disponible ; limite du modèle : 100 %). '
                         'La combinaison masse, altitude, vitesse et température est refusée. '
                         'Pour poursuivre l’étude, revenez aux hypothèses de référence puis testez un seul changement à la fois. '
                         'Aucun résultat de consommation n’est produit pour ce profil refusé.')
    duration=distance*1000/(v*MS_PER_KT)/60
    flow=_checked_positive('Débit de carburant',fe.scalar(fuel.enroute(mass=mass,tas=v,alt=h,vs=0,acc=0,dT=isa,limit=True)))
    amount=_checked_positive('Carburant',flow*duration*60)
    if amount>=mass:raise ValueError(label+' : consommation incompatible avec la masse supposée.')
    return dict(altitude_ft=h,tas_kt=v,duration_min=duration,fuel_kg=amount,
        mass_kg=mass,mach=float(a['mach']),cas_kt=float(a['cas_kt']),thrust_ratio=ratio,
        temperature_k=float(a['temperature_k']),pressure_pa=float(a['pressure_pa']))

def find_default(fe,p):
    """Probe exact native model. A successful point is a test, not a recommendation."""
    ac=p['aircraft_type'];models=fe.Drag(ac),fe.Thrust(ac),fe.FuelFlow(ac)
    # Candidate values generated from model cruise Mach and the reconstructed atmosphere.
    hs=list(dict.fromkeys([min(p['max_altitude_ft'],h) for h in (34000,36000,30000,38000,28000,25000,40000,42000)]))
    errors=[]
    for h in hs:
        atm=fe.reconstruct_atmosphere(h*M_PER_FT,400*MS_PER_KT,0)
        target=400/float(atm['mach'])*p['cruise_mach']
        vs=list(dict.fromkeys([round(target*f,1) for f in (1,.95,.9,1.03,.85)]+[450,420,380,340,300,270]))
        for v in vs:
            if not p['min_tas_kt']<=v<=p['max_tas_kt']:continue
            try:
                a=profile(fe,p,p['default_mass_kg'],h,v,0,100,'Profil de test',models)
                # Confirm the comparison path accepts at least one distinct variant.
                for dh,dv in ((500,5),(-500,-5),(500,0),(-500,0),(0,5),(0,-5),(100,1),(-100,-1)):
                    try:
                        b=profile(fe,p,p['default_mass_kg'],h+dh,v+dv,0,100,'Variante de test',models)
                        cmp=fe.compare_fuels(a['fuel_kg'],b['fuel_kg'],'HEFA_UCO',.25)
                        if not all(k in cmp['situations'] for k in ('REFERENCE','FLIGHT_ONLY','SAF_ONLY','FLIGHT_AND_SAF')):raise ValueError('Comparaison SAF incomplète')
                        if not all(finite(cmp['situations'][k][field]) for k in ('REFERENCE','FLIGHT_ONLY','SAF_ONLY','FLIGHT_AND_SAF') for field in ('fuel_kg','lifecycle_co2e_kg','fuel_cost_usd')):raise ValueError('Comparaison SAF non finie')
                        return dict(default_altitude_ft=h,default_tas_kt=v,default_altitude_delta_ft=dh,default_tas_delta_kt=dv)
                    except Exception as exc:errors.append(str(exc))
                errors.append('Pas de variante distincte acceptée pour ce point de test')
            except Exception as e:errors.append(str(e))
    raise ValueError('Aucune paire de profils de test acceptée dans le périmètre V7 : '+(errors[-1] if errors else 'limites incompatibles'))

def native_types(prop):
    # Explicitly exclude synonyms; older versions default to native only.
    try:types=prop.available_aircraft(use_synonym=False)
    except TypeError:types=prop.available_aircraft()
    return {code(t) for t in types if re.fullmatch(r'[A-Z0-9]{2,6}',code(t))}

def build_aircraft_catalog(fe,prop,archive_types):
    native=native_types(prop)
    result=[]
    for ac in sorted(native|{code(x) for x in archive_types if x}):
        row={'aircraft_type':ac,'aircraft_name':display_name(ac),'native':ac in native,
             'archive_present':ac in {code(x) for x in archive_types},'available':False}
        try:
            props=physical_properties(fe,prop,ac,native)
            row.update(props)
            row.update(find_default(fe,props))
            row['available']=True
            row['reason']='Deux profils distincts et comparaison SAF acceptés ; modèle natif, pas de synonymie.'
        except Exception as e:row['reason']=str(e)[:500] or type(e).__name__
        result.append(row)
    return result

# Fields are from the actual SO5-B B6.3 parquet export (881 D1 test intervals).
ARCHIVE_COLUMNS={'sample_id','flight_id','aircraft_type','altitude_mean_clean','altitude_std_clean',
    'level_fraction_vrate','vertical_rate_mean_clean','duration_min','groundspeed_mean_clean',
    'TAS_mean_clean','mach_mean_clean','wx_air_temperature_c','wx_air_density_kgm3',
    'wx_isa_temperature_deviation_k','so5_predicted_fuel_kg'}

def archive_catalog(fe,df,aircraft_rows):
    """SO5-A A1.2 screening + V7 physical check. Not a new validated SO5-A reference."""
    missing=ARCHIVE_COLUMNS-set(df.columns)
    if missing:raise ValueError('Colonnes historiques absentes : '+', '.join(sorted(missing)))
    if df['sample_id'].duplicated().any():raise ValueError('Identifiants historiques dupliqués.')
    available={r['aircraft_type']:r for r in aircraft_rows if r['available']}
    original_ids={r['sample_id'] for r in REFERENCES}
    counts=Counter();rejections=Counter();output=[];models={}
    for _,r in df.iterrows():
        ac=code(r['aircraft_type'])
        counts[ac]+=1
        try:
            sample=int(r['sample_id'])
            if not finite(r['sample_id']) or float(r['sample_id'])!=sample or not isinstance(r['flight_id'],str) or not r['flight_id'].strip():raise ValueError('identifiants historiques invalides')
            if sample in original_ids:continue
            if ac not in available:raise ValueError('modèle natif non disponible')
            p=available[ac]
            h=float(r['altitude_mean_clean'])/M_PER_FT
            std=float(r['altitude_std_clean'])/M_PER_FT
            level=float(r['level_fraction_vrate'])
            vs=float(r['vertical_rate_mean_clean'])*60/M_PER_FT
            duration=float(r['duration_min']);gs=float(r['groundspeed_mean_clean'])
            temp=float(r['wx_air_temperature_c'])+273.15
            density=float(r['wx_air_density_kgm3']);isa=float(r['wx_isa_temperature_deviation_k'])
            d1=float(r['so5_predicted_fuel_kg'])
            if not all(finite(x) for x in (h,std,level,vs,duration,gs,temp,density,isa,d1)):raise ValueError('données physiques manquantes')
            if not (h>=25000 and 0<=std<=500 and .85<=level<=1 and abs(vs)<=300):raise ValueError('critères A1.2 de croisière non satisfaits')
            if not (4.5<=duration<=60 and gs>0 and temp>0 and density>0 and d1>0):raise ValueError('durée, vitesse sol ou météo insuffisante')
            tas=r['TAS_mean_clean']
            if finite(tas) and float(tas)>0:v=float(tas)/MS_PER_KT;tas_source='TAS observée'
            elif finite(r['mach_mean_clean']) and float(r['mach_mean_clean'])>0:v=float(r['mach_mean_clean'])*math.sqrt(1.4*287.05*temp)/MS_PER_KT;tas_source='TAS dérivée de Mach et température'
            else:raise ValueError('TAS indisponible')
            distance=gs*duration*60/1000
            if not (250<=v<=550 and ARCHIVE_DISTANCE[0]<=distance<=ARCHIVE_DISTANCE[1] and ISA[0]<=isa<=ISA[1]):raise ValueError('hors plages de l’extension V7')
            if ac not in models:models[ac]=fe.Drag(ac),fe.Thrust(ac),fe.FuelFlow(ac)
            try:initial=profile(fe,p,p['default_mass_kg'],h,v,isa,distance,'Référence',models[ac])
            except Exception as exc:raise ValueError('contrôle physique OpenAP non satisfait') from exc
            humidity=r.get('wx_specific_humidity_gkg')
            q=float(humidity) if finite(humidity) and 0<=float(humidity)<=5 else None
            output.append(dict(baseline_id='ARCH_'+str(sample),sample_id=sample,flight_id=str(r['flight_id']),
                aircraft_type=ac,aircraft_name=p['aircraft_name'],altitude_ft=h,tas_kt=v,tas_source=tas_source,
                duration_min=duration,modeled_duration_min=initial['duration_min'],distance_km=distance,
                medium_mass_kg=p['default_mass_kg'],mass_options_kg=p['mass_options_kg'],
                isa_k=isa,humidity_gkg=q,origin='archive_experimental'))
        except (ValueError,TypeError,OverflowError) as e:rejections[str(e)]+=1
    return sorted(output,key=lambda r:(r['aircraft_type'],r['sample_id'])),dict(counts),dict(rejections)


def evaluate_pcr_detailed(fe,initial,modified,humidity_gkg):
    if humidity_gkg is None or humidity_gkg=='':return {}
    q=number('Humidité spécifique (g/kg)',humidity_gkg,0,5)/1000
    try:
        values=fe.evaluate_contrail_conditions(
            [initial['temperature_k'],modified['temperature_k']],
            [q,q],[initial['pressure_pa'],modified['pressure_pa']],
            fe.ENGINE_EFFICIENCY)
    except Exception as e:
        raise ValueError("Le module PCR n’a pas pu calculer les conditions atmosphériques. Vérifiez le moteur SO5-A ; retirez l’humidité pour calculer uniquement carburant et CO₂e.") from e
    def read(row):
        invalid=dict(valid=False,pcr=None,sac=None,issr=None,rhi_pct=None)
        if row['weather_screen_passed'] != True:
            # SO5-A returns raw RH over water even for rejected states; only use
            # the installed evaluator's own threshold, never a hardcoded guess.
            raw_rhw=row.get('rhw_pct')
            raw_rhi=row.get('rhi_pct')
            limit=getattr(fe,'RH_WATER_MAX',None)
            if finite(raw_rhw) and finite(limit) and float(limit)>0 and float(raw_rhw)>100*float(limit):
                reason=f'Humidité relative sur eau calculée ({float(raw_rhw):.1f} %) au-dessus du seuil du filtre SO5-A ({100*float(limit):.1f} %).'
            elif raw_rhw is not None and (not finite(raw_rhw) or float(raw_rhw)<0):
                reason='Humidité relative sur eau non finie ou négative.'
            elif raw_rhi is not None and not finite(raw_rhi):
                reason='Humidité relative sur glace non finie.'
            else:
                reason='État atmosphérique rejeté par le filtre SO5-A ; le motif élémentaire n’est pas disponible dans la sortie du moteur.'
            return dict(invalid,status='weather_rejected',reason=reason)
        flags={k:float(row[k]) for k in ('pcr','sac','issr')}
        rhi=float(row['rhi_pct'])
        if not all(v in (0,1) for v in flags.values()) or not math.isfinite(rhi) or rhi<0:
            return dict(invalid,status='invalid_output',reason='Indicateurs SAC/ISSR/PCR ou humidité relative non valides.')
        if flags['pcr'] != (flags['sac'] and flags['issr']):
            raise ValueError('Résultat PCR incohérent avec les critères SAC et ISSR.')
        return {'valid':True,**{k:int(v) for k,v in flags.items()},'rhi_pct':rhi,'status':'evaluated','reason':'État atmosphérique accepté.'}
    a,b=read(values.iloc[0]),read(values.iloc[1])
    both=a['valid'] and b['valid']
    return {'humidity_gkg':q*1000,'reference':a,'scenario':b,
        'reference_pcr':a['pcr'],'scenario_pcr':b['pcr'],
        'pcr_change':b['pcr']-a['pcr'] if both else None,'engine_efficiency':float(fe.ENGINE_EFFICIENCY),
        'source':'Hypothèse de vapeur d’eau constante ; SO5-A / pycontrails','both_evaluated':both}

def individual_effects(fe,props,initial,mod,isa,isa2,distance,models):
    """One change relative to baseline at a time, at fixed distance, Jet A-1.
    Not a decomposition of combined effects nor a recommendation."""
    base=[initial['mass_kg'],initial['altitude_ft'],initial['tas_kt'],isa]
    variant=[mod['mass_kg'],mod['altitude_ft'],mod['tas_kt'],isa2]
    labels=['Masse supposée','Altitude','Vitesse vraie','Écart ISA']
    base_fuel=initial['fuel_kg']
    out=[]
    for i,name in enumerate(labels):
        if math.isclose(base[i],variant[i],rel_tol=0,abs_tol=1e-9):
            out.append(dict(label=name,status='unchanged',fuel_kg=base_fuel,delta_kg=0.,delta_pct=0.))
            continue
        args=base[:];args[i]=variant[i]
        try:
            p=profile(fe,props,*args,distance,'Hypothèse isolée — '+name,models)
            amount=p['fuel_kg']
            out.append(dict(label=name,status='estimated',fuel_kg=amount,delta_kg=amount-base_fuel,
                            delta_pct=(amount-base_fuel)/base_fuel*100))
        except ValueError as e:
            out.append(dict(label=name,status='rejected',reason=str(e)))
        except Exception:
            out.append(dict(label=name,status='rejected',reason='Échec de calcul du moteur pour cette combinaison isolée ; aucun résultat estimé.'))
    return out

def simulate_extended(fe,req,props,ref=None):
    """Personalized or experimental historical reconstruction with exact same distance."""
    ac=props['aircraft_type']
    if not props.get('available',False):raise ValueError('Modèle natif indisponible.')
    if req.get('aircraft_type') not in (None,ac):raise ValueError('Le type demandé ne correspond pas au modèle sélectionné.')
    if ref and ref['aircraft_type']!=ac:raise ValueError('Référence et appareil incompatibles.')
    def get(k,label,bounds):return number(label,req.get(k),*bounds)
    dh=get('altitude_delta_ft','Variation altitude (ft)',(-2000,2000))
    dv=get('tas_delta_kt','Variation vitesse (kt)',(-20,20))
    frac=get('saf_fraction','Fraction SAF',(0,.5))
    path=req.get('pathway')
    fuel_table=getattr(fe,'FUELS',None)
    if path not in FUEL_NAMES or (fuel_table is not None and path not in fuel_table.index):raise ValueError('Filière de carburant inconnue.')
    if path=='JET_A1' and frac!=0:raise ValueError('Jet A-1 seul exige 0 % SAF.')
    if ref:
        distance=ref['distance_km'];h=ref['altitude_ft'];v=ref['tas_kt'];isa=ref['isa_k']
        mass0=ref['medium_mass_kg']; mass1=ref['mass_options_kg'].get(req.get('mass_scenario','MEDIUM'))
        if mass1 is None:raise ValueError('Hypothèse de masse inconnue.')
        isa_delta=get('isa_delta_k','Variation ISA (K)',(-5,5));isa2=number('Écart ISA modifié',isa+isa_delta,*ISA)
        humidity=ref['humidity_gkg']
    else:
        distance=get('distance_km','Distance (km)',DISTANCE);h=get('altitude_ft','Altitude (ft)',(props['min_altitude_ft'],props['max_altitude_ft']))
        v=get('tas_kt','Vitesse vraie (kt)',TAS);isa=get('isa_k','Écart ISA (K)',(-5,5));isa2=isa;isa_delta=0
        mass0=mass1=number('Masse supposée (kg)',req.get('mass_kg'),props['min_mass_kg'],props['max_mass_kg'])
        humidity=req.get('humidity_gkg')
    models=fe.Drag(ac),fe.Thrust(ac),fe.FuelFlow(ac)
    initial=profile(fe,props,mass0,h,v,isa,distance,'Référence',models)
    mod=profile(fe,props,mass1,h+dh,v+dv,isa2,distance,'Variante',models)
    f0,f1=initial['fuel_kg'],mod['fuel_kg']
    comparison=fe.compare_fuels(f0,f1,path,frac)
    pcr_error=None
    try:screen=evaluate_pcr_detailed(fe,initial,mod,humidity)
    except ValueError as exc:
        if not ref:raise
        screen={};pcr_error=str(exc)
    effects=individual_effects(fe,props,initial,mod,isa,isa2,distance,models) if req.get('individual_effects') is True else None
    return dict(individual_effects=effects,success=True,simulation_method='OPENAP_ARCHIVE_EXPERIMENTAL' if ref else 'OPENAP_CUSTOM_EXPERIMENTAL',
       baseline_id=ref['baseline_id'] if ref else None,aircraft_type=ac,aircraft_name=props['aircraft_name'],
       assumed_mass_kg=mass1,reference_mass_kg=mass0,mass_scenario=req.get('mass_scenario','PERSONNALISÉE'),
       reference_profile=initial,scenario_profile=mod,altitude_delta_ft=dh,tas_delta_kt=dv,isa_k=isa,
       isa_delta_k=isa_delta,altitude_ft=mod['altitude_ft'],tas_kt=mod['tas_kt'],distance_km=distance,duration_min=mod['duration_min'],
       reference_fuel_kg=f0,scenario_fuel_kg=f1,fuel_savings_pct=100*(f0-f1)/f0,fuel_comparison=comparison,
       conventional_fuel_contrail_screen=screen,pcr_evaluated=screen.get('both_evaluated',False),
       archive_reference=ref,pcr_error=pcr_error,openap_version=props.get('openap_version'),properties_source=props['source'],actual_weather_verified=False,
       operational_feasibility_verified=False,d1_ood_evaluated=False)
