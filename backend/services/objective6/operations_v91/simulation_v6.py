"""V6: a separate experimental cruise-only extension. No private data leaves the PC."""
import math

# Rounded presentation metadata from notebook SO5-A A1.2, rows
# retained as the eight PHYSICAL_REFERENCE scenarios in A10.1.
NAMES = {'A319':'Airbus A319','A320':'Airbus A320','A20N':'Airbus A320neo','A332':'Airbus A330-200'}
REFERENCE_ROWS = [
    ('BASE_0001','A20N',108037,'prc794210738',34000.223,461.500,9.999,141.503,61650),
    ('BASE_0002','A20N',113918,'prc796020911',33980.681,448.500,5.053,63.013,61650),
    ('BASE_0003','A20N',117129,'prc797064993',34016.954,461.500,4.976,71.378,61650),
    ('BASE_0004','A319',108693,'prc794427692',36991.385,453.000,4.999,69.528,58150),
    ('BASE_0005','A320',108246,'prc794253608',34006.064,458.000,5.094,75.118,60300),
    ('BASE_0006','A320',109874,'prc794980133',39012.685,461.500,18.864,263.483,60300),
    ('BASE_0007','A320',122757,'prc798907901',31999.970,464.500,16.109,217.998,60300),
    ('BASE_0008','A332',114726,'prc796319688',39000.150,479.520,5.002,73.209,175100),
]
FIELDS = ('baseline_id','aircraft_type','sample_id','flight_id','altitude_ft','tas_kt','duration_min','distance_km','medium_mass_kg')
REFERENCES = [dict(zip(FIELDS,row),aircraft_name=NAMES[row[1]]) for row in REFERENCE_ROWS]
# Model study mass inputs from SO5-A A2 (not measured aircraft mass).
MASS_ASSUMPTIONS = {
    'A20N':{'LIGHT':52975,'MEDIUM':61650,'HEAVY':70325},
    'A319':{'LIGHT':49475,'MEDIUM':58150,'HEAVY':66825},
    'A320':{'LIGHT':51450,'MEDIUM':60300,'HEAVY':69150},
    'A332':{'LIGHT':147650,'MEDIUM':175100,'HEAVY':202550},
}
for reference in REFERENCES:reference['mass_options_kg']=MASS_ASSUMPTIONS[reference['aircraft_type']]

FUEL_NAMES = {'JET_A1':'Jet A-1 conventionnel','HEFA_UCO':'HEFA – huiles usagées',
 'HEFA_TALLOW':'HEFA – graisses animales','FT_AGRICULTURAL':'FT – résidus agricoles',
 'FT_FORESTRY':'FT – résidus forestiers','FT_MSW_NBC_16':'FT – déchets municipaux',
 'ESAF_DAC_SOLAR':'e-SAF – solaire','ESAF_DAC_WIND':'e-SAF – éolien'}

def fuel_name(code):return FUEL_NAMES.get(code,str(code))

def evaluate_custom_pcr(fe,initial,modified,humidity_gkg):
    """Use the original SO5-A evaluator, not a threshold approximation."""
    if humidity_gkg is None or humidity_gkg=='':return {}
    q=number('Humidité spécifique (g/kg)',humidity_gkg,0,5)/1000
    try:
        values=fe.evaluate_contrail_conditions(
            [initial['temperature_k'],modified['temperature_k']],
            [q,q],[initial['pressure_pa'],modified['pressure_pa']],
            fe.ENGINE_EFFICIENCY)
    except Exception as e:
        raise ValueError("Le module PCR n’a pas pu calculer les conditions atmosphériques. Vérifiez le moteur SO5-A ; retirez l’humidité pour calculer uniquement carburant et CO₂e.") from e
    def read_row(row):
        # A rejected atmospheric state is NOT a negative PCR.
        if row['weather_screen_passed'] != True:return {'valid':False,'pcr':None,'sac':None,'issr':None,'rhi_pct':None}
        flags={k:float(row[k]) for k in ('pcr','sac','issr')}
        rhi=float(row['rhi_pct'])
        if not all(v in (0,1) for v in flags.values()) or not math.isfinite(rhi) or rhi<0:
            return {'valid':False,'pcr':None,'sac':None,'issr':None,'rhi_pct':None}
        if flags['pcr'] != (flags['sac'] and flags['issr']):
            raise ValueError('Résultat PCR incohérent avec les critères SAC et ISSR.')
        return {'valid':True,**{k:int(v) for k,v in flags.items()},'rhi_pct':rhi}
    a,b=read_row(values.iloc[0]),read_row(values.iloc[1])
    both=a['valid'] and b['valid']
    return {'humidity_gkg':q*1000,'reference':a,'scenario':b,'reference_pcr':a['pcr'],
        'scenario_pcr':b['pcr'],'pcr_change':b['pcr']-a['pcr'] if both else None,
        'engine_efficiency':float(fe.ENGINE_EFFICIENCY),'source':'Hypothèse de vapeur d’eau constante ; SO5-A / pycontrails',
        'both_evaluated':both}

BOUNDS = {'distance_km':(50,270), 'altitude_ft':(30000,41000), 'tas_kt':(420,500),
          'isa_k':(-5,5), 'altitude_delta_ft':(-2000,2000),'tas_delta_kt':(-20,20),'saf_fraction':(0,.5)}

def number(label,value,lower,upper):
    if isinstance(value,bool):raise ValueError(f'{label} : valeur numérique requise.')
    try:v=float(value)
    except (TypeError,ValueError):raise ValueError(f'{label} : valeur numérique requise.') from None
    if not math.isfinite(v) or not lower <= v <= upper:
        raise ValueError(f'{label} : valeur attendue entre {lower:g} et {upper:g}.')
    return v

def _checked_positive(label,v):
    v=float(v)
    if not math.isfinite(v) or v<=0:raise ValueError(f'{label} : résultat non physique du moteur.')
    return v

def _properties(fe,aircraft):
    # Read only aircraft-level model constants, not the historical state.
    # They must agree across all reference rows of that aircraft.
    rows=fe.REFERENCES.loc[fe.REFERENCES['aircraft_type'].eq(aircraft)]
    if rows.empty:raise ValueError('Appareil non disponible dans le moteur SO5-A installé.')
    props={}
    for key in ('aircraft_ceiling_m','aircraft_maximum_mach','aircraft_vmo_kt','aircraft_oew_kg','aircraft_mtow_kg'):
        values={_checked_positive(key,v) for v in rows[key]}
        if len(values)!=1:raise ValueError('Les propriétés de cet appareil ne sont pas cohérentes dans le moteur.')
        props[key]=values.pop()
    # Restrict the experiment to the mass range previously explored in SO5-A.
    masses=fe.MASS_OPTIONS.loc[fe.MASS_OPTIONS['baseline_id'].isin(rows.index),'scenario_mass_kg']
    if masses.empty:raise ValueError('Hypothèses de masse indisponibles.')
    mass_values=[_checked_positive('Masse',v) for v in masses]
    props['lower_mass_kg']=max(props['aircraft_oew_kg'],min(mass_values))
    props['upper_mass_kg']=min(props['aircraft_mtow_kg'],max(mass_values))
    if props['lower_mass_kg']>props['upper_mass_kg']:raise ValueError('Bornes de masse incohérentes.')
    return props

def custom_limits(fe,aircraft):
    if aircraft not in NAMES:raise ValueError('Type d’appareil non supporté.')
    p=_properties(fe,aircraft)
    return {'min_mass_kg':p['lower_mass_kg'],'max_mass_kg':p['upper_mass_kg'],
            'max_altitude_ft':min(41000,p['aircraft_ceiling_m']/0.3048)}

def simulate_personalized(fe,p):
    """Two original, user-defined cruise profiles; calm air, steady mass.
    No historical weather is used. PCR is optional, using an explicit humidity assumption.
    The bounds below are deliberately conservative UI study bounds, not a
    validated operational envelope or a certificate of feasibility.
    """
    aircraft=p.get('aircraft_type')
    if aircraft not in NAMES:raise ValueError('Choisissez un type d’appareil supporté.')
    def b(name,label):return number(label,p.get(name),*BOUNDS[name])
    dist=b('distance_km','Distance (km)')
    alt=b('altitude_ft','Altitude de référence (ft)')
    speed=b('tas_kt','Vitesse vraie de référence (kt)')
    isa=b('isa_k','Écart ISA (K)')
    dh=b('altitude_delta_ft','Variation d’altitude (ft)')
    dv=b('tas_delta_kt','Variation de vitesse (kt)')
    fraction=b('saf_fraction','Part SAF (fraction)')
    humidity=p.get('humidity_gkg')
    pathway=p.get('pathway')
    # Use the existing SO5-A fuel comparison catalog/validation, not invented factors.
    if pathway not in fe.FUELS.index:raise ValueError('Filière de carburant inconnue.')
    if pathway=='JET_A1' and fraction!=0:raise ValueError('Jet A-1 seul : la part SAF doit être de 0 %.')
    props=_properties(fe,aircraft)
    mass=number('Masse supposée (kg)',p.get('mass_kg'),props['lower_mass_kg'],props['upper_mass_kg'])
    def profile(label,h,v):
        h=number(label+' : altitude (ft)',h,*BOUNDS['altitude_ft'])
        v=number(label+' : vitesse (kt)',v,*BOUNDS['tas_kt'])
        hm=h*.3048
        if hm>props['aircraft_ceiling_m']:raise ValueError(label+' : plafond du modèle dépassé. Diminuez l’altitude demandée dans cette étude.')
        a=fe.reconstruct_atmosphere(hm,v*fe.MS_PER_KT,isa)
        if any(not math.isfinite(float(x)) for x in a.values()):
            raise ValueError(label+' : atmosphère non valide.')
        for k in ('temperature_k','pressure_pa','density_kgm3'):_checked_positive(k,a[k])
        if not 0<float(a['mach'])<=props['aircraft_maximum_mach']:
            raise ValueError(label+' : limite de Mach du modèle dépassée. Réduisez la vitesse de cette hypothèse.')
        if not 0<float(a['cas_kt'])<=props['aircraft_vmo_kt']:
            raise ValueError(label+' : limite de vitesse CAS du modèle dépassée. Réduisez la vitesse de cette hypothèse.')
        if abs(float(fe.effective_isa_deviation(hm,a['temperature_k']))-isa)>.1:
            raise ValueError(label+' : reconstruction ISA incohérente.')
        req=_checked_positive('Poussée requise',fe.scalar(fe.Drag(aircraft).clean(mass=mass,tas=v,alt=h,vs=0,dT=isa)))
        avail=_checked_positive('Poussée disponible',fe.scalar(fe.Thrust(aircraft).cruise(tas=v,alt=h,dT=isa)))
        ratio=req/avail
        if ratio>1:raise ValueError(label+' : poussée requise supérieure à la poussée modélisée disponible. Essayez une autre combinaison de masse, vitesse et altitude dans les bornes de l’étude.')
        # Groundspeed = TAS under the explicit no-wind assumption.
        duration=dist*1000/(v*fe.MS_PER_KT)/60
        flow=_checked_positive('Débit de carburant',fe.scalar(fe.FuelFlow(aircraft).enroute(mass=mass,tas=v,alt=h,vs=0,acc=0,dT=isa,limit=True)))
        fuel=_checked_positive('Carburant',flow*duration*60)
        if fuel>=mass:raise ValueError(label+' : consommation incompatible avec la masse supposée.')
        return dict(altitude_ft=h,tas_kt=v,duration_min=duration,fuel_kg=fuel,mach=float(a['mach']),thrust_ratio=ratio,temperature_k=float(a['temperature_k']),pressure_pa=float(a['pressure_pa']))
    initial=profile('Profil de référence personnalisé',alt,speed)
    modified=profile('Profil modifié',alt+dh,speed+dv)
    f0,f1=initial['fuel_kg'],modified['fuel_kg']
    comparison=fe.compare_fuels(f0,f1,pathway,fraction)
    screen=evaluate_custom_pcr(fe,initial,modified,humidity)
    return {'success':True,'simulation_method':'OPENAP_CUSTOM_EXPERIMENTAL','baseline_id':None,
        'aircraft_type':aircraft,'assumed_mass_kg':mass,'mass_scenario':'PERSONNALISÉE',
        'reference_profile':initial,'scenario_profile':modified,'altitude_delta_ft':dh,'tas_delta_kt':dv,
        'isa_k':isa,'altitude_ft':modified['altitude_ft'],'tas_kt':modified['tas_kt'],
        'distance_km':dist,'duration_min':modified['duration_min'],
        'reference_fuel_kg':f0,'scenario_fuel_kg':f1,'fuel_savings_pct':100*(f0-f1)/f0,
        'fuel_comparison':comparison,'conventional_fuel_contrail_screen':screen,'pcr_evaluated':screen.get('both_evaluated',False),
        'actual_weather_verified':False,'operational_feasibility_verified':False,'d1_ood_evaluated':False}
