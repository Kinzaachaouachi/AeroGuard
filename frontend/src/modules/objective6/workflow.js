// Presentation and request mapping only. The local V9.1 server owns all scientific calculations.
export const CASE_LABELS=['Reference','Modified profile (Jet A-1)','SAF only','Profile + SAF'];
export const PATHWAYS=[
 ['HEFA_UCO','HEFA – used cooking oil'],['JET_A1','Conventional Jet A-1'],
 ['HEFA_TALLOW','HEFA – animal fats'],['FT_AGRICULTURAL','FT – agricultural residues'],
 ['FT_FORESTRY','FT – forestry residues'],['FT_MSW_NBC_16','FT – municipal waste'],
 ['ESAF_DAC_SOLAR','e-SAF – solar'],['ESAF_DAC_WIND','e-SAF – wind']
];
const DICT={
 'Référence':'Reference','Profil modifié (Jet A-1)':'Modified profile (Jet A-1)','SAF seul':'SAF only','Profil + SAF':'Profile + SAF',
 'Carburant':'Fuel','CO₂e cycle de vie':'Life-cycle CO₂e','Coût carburant':'Fuel cost','Compromis non dominés':'Non-dominated cases',
 'Appareil':'Aircraft','Origine':'Origin','Distance commune':'Common distance','Altitude initiale / modifiée':'Reference / modified altitude',
 'Vitesse vraie initiale / modifiée':'Reference / modified TAS','Masse supposée initiale / modifiée':'Reference / modified assumed mass',
 'Durée initiale / modifiée':'Reference / modified duration','Mélange du profil modifié':'Modified profile fuel blend',
 'Écart ISA initial / modifié':'Reference / modified ISA deviation','Hypothèse de vent':'Wind assumption','Humidité spécifique':'Specific humidity',
 'Propriétés / masse':'Properties / mass','Version OpenAP':'OpenAP version','Mach initial / modifié':'Reference / modified Mach',
 'Ratio de poussée (référence / variante)':'Thrust ratio (reference / variant)','Segment / vol d’origine':'Source segment / flight',
 'Durée historique observée':'Observed historical duration','Source de la TAS':'TAS source','Variation de température ISA':'ISA temperature change',
 'Conditions PCR (traînées persistantes)':'Potential persistent contrail conditions (PCR)','Formation initiale (SAC)':'Initial formation (SAC)',
 'Sursaturation par rapport à la glace (ISSR)':'Ice supersaturation (ISSR)','Humidité relative sur glace':'Relative humidity over ice',
 'Favorables':'Favourable','Non favorables':'Not favourable','Non évaluées':'Not assessed','Non évalué':'Not assessed','Non évaluée':'Not assessed',
 'Oui':'Yes','Non':'No','Masse supposée':'Assumed mass','Altitude':'Altitude','Vitesse vraie':'True airspeed','Écart ISA':'ISA deviation',
 'Calculé':'Calculated','Inchangé':'Unchanged','Légère':'Light','Moyenne':'Medium','Élevée':'Heavy',
 'Calcul en direct':'Live calculation','Calcul expérimental en direct':'Live experimental calculation','Résultat enregistré':'Recorded result',
 'Nul pour les deux profils':'Zero for both profiles','Non renseignée':'Not provided','Profil hypothétique sans référence historique':'Hypothetical profile without historical reference',
 'TAS dérivée de Mach et température':'TAS derived from Mach and temperature','Non disponible dans ce résultat SO5-A':'Not available in this SO5-A result',
 'Jet A-1 conventionnel':'Conventional Jet A-1','HEFA – huiles usagées':'HEFA – used cooking oil','HEFA – graisses animales':'HEFA – animal fats',
 'FT – résidus agricoles':'FT – agricultural residues','FT – résidus forestiers':'FT – forestry residues','FT – déchets municipaux':'FT – municipal waste',
 'e-SAF – solaire':'e-SAF – solar','e-SAF – éolien':'e-SAF – wind'
};
export function english(value){
 if (value==null) return '—';
 const s=String(value);
 if (DICT[s]) return DICT[s];
 const group=s.split(' / ');
 if(group.length>1&&group.every(v=>DICT[v])) return group.map(v=>DICT[v]).join(' / ');
 return s.replace(/^Reconstruction B6\.3/,'B6.3 reconstruction').replace(/^Segment SO5-A/,'SO5-A segment')
  .replace(/^OpenAP natif/,'Native OpenAP').replace('hypothèses de masse A2 extrapolées','extrapolated A2 mass assumptions')
  .replace('Jet A-1 conventionnel','Conventional Jet A-1').replace('HEFA – huiles usagées','HEFA – used cooking oil')
  .replace('HEFA – graisses animales','HEFA – animal fats').replace('FT – résidus agricoles','FT – agricultural residues')
  .replace('FT – résidus forestiers','FT – forestry residues').replace('FT – déchets municipaux','FT – municipal waste')
  .replace('e-SAF – solaire','e-SAF – solar').replace('e-SAF – éolien','e-SAF – wind');
}
export const originOf=r=>r?.origin||'original_so5a';
export function filterReferences(refs,aircraft,origin,query=''){
 const q=query.toLowerCase().trim();
 return refs.filter(r=>r.aircraft_type===aircraft&&(!origin||originOf(r)===origin)&&
  (!q||[r.baseline_id,r.sample_id,r.flight_id,r.altitude_ft,r.duration_min,r.distance_km].join(' ').toLowerCase().includes(q)));
}
export const fmt=(v,d=2)=>v===null||v===undefined||!Number.isFinite(Number(v))?'—':Number(v).toLocaleString('en-US',{maximumFractionDigits:d,minimumFractionDigits:d});
export const signed=(v,d=2)=>v===null||v===undefined||!Number.isFinite(Number(v))?'—':(Number(v)>0?'+':'')+fmt(v,d);
export const pct=(v,base)=>base!==0?(v-base)*100/base:null;
export const firstForm=()=>({mass_scenario:'MEDIUM',isa_delta_k:0,altitude_delta_ft:0,tas_delta_kt:0,pathway:'JET_A1',saf_pct:0,individual_effects:true,sweep_axis:'',sweep_step:100,live:true});
export function customForm(model){
 return {...firstForm(),individual_effects:false,aircraft_type:model.aircraft_type,distance_km:100,mass_kg:model.default_mass_kg,
 altitude_ft:model.default_altitude_ft,tas_kt:model.default_tas_kt,isa_k:0,humidity_gkg:'',
 altitude_delta_ft:model.default_altitude_delta_ft,tas_delta_kt:model.default_tas_delta_kt};
}
// Validate only the bounds explicitly advertised by the catalogue.
export function validateCustomProfile(form, model){
 if(!model||model.aircraft_type!==form.aircraft_type)throw new Error('Select a verified aircraft model first.');
 const val=k=>{const v=form[k];if(v===''||v==null||!Number.isFinite(Number(v)))throw new Error('Enter a valid number for '+k.replaceAll('_',' ')+'.');return Number(v)};
 const range=(label,n,lo,hi)=>{if(Number.isFinite(lo)&&Number.isFinite(hi)&&(n<lo||n>hi))throw new Error(label+' must be between '+lo+' and '+hi+' for this model (entered '+n.toFixed(2)+').')};
 const h=val('altitude_ft'),v=val('tas_kt'),dh=val('altitude_delta_ft'),dv=val('tas_delta_kt');
 range('Reference altitude (ft)',h,model.min_altitude_ft,model.max_altitude_ft);
 range('Modified altitude (ft)',h+dh,model.min_altitude_ft,model.max_altitude_ft);
 range('Reference TAS (kt)',v,model.min_tas_kt,model.max_tas_kt);
 range('Modified TAS (kt)',v+dv,model.min_tas_kt,model.max_tas_kt);
}
export function createHumidityRequest(form,model){
 validateCustomProfile(form,model);
 const q=form.humidity_gkg;
 if(q!==''&&q!=null&&(!Number.isFinite(Number(q))||Number(q)<0||Number(q)>5))throw new Error('Specific humidity must be between 0 and 5 g/kg, or left blank.');
 if(form.isa_k===''||form.isa_k==null||!Number.isFinite(Number(form.isa_k))||Math.abs(Number(form.isa_k))>5)throw new Error('ISA deviation must be between -5 and +5 K.');
 return {live:true,aircraft_type:form.aircraft_type,altitude_ft:Number(form.altitude_ft),tas_kt:Number(form.tas_kt),isa_k:Number(form.isa_k),altitude_delta_ft:Number(form.altitude_delta_ft),tas_delta_kt:Number(form.tas_delta_kt),humidity_gkg:q===''||q==null?'':Number(q)};
}

export function createSimulationRequest(mode,form,reference){
 const num=k=>{if(form[k]===''||form[k]==null||!Number.isFinite(Number(form[k])))throw new Error('Enter a valid number for '+k.replaceAll('_',' ')+'.');return Number(form[k]);};
 const common={live:!!form.live,altitude_delta_ft:num('altitude_delta_ft'),tas_delta_kt:num('tas_delta_kt'),
   pathway:form.pathway,saf_fraction:form.pathway==='JET_A1'?0:num('saf_pct')/100,individual_effects:!!form.individual_effects};
 let action,p;
 if(mode==='custom'){
  action='simulation_custom';p={...common,live:true,aircraft_type:form.aircraft_type,distance_km:num('distance_km'),
   mass_kg:num('mass_kg'),altitude_ft:num('altitude_ft'),tas_kt:num('tas_kt'),isa_k:num('isa_k'),
   humidity_gkg:form.humidity_gkg===''||form.humidity_gkg==null?'':num('humidity_gkg')};
 }else{
  if(!reference)throw new Error('Select a historical segment.');
  action=originOf(reference)==='archive_experimental'?'simulation_archive':'simulation';
  p={...common,live:action==='simulation_archive'||common.live,baseline_id:reference.baseline_id,
    mass_scenario:form.mass_scenario,isa_delta_k:num('isa_delta_k')};
 }
 if(!p.live)p.individual_effects=false;
 if(p.live&&form.sweep_axis){
  if(mode==='custom'&&!['altitude','speed'].includes(form.sweep_axis)) throw new Error('Mass and ISA are fixed in custom mode.');
  p.sweep_axis=form.sweep_axis;if(form.sweep_axis!=='mass')p.sweep_step=num('sweep_step');
 }
 return {action,...p};
}
export function readCases(result){
 const cases=result?.simulation_analysis?.canonical_cases;
 if(!Array.isArray(cases)||cases.length!==4)throw new Error('The engine did not return the four scientific cases.');
 for(const row of cases) for(const key of ['fuel_kg','lifecycle_co2e_kg','fuel_cost_usd'])
  if(!Number.isFinite(row[key])||row[key]<0)throw new Error('The engine returned an invalid metric.');
 return cases.map((row,i)=>({...row,label:CASE_LABELS[i]}));
}
export function reportPath(kind,token){
 if(!['pdf','csv'].includes(kind)||!/^[a-f0-9]{32}$/.test(token)) throw new Error('Invalid report reference.');
 return '/objective6/reports/'+kind+'/'+token;
}
