// English UI metadata and deterministic mappings. Scientific outputs still come from V9.1.
export const WORKFLOWS=[
 {id:'flights',title:'Flight Analysis',description:'Explore historical flights and aircraft-level environmental estimates.'},
 {id:'fuel',title:'Fuel Consumption & Reliability',description:'Estimate fuel consumption for historical intervals and review calibrated uncertainty.'},
 {id:'simulation',title:'Scenario Simulator',description:'Compare historical or custom cruise profiles, fuel blends and sensitivity.'},
 {id:'climate',title:'Climate Impact',description:'Review emissions, atmospheric conditions and a Jet A-1 combustion calculator.'},
 {id:'saf',title:'Sustainable Aviation Fuels',description:'Explore SAF allocation under budget and resource assumptions.'},
 {id:'copilot',title:'Climate Copilot',description:'Consult the scientific assistant and review its cited evidence.'},
 {id:'reports',title:'Report Centre',description:'Review session reports and previously saved simulations.'}
];
export const LABELS={
 'Estimation de consommation':'Fuel consumption estimate','Bilan de combustion Jet A-1':'Jet A-1 combustion estimate',
 'Plan de carburants durables':'Sustainable fuel allocation plan','Synthèse de l’assistant AeroGuard':'Climate Copilot response',
 'Exemple de consultation scientifique':'Recorded scientific example','Carburant estimé':'Estimated fuel','CO₂ de combustion':'Combustion CO₂','Durée du segment':'Segment duration',
 'Absolue':'Absolute','Normalisée':'Normalized','Méthode de calibration':'Calibration method','Borne basse (kg)':'Lower bound (kg)','Borne haute (kg)':'Upper bound (kg)',
 'Référence technique':'Technical reference','Durée':'Duration','Niveau nominal':'Nominal level','CO₂e évité':'Avoided CO₂e','Part de SAF':'SAF share','Carburant étudié':'Fuel demand',
 'Surcoût':'Additional cost','Réduction du cycle de vie':'Life-cycle reduction','CO₂e restant':'Remaining CO₂e','Filière':'Pathway','Quantité (t)':'Quantity (t)',
 'Demande':'Demand','Budget additionnel':'Additional budget','Calcul local':'Local calculation','Réponse en direct':'Live response',
 'Calcul du CO₂ de combustion (Jet A-1)':'Combustion CO₂ calculation (Jet A-1)','Non disponible':'Not available'
};
export function label(s){return LABELS[s]??s;}
export function safeWebLink(value){try{const u=new URL(value);return ['https:','http:'].includes(u.protocol)?u.href:null}catch{return null}}
export function addReport(items,entry){if(!entry||!/^[0-9a-f]{32}$/.test(entry.report_id||''))return items;return [entry,...items.filter(x=>x.report_id!==entry.report_id)].slice(0,200)}
export function numeric(v){return v!==null&&v!==undefined&&v!==''&&Number.isFinite(Number(v))?Number(v):null}
export function tonnes(v){const n=numeric(v);return n===null?null:n/1000}
export function topAircraft(aircraft=[]){return aircraft.filter(a=>numeric(a.co2_kg_total_available)!==null).slice().sort((a,b)=>Number(b.co2_kg_total_available)-Number(a.co2_kg_total_available)).slice(0,6)}
export function fuelRequest(sample,level,live){
 const id=Number(sample),n=Number(level);
 if(!Number.isInteger(id)||id<=0||![90,95].includes(n))throw new Error('Select a valid historical interval and nominal level.');
 if(!live&&(id!==107223||n!==90))throw new Error('Recorded mode is limited to sample 107223 at 90%. Enable the local engine for other intervals.');
 return {sample_id:id,level:n,live:!!live}
}
export function safRequest(total,budget,live){
 const t=numeric(total),b=numeric(budget);if(t===null||t<=0||b===null||b<0)throw new Error('Enter a positive fuel demand and a non-negative budget.');
 return {total_fuel_t:t,budget_musd:b,live:!!live};
}
export function co2Request(fuel){const v=numeric(fuel);if(v===null||v<0)throw new Error('Enter a non-negative Jet A-1 mass.');return {fuel:v}}
