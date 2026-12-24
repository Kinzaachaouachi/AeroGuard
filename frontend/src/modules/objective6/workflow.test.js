import test from 'node:test';
import assert from 'node:assert/strict';
import { firstForm,customForm,createSimulationRequest,createHumidityRequest,validateCustomProfile,filterReferences,readCases,reportPath,english,pct } from './workflow.js';
const historical={baseline_id:'BASE_0006',aircraft_type:'A320',sample_id:109874,origin:'original_so5a'};
const reconstructed={baseline_id:'ARCH_108341',aircraft_type:'A320',sample_id:108341,origin:'archive_experimental'};
test('historical request keeps scalar changes, percentage conversion and original id',()=>{
 const r=createSimulationRequest('historical',{...firstForm(),altitude_delta_ft:'310',tas_delta_kt:'2.5',pathway:'HEFA_UCO',saf_pct:'15',sweep_axis:'altitude',sweep_step:'100'},historical);
 assert.equal(r.action,'simulation');assert.equal(r.saf_fraction,.15);assert.equal(r.altitude_delta_ft,310);assert.equal(r.tas_delta_kt,2.5);assert.equal(r.sweep_step,100);assert.equal(r.baseline_id,'BASE_0006');
});
test('reconstruction forces live mode; conventional fuel always has zero SAF',()=>{
 const r=createSimulationRequest('historical',{...firstForm(),live:false,saf_pct:35},reconstructed);
 assert.equal(r.action,'simulation_archive');assert.equal(r.live,true);assert.equal(r.saf_fraction,0);
});
test('custom mode has same mass and ISA across profiles, blank humidity stays blank',()=>{
 const f=customForm({aircraft_type:'A320',default_mass_kg:60300,default_altitude_ft:37013,default_tas_kt:446,default_altitude_delta_ft:310,default_tas_delta_kt:2.5});
 const r=createSimulationRequest('custom',f);assert.equal(r.action,'simulation_custom');assert.equal(r.mass_kg,60300);assert.equal(r.humidity_gkg,'');assert.equal(r.isa_delta_k,undefined);
 assert.throws(()=>createSimulationRequest('custom',{...f,sweep_axis:'mass'}));
});
test('verified reset reproduces the minimal custom calculation and does not enable optional effects',()=>{
 const m={aircraft_type:'A343',default_mass_kg:202963,default_altitude_ft:34000,default_tas_kt:450,default_altitude_delta_ft:500,default_tas_delta_kt:5,min_altitude_ft:25000,max_altitude_ft:41010,min_tas_kt:250,max_tas_kt:550};
 const f=customForm(m);validateCustomProfile(f,m);
 const r=createSimulationRequest('custom',f);assert.equal(r.live,true);assert.equal(r.individual_effects,false);assert.equal(r.distance_km,100);assert.equal(r.saf_fraction,0);assert.equal(r.humidity_gkg,'');
 assert.throws(()=>validateCustomProfile({...f,altitude_ft:41010,altitude_delta_ft:2000},m),/Modified altitude/);
});
test('humidity check uses only atmospheric fields, independent of SAF and optional sweep settings',()=>{
 const m={aircraft_type:'A343',min_altitude_ft:25000,max_altitude_ft:41010,min_tas_kt:250,max_tas_kt:550,default_altitude_ft:34000,default_tas_kt:450,default_altitude_delta_ft:500,default_tas_delta_kt:5,default_mass_kg:202963};
 const f=customForm(m);
 const r=createHumidityRequest({...f,humidity_gkg:'0.05',saf_pct:'',sweep_axis:'altitude',sweep_step:''},m);
 assert.deepEqual(r,{live:true,aircraft_type:'A343',altitude_ft:34000,tas_kt:450,isa_k:0,altitude_delta_ft:500,tas_delta_kt:5,humidity_gkg:.05});
 assert.equal(createHumidityRequest(f,m).humidity_gkg,'');assert.throws(()=>createHumidityRequest({...f,humidity_gkg:6},m),/Specific humidity/);
});
test('filters respect origin, aircraft and search',()=>assert.deepEqual(filterReferences([historical,reconstructed],'A320','archive_experimental','108341'),[reconstructed]));
test('never fabricate missing values; preserve all four raw cases',()=>{
 const c=[201.03,199.70,201.03,199.70].map(x=>({fuel_kg:x,lifecycle_co2e_kg:x*3,fuel_cost_usd:x}));
 assert.equal(readCases({simulation_analysis:{canonical_cases:c}})[3].fuel_kg,199.70);
 assert.throws(()=>readCases({simulation_analysis:{canonical_cases:c.slice(0,3)}})); assert.throws(()=>readCases({simulation_analysis:{canonical_cases:c.map(x=>({...x,fuel_kg:null}))}}));
 assert.equal(pct(0,0),null);
});
test('report paths allow fixed types and validated tokens only',()=>{const token='a'.repeat(32);assert.equal(reportPath('pdf',token),'/objective6/reports/pdf/'+token);assert.throws(()=>reportPath('pdf','../foo'));assert.throws(()=>reportPath('zip',token))});
test('translates source labels without changing scientific numbers',()=>{assert.equal(english('Référence / SAF seul'),'Reference / SAF only');assert.equal(english('Non évaluées'),'Not assessed');assert.equal(english('111,8 %'),'111,8 %')});
