// Rendering checks (not a substitute for browser end-to-end tests).
const fs=require('fs'),vm=require('vm'),assert=require('assert');
const ctx=vm.createContext({document:{addEventListener(){}},window:{},console});
const source=fs.readFileSync(__dirname+'/web/app_v91.js','utf8');
vm.runInContext(source.slice(0,source.lastIndexOf("fetch('/api/data')")),ctx);
let n=0;
function test(expr){assert(vm.runInContext(expr,ctx),expr);n++}
test("simulationSignature({mass_kg:'1',ref_query:'abc'})===simulationSignature({mass_kg:'1',ref_query:'def'})");
test("simulationSignature({sweep_axis:'speed',sweep_step:'2'})!==simulationSignature({sweep_axis:'speed',sweep_step:'5'})");
test("simulationSignature({sweep_axis:'',sweep_step:'2'})===simulationSignature({sweep_axis:''})");
test("simulationSignature({individual_effects:'on'})!==simulationSignature({})");
test("filterHistoricalRefs([{aircraft_type:'A319',origin:'original_so5a',baseline_id:'BASE_0004'}],'A319','archive_experimental').length===0");
test("profileChart([],100)===''");
test("profileChart([{label:'Référence',altitude_ft:30000,tas_kt:400},{label:'Variante',altitude_ft:30500,tas_kt:410}],100).includes('profile-plot-grid')");
test("profileChart([{label:'Référence',altitude_ft:30000,tas_kt:400},{label:'Variante',altitude_ft:30500,tas_kt:410}],100).includes('+500 ft')");
test("profileChart([{label:'Référence',altitude_ft:30000,tas_kt:400},{label:'Variante',altitude_ft:30000,tas_kt:410}],100).includes('coincident')");
test("profileChart([{label:'<référence>',altitude_ft:30000,tas_kt:400},{label:'Variante',altitude_ft:29900,tas_kt:410}],100).includes('&lt;référence&gt;')");
test("profileChart([{label:'R',altitude_ft:30000,tas_kt:400},{label:'V',altitude_ft:29900,tas_kt:410}],100).includes('−100 ft')||profileChart([{label:'R',altitude_ft:30000,tas_kt:400},{label:'V',altitude_ft:29900,tas_kt:410}],100).includes('-100 ft')");
test("scenarioBars([{label:'Référence',value:100},{label:'Profil + SAF',value:90}],'kg').includes('fill combined')");
test("scenarioBars([{label:'Référence',value:100}],'kg').includes('100,00 kg')");
test("simAnalysis({interpretation:[['Ce que signifie le gain','Le gain n’est pas attribuable']],pcr_rows:[],pcr_note:''},[]).includes('Interprétation des écarts')");
test("simAnalysis({interpretation:[],pcr_rows:[],pcr_note:''},[]).includes('non disponible dans ce résultat')");
test("simAnalysis({interpretation:[],pcr_rows:[],pcr_note:''},[['Ratio de poussée (référence / variante)','70,0 % / 72,0 %']]).includes('Un ratio inférieur')");
test("advancedAnalysis({})===''");
test("savedActions({report_id:'abc',simulation_analysis:{canonical_cases:[{}]}}).includes('/csv/abc')");
test("!savedActions({report_id:'abc',saved_at:'yes',simulation_analysis:{canonical_cases:[{}]}}).includes('data-save-report')");
console.log(n+' vérifications JavaScript V9.1 réussies.');
