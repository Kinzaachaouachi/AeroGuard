import test from 'node:test';
import assert from 'node:assert/strict';
const calls=[];
const original=globalThis.fetch;
globalThis.fetch=async(url,opts)=>{
 calls.push({url,opts});
 if(url.includes('/reports/'))return new Response('fixture report',{status:200,headers:{'content-type':'application/pdf'}});
 return new Response(JSON.stringify({status:'ready'}),{status:200,headers:{'content-type':'application/json'}});
};
const {objective6Requests:api}=await import('./requests.js');
test('uses shared transport for status, simulation, history and report download',async()=>{
 try{
  await api.status();
  await api.action('simulation_archive',{baseline_id:'ARCH_108341',live:true,saf_fraction:.15});
  await api.action('history_list');
  const blob=await api.report('pdf','a'.repeat(32));
  assert.equal(calls[0].url,'/api/objective6/status');
  assert.equal(calls[1].url,'/api/objective6/action');
  assert.equal(calls[1].opts.method,'POST');
  assert.deepEqual(JSON.parse(calls[1].opts.body),{action:'simulation_archive',baseline_id:'ARCH_108341',live:true,saf_fraction:.15});
  assert.equal(JSON.parse(calls[2].opts.body).action,'history_list');
  assert.equal(calls[3].url,'/api/objective6/reports/pdf/'+'a'.repeat(32));
  assert.equal(await blob.text(),'fixture report');
 }finally{globalThis.fetch=original}
});
