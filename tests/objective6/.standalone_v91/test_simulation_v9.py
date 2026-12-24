"""Regression and V9 feature tests. --live is for the user's installed engine."""
import argparse, copy, csv, io, json, math, tempfile, threading, unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from urllib.request import Request, urlopen
from urllib.error import HTTPError
import pandas as pd
import server_v9 as s
import server_v8 as old
import simulation_v8 as v8
import analysis_v9 as a
from test_simulation_v7 import fixture, data, request
from test_simulation_v8 import page_count

class V9Tests(unittest.TestCase):
    def setUp(self):
        self.fe,self.prop=fixture()
        self.rows=v8.build_aircraft_catalog(self.fe,self.prop,['A319','B789'])
        self.p=next(r for r in self.rows if r['aircraft_type']=='B789')
        self.ref=v8.archive_catalog(self.fe,pd.DataFrame([data()]),self.rows)[0][0]
        self.cat={'aircraft':self.rows,'references':[self.ref]}
        self.mock_engine=SimpleNamespace(flight_engine=self.fe)
    def calc(self,**kw):return v8.simulate_extended(self.fe,request(self.p,**kw),self.p)
    def view(self,**kw):return s.enriched_view(self.calc(**kw),'Calcul expérimental en direct')
    def test_regression_original_recorded(self):
        before=old.action('simulation',{});after=s.action('simulation',{})
        for k in ('metrics','rows','chart','parameters','description'):self.assertEqual(before[k],after[k])
    def test_regression_extended(self):
        q=request(self.p,tas_delta_kt=5,pathway='HEFA_UCO',saf_fraction=.15,humidity_gkg=.2)
        before=old.sim_view(v8.simulate_extended(self.fe,q,self.p),'Calcul expérimental en direct')
        with patch.object(s,'_SIM_CATALOG',self.cat),patch.object(s,'engine',return_value=self.mock_engine):
            after=s.action('simulation_custom',dict(q,sweep_axis='speed',sweep_step=5))
        for k in ('metrics','rows','chart','parameters','description'):self.assertEqual(before[k],after[k])
    def test_humidity_blank(self):self.assertEqual(a.check_humidity(self.fe,request(self.p),self.p)['status'],'missing')
    def test_humidity_zero(self):self.assertEqual(a.check_humidity(self.fe,request(self.p,humidity_gkg=0),self.p)['status'],'accepted')
    def test_humidity_rejected(self):
        self.fe.RH_WATER_MAX=1
        self.fe.evaluate_contrail_conditions=lambda *args:pd.DataFrame([{'weather_screen_passed':False,'rhw_pct':982.1,'rhi_pct':1000},{'weather_screen_passed':False,'rhw_pct':1063.1,'rhi_pct':1100}])
        r=a.check_humidity(self.fe,request(self.p,humidity_gkg=2),self.p)
        self.assertEqual(r['status'],'rejected');self.assertIn('982.1',r['reference']['reason'])
        self.assertIsNone(r['reference']['pcr'])
    def test_humidity_bounds(self):
        for q in (-1,6,float('nan')):
            with self.subTest(q=q),self.assertRaises(ValueError):a.check_humidity(self.fe,request(self.p,humidity_gkg=q),self.p)
    def test_humidity_checks_variant(self):
        with self.assertRaises(ValueError):a.check_humidity(self.fe,request(self.p,humidity_gkg=.1,altitude_ft=self.p['max_altitude_ft'],altitude_delta_ft=500),self.p)
    def test_objectives_ties(self):
        r=self.view()
        self.assertEqual(len(r['simulation_analysis']['objectives']),4)
        self.assertTrue(all(' / ' in x[1] for x in r['simulation_analysis']['objectives']))
    def test_pareto(self):
        x=self.calc();cases=x['fuel_comparison']['situations']
        for i,k in enumerate(a.CASES):
            for f,_ in a.FIELDS:cases[k][f]=10+i
        rows=a.objective_summary(x)
        self.assertEqual(rows[-1][1],'Référence')
    def test_sweep_order_and_center(self):
        x=self.calc();sw=a.sweep(x,'speed',5,fe=self.fe,props=self.p)
        self.assertEqual([p['delta'] for p in sw['points']],[-10,-5,0,5,10])
        self.assertEqual(sw['points'][2]['fuel_kg'],x['reference_fuel_kg'])
        self.assertEqual(sw['points'][2]['status'],'reference')
    def test_sweep_rejection(self):
        x=self.calc(altitude_ft=self.p['max_altitude_ft']-10)
        sw=a.sweep(x,'altitude',500,fe=self.fe,props=self.p)
        self.assertEqual(sw['points'][-1]['status'],'rejected')
        self.assertNotIn('fuel_kg',sw['points'][-1])
    def test_historical_mass_sweep(self):
        x=v8.simulate_extended(self.fe,request(self.p),self.p,self.ref)
        sw=a.sweep(x,'mass',None,fe=self.fe,props=self.p)
        self.assertEqual([p['delta'] for p in sw['points']],['Légère','Moyenne','Élevée'])
        self.assertEqual(sw['points'][1]['fuel_kg'],x['reference_fuel_kg'])
        self.assertTrue(all('fuel_kg' in p for p in sw['points']))
    def test_historical_isa_sweep(self):
        x=v8.simulate_extended(self.fe,request(self.p),self.p,self.ref)
        sw=a.sweep(x,'isa',2,fe=self.fe,props=self.p)
        self.assertEqual([p['delta'] for p in sw['points']],[-4,-2,0,2,4])
        self.assertEqual(sw['points'][2]['fuel_kg'],x['reference_fuel_kg'])
    def test_custom_mass_isa_locked(self):
        for axis in ('mass','isa'):
            with self.assertRaises(ValueError):a.sweep(self.calc(),axis,2,fe=self.fe,props=self.p)
    def test_sweep_limits(self):
        for axis,step in [('bad',5),('speed',20),('altitude',0),('altitude',1001)]:
            with self.assertRaises(ValueError):a.sensitivity_points(axis,step)
    def test_original_isolated_requests(self):
        args=dict(baseline_id='BASE_0004',mass_scenario='LIGHT',isa_delta_k=3,altitude_delta_ft=500,tas_delta_kt=5,pathway='HEFA_UCO',saf_fraction=.25)
        calls=[]
        def run(name,q):
            calls.append(q);return dict(reference_fuel_kg=100.,scenario_fuel_kg=99.,distance_km=70.)
        rows=a.original_effects(run,args,dict(reference_fuel_kg=100.,distance_km=70.))
        self.assertEqual(len(rows),4);self.assertEqual(len(calls),4)
        for q in calls:
            self.assertEqual(sum([q['mass_scenario']!='MEDIUM',q['isa_delta_k']!=0,q['altitude_delta_ft']!=0,q['tas_delta_kt']!=0]),1)
            self.assertEqual((q['pathway'],q['saf_fraction']),('JET_A1',0))
    def test_original_ref_mismatch(self):
        args=dict(baseline_id='BASE_0004',mass_scenario='MEDIUM',isa_delta_k=0,altitude_delta_ft=500,tas_delta_kt=0,pathway='JET_A1',saf_fraction=0)
        rows=a.original_effects(lambda *unused:dict(reference_fuel_kg=110,scenario_fuel_kg=99,distance_km=70),args,dict(reference_fuel_kg=100,distance_km=70))
        self.assertEqual(rows[1]['status'],'rejected')
        self.assertNotIn('fuel_kg',rows[1])
    def test_original_offline_options_refused(self):
        for kw in ({'individual_effects':True},{'sweep_axis':'speed','sweep_step':5}):
            with self.assertRaises(ValueError):s.action('simulation',kw)
    def test_history_persistence(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'history.json';h=a.History(path);r=self.view();t=r['report_id']
            h.save(t,r);h.save(t,r)
            data=a.History(path).read()
            self.assertEqual(len(data),1);self.assertEqual(data[t]['rows'],r['rows'])
            self.assertTrue(data[t]['saved_at'])
    def test_history_api_server_snapshot_only(self):
        with tempfile.TemporaryDirectory() as d,patch.object(s,'HISTORY',a.History(Path(d)/'history.json')):
            r=self.view();t=r['report_id']
            with self.assertRaises(ValueError):s.action('history_save',{'report_id':'fake'})
            saved=s.action('history_save',{'report_id':t,'rows':[['FAKE']]})
            self.assertEqual(saved['rows'],r['rows'])
            self.assertEqual(len(s.action('history_list',{})['items']),1)
            s.action('history_remove',{'report_id':t})
            self.assertEqual(s.action('history_list',{})['items'],[])
    def test_csv_exact_numbers(self):
        r=self.view(pathway='HEFA_UCO',saf_fraction=.15)
        rows=list(csv.reader(io.StringIO(a.csv_bytes(r).decode('utf-8-sig')),delimiter=';'))
        for c in r['simulation_analysis']['canonical_cases']:
            self.assertIn([c['label'],str(c['fuel_kg']),str(c['lifecycle_co2e_kg']),str(c['fuel_cost_usd'])],rows)
    def test_pdf_pages(self):
        x=self.calc(individual_effects=True,tas_delta_kt=5,pathway='HEFA_UCO',saf_fraction=.15,humidity_gkg=.2)
        x['sweep']=a.sweep(x,'speed',5,fe=self.fe,props=self.p)
        r=s.enriched_view(x,'Calcul expérimental en direct')
        pdf=s.pdf_bytes(r);self.assertEqual(page_count(pdf),4)
        self.assertEqual(page_count(s.pdf_bytes(self.view())),3)
    def test_http_saved_download_after_cache_clear(self):
        from http.server import HTTPServer
        with tempfile.TemporaryDirectory() as d,patch.object(s,'HISTORY',a.History(Path(d)/'history.json')):
            r=self.view();t=r['report_id'];s.action('history_save',{'report_id':t});s.REPORTS.pop(t)
            server=HTTPServer(('127.0.0.1',0),s.Handler);thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
            try:
                base=f'http://127.0.0.1:{server.server_port}'
                self.assertTrue(urlopen(base+'/pdf/'+t).read().startswith(b'%PDF'))
                self.assertIn(b'Carburant',urlopen(base+'/csv/'+t).read())
                self.assertIn(b'advancedAnalysis',urlopen(base+'/app.js').read())
                with self.assertRaises(HTTPError):urlopen(base+'/csv/fake')
            finally:server.shutdown();server.server_close();thread.join()

def live():
    fe=s.engine().flight_engine;cat=s.load_sim_catalog()
    assert not cat['archive_warning'],cat['archive_warning']
    available={r['aircraft_type']:r for r in cat['aircraft'] if r['available']}
    archived=[r for r in cat['references'] if r.get('origin')=='archive_experimental']
    assert {'A319','A320','A20N','A332'}<=set(available)
    def check(action,q):
        before=old.action(action,q);after=s.action(action,q)
        for k in ('metrics','rows','chart','parameters','description'):
            assert before[k]==after[k],(action,k,q)
        return after
    # same engine/catalog for the original and V9 request
    with patch.object(old,'_SIM_CATALOG',cat):
        for code,p in available.items():
            q=request(p,altitude_delta_ft=p['default_altitude_delta_ft'],tas_delta_kt=p['default_tas_delta_kt'],pathway='HEFA_UCO',saf_fraction=.15,humidity_gkg=.05)
            check('simulation_custom',q);print(code,'V8 = V9')
        for ref in archived:check('simulation_archive',request(available[ref['aircraft_type']],baseline_id=ref['baseline_id']))
        for ref in v8.REFERENCES:
            q=dict(live=True,baseline_id=ref['baseline_id'],altitude_delta_ft=0,tas_delta_kt=0,isa_delta_k=0,mass_scenario='MEDIUM',pathway='JET_A1',saf_fraction=0)
            check('simulation',q)
            z=s.action('simulation',dict(q,individual_effects=True,sweep_axis='speed',sweep_step=5))
            assert len(z['simulation_analysis']['effect_rows'])==4 and len(z['simulation_analysis']['sweep']['points'])==5
            q.update(mass_scenario='LIGHT',altitude_delta_ft=400,tas_delta_kt=4,individual_effects=True,sweep_axis='speed',sweep_step=5)
            # reference itself is valid; a modified scenario can legitimately be refused
            try:r=s.action('simulation',q)
            except ValueError as e:print(ref['baseline_id'],'variante refusée :',e);continue
            assert len(r['simulation_analysis']['effect_rows'])==4
            assert len(r['simulation_analysis']['sweep']['points'])==5
    print('Références originales :',len(v8.REFERENCES),'; reconstructions :',len(archived))
    p=available.get('E75L',available['A319'])
    q=request(p,altitude_delta_ft=p['default_altitude_delta_ft'],tas_delta_kt=p['default_tas_delta_kt'],humidity_gkg=.05,pathway='HEFA_UCO',saf_fraction=.15,individual_effects=True,sweep_axis='altitude',sweep_step=500)
    r=s.action('simulation_custom',q)
    assert len(r['simulation_analysis']['sweep']['points'])==5
    print('Précontrôle humidité :',s.action('humidity_check',q)['status'])
    Path('test_personnalise_v9.pdf').write_bytes(s.pdf_bytes(r));Path('test_personnalise_v9.csv').write_bytes(a.csv_bytes(r))
    r=s.action('simulation',dict(live=True,individual_effects=True,sweep_axis='speed',sweep_step=5))
    Path('test_historique_v9.pdf').write_bytes(s.pdf_bytes(r))
    print('Tests V9 moteur réel réussis ; rapports et CSV générés. Pas de certification.')

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--live',action='store_true');args=parser.parse_args()
    if not unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(V9Tests)).wasSuccessful():raise SystemExit(1)
    if args.live:live()
