"""V8 tests. No mock output is ever used in the application.
Unit tests use the V7 fixture. --live performs physical-engine regression."""
import argparse, io, json, math, unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import pandas as pd
import server_v8 as server
import simulation_v8 as v8
import simulation_v7 as v7
from test_simulation_v7 import fixture, data, request

def page_count(blob):
    # Optional dependency only for exact PDF page counting on the PC.
    try:
        from pypdf import PdfReader
        return len(PdfReader(io.BytesIO(blob)).pages)
    except ImportError:
        import re
        return len(re.findall(rb'/Type\s*/Page\b',blob))

class V8Tests(unittest.TestCase):
    def setUp(self):
        self.fe,self.prop=fixture()
        self.rows=v7.build_aircraft_catalog(self.fe,self.prop,['A319','B789'])
        self.p=next(a for a in self.rows if a['aircraft_type']=='B789')
        self.ref=v7.archive_catalog(self.fe,pd.DataFrame([data()]),self.rows)[0][0]
    def calc(self,ref=None,**kwargs):
        return v8.simulate_extended(self.fe,request(self.p,**kwargs),self.p,ref)
    def view(self,ref=None,**kwargs):
        return server.sim_view(self.calc(ref,**kwargs),'Calcul expérimental en direct')
    def test_same_model_results(self):
        for kw in ({},{'humidity_gkg':0.2},{'humidity_gkg':4},{'altitude_delta_ft':500,'tas_delta_kt':5,'pathway':'HEFA_UCO','saf_fraction':.25}):
            q=request(self.p,**kw)
            a=v7.simulate_extended(self.fe,q,self.p)
            b=v8.simulate_extended(self.fe,q,self.p)
            for k in ('reference_fuel_kg','scenario_fuel_kg','fuel_comparison','pcr_evaluated','reference_profile','scenario_profile'):
                self.assertEqual(a[k],b[k],k)
    def test_both_identical(self):
        r=self.view();self.assertEqual(len(r['rows']),4)
        self.assertEqual(len(r['simulation_analysis']['display_rows']),1)
    def test_saf_only(self):
        r=self.view(pathway='HEFA_UCO',saf_fraction=.25)
        self.assertEqual(len(r['simulation_analysis']['display_rows']),2)
        self.assertIn('uniquement du mélange SAF',r['simulation_analysis']['focus'])
    def test_no_saf(self):
        r=self.view(tas_delta_kt=5)
        self.assertEqual(len(r['simulation_analysis']['display_rows']),2)
        self.assertIn('Aucun SAF',r['simulation_analysis']['focus'])
    def test_distinct(self):
        r=self.view(tas_delta_kt=5,pathway='HEFA_UCO',saf_fraction=.25)
        a=r['simulation_analysis'];self.assertEqual(len(a['display_rows']),4)
        self.assertEqual(set(a['series']),{'fuel','co2','cost'})
        self.assertTrue(all(len(x)==4 for x in a['series'].values()))
    def test_thrust_message(self):
        self.fe.Thrust=lambda a:SimpleNamespace(cruise=lambda **kw:40000)
        with self.assertRaisesRegex(ValueError,'200.0 %.*100 %'):
            self.calc()
    def test_atmospheric_reason(self):
        self.fe.RH_WATER_MAX=1.2
        self.fe.evaluate_contrail_conditions=lambda *a:pd.DataFrame([
            {'weather_screen_passed':False,'rhw_pct':400,'rhi_pct':500},
            {'weather_screen_passed':True,'rhw_pct':50,'rhi_pct':30,'sac':0,'issr':0,'pcr':0}])
        a=self.calc(humidity_gkg=4)['conventional_fuel_contrail_screen']
        self.assertIsNone(a['reference_pcr']);self.assertEqual(a['scenario_pcr'],0)
        self.assertIn('400.0 %',a['reference']['reason']);self.assertIn('120.0 %',a['reference']['reason'])
    def test_atmospheric_unknown(self):
        a=self.calc(humidity_gkg=4)['conventional_fuel_contrail_screen']
        self.assertFalse(a['both_evaluated']);self.assertIsNone(a['reference_pcr'])
        self.assertIn('motif élémentaire',a['reference']['reason'])
    def test_humidity_blank_and_zero(self):
        self.assertEqual(self.calc()['conventional_fuel_contrail_screen'],{})
        self.assertTrue(self.calc(humidity_gkg=0)['pcr_evaluated'])
    def test_isolated_effects(self):
        a=self.calc(individual_effects=True,tas_delta_kt=5)
        b=self.calc(tas_delta_kt=5)
        self.assertEqual(a['fuel_comparison'],b['fuel_comparison'])
        effects=a['individual_effects'];self.assertEqual(len(effects),4)
        speed=next(x for x in effects if x['label']=='Vitesse vraie')
        self.assertAlmostEqual(speed['fuel_kg'],a['scenario_fuel_kg'])
        self.assertEqual(sum(x['status']=='unchanged' for x in effects),3)
    def test_isolated_rejection(self):
        original=self.fe.Thrust
        self.fe.Thrust=lambda a:SimpleNamespace(cruise=lambda **kw:50000 if kw['alt']==self.p['default_altitude_ft']+500 and kw['tas']==self.p['default_tas_kt'] else 100000)
        effects=self.calc(individual_effects=True,altitude_delta_ft=500,tas_delta_kt=5)['individual_effects']
        self.assertEqual(effects[1]['status'],'rejected')
        self.assertNotIn('fuel_kg',effects[1])
    def test_report_two_pages_archived(self):
        r=self.view(self.ref,pathway='HEFA_UCO',saf_fraction=.25)
        self.assertEqual(page_count(server.pdf_bytes(r)),2)
    def test_report_two_pages_custom(self):
        r=self.view(humidity_gkg=4,pathway='HEFA_UCO',saf_fraction=.25)
        self.assertEqual(page_count(server.pdf_bytes(r)),2)
    def test_report_three_pages_sensitivity(self):
        r=self.view(self.ref,individual_effects=True)
        self.assertEqual(page_count(server.pdf_bytes(r)),3)
    def test_recorded_baseline(self):
        r=server.action('simulation',{})
        self.assertEqual(r['metrics'][0][1],'191,38 kg')
        self.assertEqual(r['metrics'][2][1],'163,30 kg')
        self.assertEqual(r['metrics'][3][1],'22,03 %')
        self.assertEqual(page_count(server.pdf_bytes(r)),2)
    def test_api_archive_and_custom(self):
        cat={'aircraft':self.rows,'references':[self.ref]}
        with patch.object(server,'_SIM_CATALOG',cat),patch.object(server,'engine',return_value=SimpleNamespace(flight_engine=self.fe)):
            for name,extra in [('simulation_custom',{}),('simulation_archive',{'baseline_id':self.ref['baseline_id']})]:
                r=server.action(name,dict(request(self.p,individual_effects=True),**extra))
                self.assertEqual(len(r['simulation_analysis']['effect_rows']),4)
            with self.assertRaises(ValueError):server.action('simulation_archive',dict(request(self.p),baseline_id='ARCH_FAKE'))

def live():
    fe=server.engine().flight_engine
    cat=server.load_sim_catalog();available={a['aircraft_type']:a for a in cat['aircraft'] if a['available']}
    archived=[r for r in cat['references'] if r.get('origin')=='archive_experimental']
    assert not cat['archive_warning'],cat['archive_warning']
    assert set(available)>={'A319','A320','A20N','A332'}
    def check(p,q,ref=None):
        a=v7.simulate_extended(fe,q,p,ref);b=v8.simulate_extended(fe,q,p,ref)
        for k in ('reference_fuel_kg','scenario_fuel_kg','fuel_comparison','pcr_evaluated'):
            assert a[k]==b[k],(p['aircraft_type'],k)
        return b
    for code,p in available.items():
        q=request(p,altitude_delta_ft=p['default_altitude_delta_ft'],tas_delta_kt=p['default_tas_delta_kt'],
                  pathway='HEFA_UCO',saf_fraction=.25,humidity_gkg=.05,individual_effects=True)
        check(p,q);check(p,request(p,humidity_gkg=0))
        print(code,'V7 = V8 (moteur réel)')
    for ref in archived:
        p=available[ref['aircraft_type']];check(p,request(p),ref)
    for ref in v7.REFERENCES:
        args=dict(live=True,baseline_id=ref['baseline_id'],altitude_delta_ft=0,tas_delta_kt=0,
                  isa_delta_k=0,mass_scenario='MEDIUM',pathway='JET_A1',saf_fraction=0)
        r=server.action('simulation',args);assert r['mode']=='Calcul en direct'
    original=server.action('simulation',dict(live=True));assert original['metrics'][0][1]=='191,38 kg'
    print('Références originales : 8/8 ; reconstructions :',len(archived),'/',len(archived))
    p=available.get('B744',next(iter(available.values())))
    q=request(p,pathway='HEFA_UCO',saf_fraction=.25,humidity_gkg=4)
    # Test actual PCR rejection with user's A330 example when available.
    archive=next((r for r in archived if r['baseline_id']=='ARCH_114729'),archived[0])
    ap=available[archive['aircraft_type']]
    examples=[('personnalise',server.sim_view(check(p,q),'Calcul expérimental en direct'),2),
              ('historique',server.sim_view(check(ap,request(ap,pathway='HEFA_UCO',saf_fraction=.25),archive),'Calcul expérimental en direct'),2),
              ('sensibilite',server.sim_view(check(ap,request(ap,individual_effects=True),archive),'Calcul expérimental en direct'),3)]
    for name,value,n in examples:
        pdf=server.pdf_bytes(value);pages=page_count(pdf);Path('test_'+name+'_v8.pdf').write_bytes(pdf)
        assert pages==n,(name,pages,n)
    print('Tests moteur réel V8 réussis ; 3 PDF générés. Pas de certification opérationnelle.')

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--live',action='store_true');args=ap.parse_args()
    if not unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(V8Tests)).wasSuccessful():raise SystemExit(1)
    if args.live:live()
