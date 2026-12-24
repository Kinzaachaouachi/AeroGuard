"""V7 verification: test doubles only for unit tests; --live tests installed models and actual B6.3 data."""
import argparse
import csv
import json
import math
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import pandas as pd
import server_v7 as s
from simulation_v7 import (REFERENCES,build_aircraft_catalog,archive_catalog,simulate_extended,
    physical_properties,profile,native_types,MS_PER_KT)
from test_simulation_v6 import stub as base_stub

def fixture():
    fe=base_stub()
    # Only synthetic model inputs in unit tests; no production path imports this fixture.
    def prop(ac):
        if ac=='B789':return {'aircraft':'Boeing 787-9','oew':128000,'mtow':254000,'mmo':.89,'vmo':350,'ceiling':13100,'cruise':{'mach':.84}}
        if ac=='E145':return {'aircraft':'ERJ145','oew':12000,'mtow':22000,'mmo':.78,'vmo':300,'ceiling':11200,'cruise':{'mach':.7}}
        if ac=='A319':return {'aircraft':'A319','oew':40800,'mtow':75500,'mmo':.82,'vmo':340,'ceiling':12500,'cruise':{'mach':.78}}
        raise ValueError('propriétés indisponibles')
    fe.REFERENCES.loc['TEST_CONST',['aircraft_oew_kg','aircraft_mtow_kg']]=[40800,75500]
    fe.MASS_OPTIONS=pd.DataFrame([dict(baseline_id='TEST_CONST',scenario_mass_kg=m) for m in (49475,58150,66825)])
    def atmos(h,v,isa):return dict(temperature_k=220+isa,pressure_pa=24000,density_kgm3=.4,mach=v/295,cas_kt=v/MS_PER_KT*.55)
    fe.reconstruct_atmosphere=atmos
    model=fe.FuelFlow
    def fuel(ac):
        if ac=='B763':raise ValueError('modèle carburant indisponible')
        return model(ac)
    fe.FuelFlow=fuel
    propapi=SimpleNamespace(available_aircraft=lambda use_synonym=False: ['a319','b789','e145','b763']+(['md11'] if use_synonym else []),aircraft=prop)
    return fe,propapi

def data(**kw):
    r=dict(sample_id=990001,flight_id='test-only',aircraft_type='B789',altitude_mean_clean=36000*.3048,altitude_std_clean=40,
       level_fraction_vrate=.96,vertical_rate_mean_clean=.1,duration_min=15,groundspeed_mean_clean=240,
       TAS_mean_clean=240,mach_mean_clean=.82,wx_air_temperature_c=-50,wx_air_density_kgm3=.36,
       wx_isa_temperature_deviation_k=0,wx_specific_humidity_gkg=.2,so5_predicted_fuel_kg=900)
    return dict(r,**kw)

def request(p,**kw):
    req=dict(aircraft_type=p['aircraft_type'],distance_km=100,mass_kg=p['default_mass_kg'],
       altitude_ft=p['default_altitude_ft'],tas_kt=p['default_tas_kt'],isa_k=0,altitude_delta_ft=0,tas_delta_kt=0,isa_delta_k=0,
       pathway='JET_A1',saf_fraction=0,mass_scenario='MEDIUM',live=True)
    return dict(req,**kw)

class TestV7(unittest.TestCase):
    def setUp(self):
        self.fe,self.prop=fixture()
        self.rows=build_aircraft_catalog(self.fe,self.prop,['A319','B789','MD11','A306'])
        self.by={a['aircraft_type']:a for a in self.rows}
        self.p=self.by['B789']
    def test_native_only(self):
        self.assertNotIn('MD11',native_types(self.prop))
        self.assertFalse(self.by['MD11']['available'])
        self.assertFalse(self.by['A306']['available'])
    def test_all_candidates_visible(self):
        self.assertEqual(set(self.by),{'A319','B789','E145','B763','MD11','A306'})
        self.assertTrue(self.by['E145']['available']);self.assertTrue(self.p['available'])
        self.assertFalse(self.by['B763']['available'])
    def test_original_mass_preserved(self):
        self.assertEqual(self.by['A319']['mass_options_kg']['MEDIUM'],58150)
    def test_mass_scaling(self):
        self.assertEqual(self.p['min_mass_kg'],159500);self.assertEqual(self.p['max_mass_kg'],222500)
        self.assertEqual(self.p['default_mass_kg'],191000)
    def test_new_model_identity(self):
        r=simulate_extended(self.fe,request(self.p),self.p)
        self.assertEqual(r['aircraft_type'],'B789');self.assertEqual(r['reference_fuel_kg'],r['scenario_fuel_kg'])
        self.assertIsNone(r['baseline_id']);self.assertFalse(r['pcr_evaluated'])
    def test_checked_variant(self):
        q=request(self.p,altitude_delta_ft=self.p['default_altitude_delta_ft'],tas_delta_kt=self.p['default_tas_delta_kt'],pathway='HEFA_UCO',saf_fraction=.25)
        self.assertTrue(q['altitude_delta_ft'] or q['tas_delta_kt'])
        self.assertEqual(len(simulate_extended(self.fe,q,self.p)['fuel_comparison']['situations']),4)
    def test_distances(self):
        a=simulate_extended(self.fe,request(self.p),self.p)
        b=simulate_extended(self.fe,request(self.p,distance_km=200),self.p)
        self.assertAlmostEqual(b['reference_fuel_kg'],2*a['reference_fuel_kg'])
    def test_saf_only(self):
        r=simulate_extended(self.fe,request(self.p,pathway='HEFA_UCO',saf_fraction=.25),self.p)
        self.assertEqual(r['reference_fuel_kg'],r['scenario_fuel_kg'])
        self.assertGreater(r['fuel_comparison']['combined_abatement_kg'],0)
    def test_pcr(self):
        a=simulate_extended(self.fe,request(self.p,humidity_gkg=.2),self.p)
        self.assertTrue(a['pcr_evaluated']);self.assertEqual(a['conventional_fuel_contrail_screen']['reference_pcr'],1)
    def test_invalid(self):
        for q in [{'distance_km':49},{'mass_kg':1},{'altitude_ft':99999},{'tas_kt':9999},{'humidity_gkg':6},{'saf_fraction':.7},{'saf_fraction':.1},{'altitude_delta_ft':3000}]:
            with self.subTest(q=q),self.assertRaises(ValueError):simulate_extended(self.fe,request(self.p,**q),self.p)
    def test_thrust(self):
        self.fe.Thrust=lambda a:SimpleNamespace(cruise=lambda **kw:1)
        with self.assertRaisesRegex(ValueError,'poussée requise'):simulate_extended(self.fe,request(self.p),self.p)
    def test_archive_filters(self):
        df=pd.DataFrame([data(),data(sample_id=990002,level_fraction_vrate=.2),data(sample_id=990003,aircraft_type='MD11'),data(sample_id=990004,TAS_mean_clean=float('nan'),mach_mean_clean=.8)])
        refs,counts,reason=archive_catalog(self.fe,df,self.rows)
        self.assertEqual(len(refs),2);self.assertEqual(sum(counts.values()),4);self.assertEqual(sum(reason.values()),2)
        self.assertEqual(refs[1]['tas_source'],'TAS dérivée de Mach et température')
        self.assertAlmostEqual(refs[0]['distance_km'],216)
    def test_archive_original_skipped(self):
        df=pd.DataFrame([data(sample_id=REFERENCES[0]['sample_id']),data()])
        refs,_,_=archive_catalog(self.fe,df,self.rows);self.assertEqual(len(refs),1)
    def test_archive_missing_columns(self):
        with self.assertRaisesRegex(ValueError,'Colonnes historiques'):archive_catalog(self.fe,pd.DataFrame([{'sample_id':1}]),self.rows)
    def test_archive_duplicate(self):
        with self.assertRaisesRegex(ValueError,'dupliqués'):archive_catalog(self.fe,pd.DataFrame([data(),data()]),self.rows)
    def test_archive_reconstruction(self):
        r=archive_catalog(self.fe,pd.DataFrame([data()]),self.rows)[0][0]
        result=simulate_extended(self.fe,request(self.p,mass_scenario='LIGHT',pathway='HEFA_UCO',saf_fraction=.25),self.p,r)
        self.assertEqual(result['baseline_id'],'ARCH_990001');self.assertEqual(result['reference_mass_kg'],191000)
        self.assertEqual(result['assumed_mass_kg'],159500);self.assertEqual(result['distance_km'],216)
        v=s.sim_view(result,'Calcul expérimental en direct')
        self.assertIn('reconstruction historique',v['title']);self.assertIn('test-only',str(v['parameters']))
        self.assertIn('durée recalculée',str(v['limits']))
        self.assertTrue(s.pdf_bytes(v).startswith(b'%PDF'))
    def test_missing_archive_humidity(self):
        r=archive_catalog(self.fe,pd.DataFrame([data(wx_specific_humidity_gkg=float('nan'))]),self.rows)[0][0]
        a=simulate_extended(self.fe,request(self.p),self.p,r);self.assertFalse(a['pcr_evaluated'])
    def test_no_recorded_substitution(self):
        with self.assertRaisesRegex(ValueError,'moteur'):s.action('simulation_custom',{'live':False})
        with self.assertRaisesRegex(ValueError,'moteur'):s.action('simulation_archive',{'live':False})
    def test_api_catalog_and_selection(self):
        refs=archive_catalog(self.fe,pd.DataFrame([data()]),self.rows)[0]
        cat={'aircraft':self.rows,'references':refs}
        with patch.object(s,'_SIM_CATALOG',cat),patch.object(s,'engine',return_value=SimpleNamespace(flight_engine=self.fe)):
            self.assertEqual(s.action('sim_catalog',{}),cat)
            with self.assertRaisesRegex(ValueError,'non disponible'):s.action('custom_limits',{'aircraft_type':'MD11'})
            with self.assertRaisesRegex(ValueError,'inconnue'):s.action('simulation_archive',{'live':True,'baseline_id':'ARCH_FAKE'})
            r=s.action('simulation_archive',dict(request(self.p),baseline_id=refs[0]['baseline_id']))
            self.assertEqual(len(r['rows']),4)
    def test_original_regression(self):
        r=s.action('simulation',{});self.assertEqual(r['metrics'][0][1],'191,38 kg')
        self.assertEqual(r['metrics'][2][1],'163,30 kg');self.assertEqual(r['metrics'][3][1],'22,03 %')
    def test_custom_pdf(self):
        a=simulate_extended(self.fe,request(self.p,humidity_gkg=.2),self.p)
        self.assertTrue(s.pdf_bytes(s.sim_view(a,'Calcul expérimental en direct')).startswith(b'%PDF'))

def live_test():
    fe=s.engine().flight_engine
    print('Construction du catalogue : test de tous les modèles natifs et des intervalles B6.3…',flush=True)
    cat=s.load_sim_catalog();rows=cat['aircraft'];available=[a for a in rows if a['available']]
    print('OpenAP installé :',cat['openap_version'])
    print('Modèles natifs :',sum(a['native'] for a in rows),' / modèles testés et disponibles :',len(available))
    print('Historique B6.3 :',cat['archive_intervals'],'intervalles ; références disponibles :',len(cat['references']))
    print('Rejets de sélection :',cat['archive_rejections'])
    if cat['archive_warning']:print('ATTENTION :',cat['archive_warning'])
    # Report every type (including rejected native models and non-native archive codes).
    Path('audit_catalogue_v7.json').write_text(json.dumps(cat,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    with Path('audit_appareils_v7.csv').open('w',encoding='utf-8-sig',newline='') as f:
        fields=['aircraft_type','aircraft_name','native','archive_present','available','original_references','extended_references','d1_intervals','reason','min_mass_kg','max_mass_kg','max_altitude_ft','default_altitude_ft','default_tas_kt','default_altitude_delta_ft','default_tas_delta_kt']
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore',delimiter=';');w.writeheader();w.writerows(rows)
    assert len(available)>=4,'Les quatre types V6 doivent rester disponibles.'
    assert {a['aircraft_type'] for a in available}.issuperset({'A319','A320','A20N','A332'})
    assert not cat['archive_warning'],'Impossible de vérifier les données historiques : '+str(cat['archive_warning'])
    assert cat['archive_intervals']==881,'Le fichier B6.3 installé ne correspond pas à l’export étudié.'
    assert any(r.get('origin')=='archive_experimental' for r in cat['references']),'Aucun nouveau segment compatible.'
    for a in rows:
        ac=a['aircraft_type']
        if not a['available']:
            print(ac,'NON DISPONIBLE :',a['reason']);continue
        q=request(a);r=simulate_extended(fe,q,a)
        assert math.isclose(r['reference_fuel_kg'],r['scenario_fuel_kg'],rel_tol=1e-10)
        assert r['reference_fuel_kg']>0 and not r['pcr_evaluated']
        b=simulate_extended(fe,dict(q,distance_km=200,pathway='HEFA_UCO',saf_fraction=.25,humidity_gkg=.05),a)
        assert math.isclose(b['reference_fuel_kg'],2*r['reference_fuel_kg'],rel_tol=1e-9)
        for side in ('reference','scenario'):
            c=b['conventional_fuel_contrail_screen'][side]
            if c['valid']:assert c['pcr']==int(bool(c['sac'] and c['issr']))
            else:assert c['pcr'] is None
        # Reproduce the distinct variant verified before exposing this aircraft.
        dh,dv=a['default_altitude_delta_ft'],a['default_tas_delta_kt']
        assert dh or dv
        v=simulate_extended(fe,dict(q,altitude_delta_ft=dh,tas_delta_kt=dv,pathway='HEFA_UCO',saf_fraction=.25),a)
        assert math.isfinite(v['scenario_fuel_kg'])
        print(ac,'OK / identité, distance, SAF, PCR et variante distincte')
    original=s.action('simulation',dict(live=True))
    assert original['metrics'][0][1]=='191,38 kg'
    for ref in REFERENCES:
        r=s.action('simulation',dict(live=True,baseline_id=ref['baseline_id'],altitude_delta_ft=0,tas_delta_kt=0,isa_delta_k=0,mass_scenario='MEDIUM',pathway='JET_A1',saf_fraction=0))
        assert r['mode']=='Calcul en direct'
    # Every newly exposed reference has already passed the physical baseline probe.
    # Re-run all as full four-case comparisons, including actual PCR when available.
    extended=[r for r in cat['references'] if r.get('origin')=='archive_experimental']
    for ref in extended:
        a=next(a for a in available if a['aircraft_type']==ref['aircraft_type'])
        x=simulate_extended(fe,request(a),a,ref)
        assert math.isclose(x['reference_fuel_kg'],x['scenario_fuel_kg'],rel_tol=1e-10)
    print('Références originales : 8/8 ; reconstructions :',len(extended),'/',len(extended))
    example=next((a for a in available if a['aircraft_type']=='B789'),available[0])
    a=s.action('simulation_custom',dict(request(example),pathway='HEFA_UCO',saf_fraction=.25))
    Path('test_personnalise_v7.pdf').write_bytes(s.pdf_bytes(a))
    ref=extended[0];a=s.action('simulation_archive',dict(request(next(a for a in available if a['aircraft_type']==ref['aircraft_type'])),baseline_id=ref['baseline_id']))
    Path('test_historique_v7.pdf').write_bytes(s.pdf_bytes(a))
    print('Tests moteur réel réussis. Audits CSV / JSON et 2 PDF générés. Pas de validation opérationnelle indépendante.')

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--live',action='store_true');args=parser.parse_args()
    if not unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(TestV7)).wasSuccessful():raise SystemExit(1)
    if args.live:live_test()
