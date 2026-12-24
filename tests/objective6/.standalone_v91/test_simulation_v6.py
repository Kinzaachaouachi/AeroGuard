"""Tests V6. Default tests use a stub ONLY for call/logic verification.
--live runs extra checks using the real installed SO5-A engine on the PC.
"""
import argparse
import math
import unittest
from types import SimpleNamespace
from pathlib import Path
import pandas as pd
import server_v6 as s
from simulation_v6 import REFERENCES,simulate_personalized,custom_limits

P=dict(aircraft_type='A319',distance_km=100,altitude_ft=36000,tas_kt=450,
       mass_kg=58150,isa_k=0,altitude_delta_ft=0,tas_delta_kt=0,
       pathway='JET_A1',saf_fraction=0,live=True)

def stub():
    # Artificial values in tests only; no fallback or production path imports this test.
    refs=pd.DataFrame([dict(baseline_id='TEST_CONST',aircraft_type='A319',
        aircraft_ceiling_m=12500,aircraft_maximum_mach=.82,aircraft_vmo_kt=340,
        aircraft_oew_kg=40000,aircraft_mtow_kg=75000)]).set_index('baseline_id')
    masses=pd.DataFrame([dict(baseline_id='TEST_CONST',scenario_mass_kg=m) for m in (50000,65000)])
    def compare(a,b,pathway,fraction):
        cases={k:dict(fuel_kg=x,lifecycle_co2e_kg=x*factor,fuel_cost_usd=x*price)
               for k,x,factor,price in [('REFERENCE',a,4,1),('FLIGHT_ONLY',b,4,1),
                   ('SAF_ONLY',a,4-fraction,1+fraction),('FLIGHT_AND_SAF',b,4-fraction,1+fraction)]}
        e=cases['REFERENCE']['lifecycle_co2e_kg']-cases['FLIGHT_AND_SAF']['lifecycle_co2e_kg']
        return dict(situations=cases,combined_abatement_kg=e,combined_reduction_pct=e/(a*4)*100,
            incremental_cost_usd=cases['FLIGHT_AND_SAF']['fuel_cost_usd']-a,fuel_pathway=pathway,saf_fraction=fraction)
    return SimpleNamespace(REFERENCES=refs,MASS_OPTIONS=masses,FUELS=pd.DataFrame(index=['JET_A1','HEFA_UCO']),
        scalar=float,MS_PER_KT=1852/3600,
        reconstruct_atmosphere=lambda h,v,isa:dict(temperature_k=220+isa,pressure_pa=24000,density_kgm3=.4,mach=v/300,cas_kt=v*.9),
        effective_isa_deviation=lambda h,t:t-220,
        Drag=lambda a:SimpleNamespace(clean=lambda **kw:80000),
        Thrust=lambda a:SimpleNamespace(cruise=lambda **kw:100000),
        FuelFlow=lambda a:SimpleNamespace(enroute=lambda **kw:1+kw['tas']/1000),
        compare_fuels=compare,ENGINE_EFFICIENCY=.3,
        evaluate_contrail_conditions=lambda T,q,p,eff:pd.DataFrame([
            dict(sac=1,issr=int(x>.0001),pcr=int(x>.0001),rhi_pct=120 if x>.0001 else 40,weather_screen_passed=x<.001)
            for x in q]))

class TestV6(unittest.TestCase):
    def test_catalog(self):
        self.assertEqual(len(REFERENCES),8)
        self.assertEqual(len({r['baseline_id'] for r in REFERENCES}),8)
        self.assertEqual({r['aircraft_type'] for r in REFERENCES},{'A319','A320','A20N','A332'})
    def test_historical_archive(self):
        r=s.action('simulation',{})
        self.assertEqual(r['mode'],'Résultat enregistré')
        self.assertEqual(r['metrics'][0][1],'191,38 kg')
        self.assertEqual(r['metrics'][2][1],'163,30 kg')
        self.assertEqual(r['metrics'][3][1],'22,03 %')
        self.assertTrue(s.pdf_bytes(r).startswith(b'%PDF'))
        with self.assertRaises(ValueError):s.action('simulation',{'baseline_id':'BASE_0007'})
    def test_custom_no_history_same_profile(self):
        r=simulate_personalized(stub(),P)
        self.assertIsNone(r['baseline_id'])
        self.assertFalse(r['pcr_evaluated'])
        self.assertAlmostEqual(r['reference_fuel_kg'],r['scenario_fuel_kg'])
        self.assertAlmostEqual(r['duration_min'],100/(450*1.852)*60)
        self.assertEqual(r['fuel_savings_pct'],0)
        self.assertTrue(s.pdf_bytes(s.sim_view(r,'Calcul expérimental en direct')).startswith(b'%PDF'))
    def test_varied_inputs(self):
        a=simulate_personalized(stub(),P)
        b=simulate_personalized(stub(),dict(P,distance_km=200,altitude_delta_ft=500,tas_delta_kt=5,pathway='HEFA_UCO',saf_fraction=.25))
        self.assertAlmostEqual(b['reference_fuel_kg'],2*a['reference_fuel_kg'])
        self.assertNotEqual(b['reference_fuel_kg'],b['scenario_fuel_kg'])
        self.assertEqual(b['altitude_ft'],36500)
    def test_invalid_requests(self):
        for invalid in [dict(distance_km=0),dict(distance_km=float('nan')),dict(mass_kg=1),dict(aircraft_type='A380'),dict(saf_fraction=.6),dict(saf_fraction=.1),dict(altitude_ft=41000,altitude_delta_ft=500),dict(tas_kt=500,tas_delta_kt=5),dict(pathway='UNKNOWN')]:
            with self.subTest(invalid=invalid),self.assertRaises(ValueError):
                simulate_personalized(stub(),dict(P,**invalid))
    def test_thrust_rejection(self):
        fe=stub();fe.Thrust=lambda a:SimpleNamespace(cruise=lambda **kw:1000)
        with self.assertRaisesRegex(ValueError,'poussée requise'):simulate_personalized(fe,P)
    def test_no_recorded_custom(self):
        with self.assertRaisesRegex(ValueError,'exige un calcul'):s.action('simulation_custom',dict(P,live=False))
    def test_limits(self):
        self.assertEqual(custom_limits(stub(),'A319')['min_mass_kg'],50000)
    def test_PCR_not_invented(self):
        r=s.sim_view(simulate_personalized(stub(),P),'Calcul expérimental en direct')
        self.assertIn('PCR non évalué',r['simulation_analysis']['pcr_note'])
        self.assertEqual(r['simulation_analysis']['pcr_rows'][0][1:],['Non évaluées','Non évaluées'])

    def test_optional_pcr_blank(self):
        a=simulate_personalized(stub(),P)
        b=simulate_personalized(stub(),dict(P,humidity_gkg=''))
        self.assertEqual(a,b)
    def test_pcr_valid_and_humidity_units(self):
        fe=stub();calls=[];fn=fe.evaluate_contrail_conditions
        def capture(t,q,p,eff):
            calls.append((t,q,p,eff));return fn(t,q,p,eff)
        fe.evaluate_contrail_conditions=capture
        a=simulate_personalized(fe,P)
        b=simulate_personalized(fe,dict(P,humidity_gkg=.2))
        self.assertEqual(calls[0][1],[.0002,.0002])
        self.assertTrue(b['pcr_evaluated'])
        self.assertEqual(b['conventional_fuel_contrail_screen']['reference_pcr'],1)
        self.assertEqual(a['scenario_fuel_kg'],b['scenario_fuel_kg'])
        self.assertIn('g de vapeur',s.sim_view(b,'Calcul expérimental en direct')['simulation_analysis']['pcr_note'])
    def test_pcr_rejected_not_negative(self):
        a=simulate_personalized(stub(),dict(P,humidity_gkg=2))
        self.assertFalse(a['pcr_evaluated'])
        screen=a['conventional_fuel_contrail_screen']
        self.assertIsNone(screen['reference_pcr'])
        self.assertIsNone(screen['scenario_pcr'])
        self.assertIn('rejeté',s.sim_view(a,'Calcul expérimental en direct')['simulation_analysis']['pcr_note'])
    def test_pcr_bad_input(self):
        for q in (-.01,6,'NaN',True):
            with self.assertRaises(ValueError):
                simulate_personalized(stub(),dict(P,humidity_gkg=q))
    def test_four_cases_comparison(self):
        r=s.action('simulation',{})
        self.assertEqual(len(r['rows']),4)
        self.assertEqual(len(r['columns']),6)
        self.assertEqual(r['rows'][0][-2:],['0,00 %','0,00 $'])
        self.assertEqual(r['rows'][-1][-2:],['-22,03 %','+15,93 $'])
        self.assertIn('HEFA – huiles usagées',str(r['parameters']))
    def test_mass_interpretation(self):
        import copy
        data=copy.deepcopy(s.D['simulation']);data['assumed_mass_kg']=49475
        r=s.sim_view(data,'Calcul en direct')
        self.assertIn('58 150 / 49 475 kg',str(r['parameters']))
        self.assertIn('n’est pas attribuable',str(r['simulation_analysis']))
    def test_historical_invalid(self):
        for params in [dict(tas_delta_kt=100),dict(altitude_delta_ft=-3000),dict(pathway='JET_A1',saf_fraction=.25),dict(baseline_id='UNKNOWN')]:
            with self.assertRaises(ValueError):s.action('simulation',params)
    def test_pcr_partial(self):
        fe=stub()
        fe.evaluate_contrail_conditions=lambda *args:pd.DataFrame([
            dict(sac=1,issr=0,pcr=0,rhi_pct=90,weather_screen_passed=True),
            dict(sac=1,issr=1,pcr=1,rhi_pct=120,weather_screen_passed=False)])
        r=simulate_personalized(fe,dict(P,humidity_gkg=.2))
        self.assertFalse(r['pcr_evaluated'])
        self.assertEqual(r['conventional_fuel_contrail_screen']['reference_pcr'],0)
        self.assertIsNone(r['conventional_fuel_contrail_screen']['scenario_pcr'])

def real_test():
    fe=s.engine().flight_engine
    print('Moteur réel :',fe.__file__)
    print('Bornes réelles A319 :',custom_limits(fe,'A319'))
    # Test numerical parity with archived reference for the original historical mode.
    h=s.action('simulation',dict(live=True))
    assert h['metrics'][0][1]=='191,38 kg',h['metrics']
    # Two independent synthetic profiles; identity and distance scaling.
    a=simulate_personalized(fe,P)
    assert math.isclose(a['reference_fuel_kg'],a['scenario_fuel_kg'],rel_tol=1e-10)
    assert math.isclose(a['fuel_savings_pct'],0,abs_tol=1e-9)
    b=simulate_personalized(fe,dict(P,distance_km=200))
    assert math.isclose(b['scenario_fuel_kg'],a['scenario_fuel_kg']*2,rel_tol=1e-9)
    c=simulate_personalized(fe,dict(P,altitude_delta_ft=500,tas_delta_kt=5,pathway='HEFA_UCO',saf_fraction=.25))
    assert c['baseline_id'] is None and not c['pcr_evaluated']
    assert all(math.isfinite(c[k]) for k in ('reference_fuel_kg','scenario_fuel_kg','fuel_savings_pct'))
    assert abs(c['scenario_fuel_kg']-c['reference_fuel_kg'])>1e-9
    r=s.sim_view(c,'Calcul expérimental en direct')
    Path('test_personnalise_v6.pdf').write_bytes(s.pdf_bytes(r))
    print('Contrôles étendus sur les 8 références historiques...')
    for ref in REFERENCES:
        result=s.action('simulation',dict(live=True,baseline_id=ref['baseline_id'],altitude_delta_ft=0,tas_delta_kt=0,isa_delta_k=0,mass_scenario='MEDIUM',pathway='JET_A1',saf_fraction=0))
        assert result['mode']=='Calcul en direct'
        print(ref['baseline_id'],ref['aircraft_type'],'OK')
    print('Contrôles personnalisés par type d’appareil...')
    from simulation_v6 import MASS_ASSUMPTIONS
    tested=0
    for ac,masses in MASS_ASSUMPTIONS.items():
        # Multiple exploratory profiles; a physical rejection is a legitimate result.
        success=0
        for alt,speed in [(34000,450),(36000,460),(38000,470)]:
            req=dict(P,aircraft_type=ac,mass_kg=masses['MEDIUM'],altitude_ft=alt,tas_kt=speed,humidity_gkg=.05)
            try:x=simulate_personalized(fe,req)
            except ValueError as exc:
                if any(word in str(exc) for word in ('plafond','Mach','CAS','poussée requise')):
                    print(ac,alt,speed,'REFUS PHYSIQUE :',exc);continue
                raise
            assert math.isclose(x['scenario_fuel_kg'],x['reference_fuel_kg'],rel_tol=1e-10)
            screen=x['conventional_fuel_contrail_screen']
            assert 'reference_pcr' in screen and 'scenario_pcr' in screen
            for side in ('reference','scenario'):
                a=screen[side]
                if a['valid']:assert a['pcr']==int(bool(a['sac'] and a['issr']))
                else:assert a['pcr'] is None
            success+=1;tested+=1
            print(ac,alt,speed,'OK / PCR',screen['reference_pcr'],screen['scenario_pcr'])
        assert success>0,'Aucun profil accepté pour '+ac
    print('Profils personnalisés acceptés :',tested)
    # Check absence of humidity is distinct from a dry atmosphere. No change to fuel.
    dry=simulate_personalized(fe,dict(P,humidity_gkg=0))
    assert math.isclose(dry['scenario_fuel_kg'],simulate_personalized(fe,P)['scenario_fuel_kg'],rel_tol=1e-10)
    assert 'humidity_gkg' in dry['conventional_fuel_contrail_screen']
    for bad in [dict(distance_km=49),dict(humidity_gkg=6),dict(mass_kg=1),dict(altitude_ft=41000,altitude_delta_ft=2000)]:
        try:simulate_personalized(fe,dict(P,**bad))
        except ValueError as exc:print('Rejet attendu :',exc)
        else:raise AssertionError('Paramètres invalides acceptés')
    with_humidity=simulate_personalized(fe,dict(P,humidity_gkg=.05,altitude_delta_ft=500,tas_delta_kt=5,pathway='HEFA_UCO',saf_fraction=.25))
    Path('test_pcr_v6.pdf').write_bytes(s.pdf_bytes(s.sim_view(with_humidity,'Calcul expérimental en direct')))
    print('Tests moteur réel : réussis. Rapport test_personnalise_v6.pdf généré localement.')
    print(r['description'])
    print('Ces tests de cohérence ne sont pas une validation opérationnelle ou scientifique indépendante.')

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--live',action='store_true');args=ap.parse_args()
    suite=unittest.defaultTestLoader.loadTestsFromTestCase(TestV6)
    if not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():raise SystemExit(1)
    if args.live:real_test()
