"""V9.1 presentation and compatibility tests (no live engine required)."""
import copy
import json
import tempfile
import threading
import unittest
from pathlib import Path
from urllib.request import Request, urlopen
from http.server import HTTPServer
from unittest.mock import patch

import server_v9 as v9
import server_v91 as v91
from analysis_v9 import History, csv_bytes
from test_simulation_v7 import fixture, request
from simulation_v8 import build_aircraft_catalog, simulate_extended


class V91Tests(unittest.TestCase):
    def test_numerical_identity_no_saf(self):
        fe, prop = fixture()
        p = next(x for x in build_aircraft_catalog(fe, prop, ['B789'])
                 if x['aircraft_type'] == 'B789')
        q = request(p, altitude_delta_ft=200, tas_delta_kt=2,
                    pathway='JET_A1', saf_fraction=0)
        raw = v9.enriched_view(simulate_extended(fe, q, p), 'Calcul expérimental en direct')
        before = copy.deepcopy(raw)
        new = v91.polish_result(raw)
        self.assertEqual(raw, before)
        for k in ('metrics', 'rows', 'chart', 'parameters', 'source', 'limits', 'report_id'):
            self.assertEqual(new[k], raw[k])
        for k in ('canonical_cases', 'series', 'display_rows', 'profile_pair',
                  'objectives', 'pcr_rows', 'effect_rows', 'sweep'):
            self.assertEqual(new['simulation_analysis'][k], raw['simulation_analysis'][k])
        self.assertIn('0 % SAF', new['description'])
        self.assertIn('Interprétation des écarts',
                      [x[0] for x in new['simulation_analysis']['interpretation']])
        self.assertEqual(csv_bytes(new), csv_bytes(raw))

    def test_recorded_original_thrust_explicit_only(self):
        raw = v9.action('simulation', {})
        new = v91.polish_result(raw)
        self.assertEqual(raw['metrics'], new['metrics'])
        self.assertEqual(raw['rows'], new['rows'])
        self.assertEqual(new['description'], raw['description'])
        self.assertEqual(new['parameters'][:-1], raw['parameters'])
        self.assertIn('Non disponible', new['parameters'][-1][1])
        self.assertTrue(v9.pdf_bytes(new).startswith(b'%PDF'))

    def test_old_snapshot_unchanged(self):
        raw = v9.action('simulation', {})
        raw['saved_at'] = '2026-12-23T22:00:00+00:00'
        self.assertEqual(v91.polish_result(raw), raw)

    def test_http_compatibility_history(self):
        with tempfile.TemporaryDirectory() as d, patch.object(v9, 'HISTORY', History(Path(d)/'history.json')), patch.object(v9, 'REPORTS', {}):
            old = v9.action('simulation', {})
            token = old['report_id']
            saved = v9.HISTORY.save(token, old)
            server = HTTPServer(('127.0.0.1', 0), v91.Handler)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            base = 'http://127.0.0.1:' + str(server.server_port)
            def get(p):
                with urlopen(base+p, timeout=10) as response: return response.read()
            def post(action, **kwargs):
                data=json.dumps(dict(action=action,**kwargs)).encode()
                with urlopen(Request(base+'/api/action',data=data,headers={'Content-Type':'application/json'}),timeout=10) as response:
                    return json.loads(response.read())
            try:
                self.assertIn(b'profileChart', get('/app.js'))
                self.assertIn(b'profile-shared', get('/style.css'))
                self.assertIn(b'.sim-tabs', get('/style-v9-base.css'))
                self.assertEqual(post('history_list')['items'][0],saved)
                self.assertTrue(get('/pdf/'+token).startswith(b'%PDF'))
                self.assertIn(b'AeroGuard V9', get('/csv/'+token))
                new = post('simulation')
                self.assertEqual(new['rows'],old['rows'])
                self.assertIn('Non disponible',new['parameters'][-1][1])
                new_token=new['report_id']
                new_saved=post('history_save',report_id=new_token)
                self.assertIn('Interprétation des écarts',[x[0] for x in new_saved['simulation_analysis']['interpretation']])
                v9.REPORTS.clear()
                self.assertEqual(len(post('history_list')['items']),2)
                self.assertTrue(get('/pdf/'+new_token).startswith(b'%PDF'))
                self.assertIn(b'AeroGuard V9',get('/csv/'+new_token))
                self.assertEqual(v9.HISTORY.read()[token],saved)
                self.assertEqual(post('co2',fuel=1000)['metrics'][1][1],'3 160,00 kg')
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=5)


if __name__ == '__main__':
    unittest.main(verbosity=2)
