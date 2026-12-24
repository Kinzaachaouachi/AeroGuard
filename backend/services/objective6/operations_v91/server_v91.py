"""V9.1 presentation-only entry point. Reuses the unchanged V9 application."""
from copy import deepcopy
from urllib.parse import urlparse
from http.server import HTTPServer
import sys
import threading
import webbrowser

import server_v9 as v9


def polish_result(original):
    """Edit only the presentation of a NEW calculated result.

    Saved V9 snapshots, canonical cases, sweep, effects, chart values and
    all scientific checks stay unchanged. No inferred physical values.
    """
    r = deepcopy(original)
    a = r.get('simulation_analysis', {})
    if not a.get('canonical_cases') or r.get('saved_at'):
        return r
    no_saf = a.get('focus', '').startswith(
        ('Aucun SAF :', 'Aucun paramètre ni mélange modifié :'))
    if no_saf:
        r['description'] = r['description'].replace(
            'Profil + SAF :', 'Profil modifié (Jet A-1, 0 % SAF) :')
    for row in a.get('interpretation', []):
        if row[0] == 'Ce que signifie le gain':
            row[0] = 'Interprétation des écarts'
            row[1] = row[1].replace('Le gain n’est pas attribuable',
                                    'L’écart n’est pas attribuable')
    if not any(row[0].startswith('Ratio de poussée') for row in r['parameters']):
        r['parameters'].append(['Ratio de poussée (référence / variante)',
                                'Non disponible dans ce résultat SO5-A'])
    return r


class Handler(v9.Handler):
    def do_GET(self):
        path = urlparse(self.path).path
        files = {
            '/app.js': ('web/app_v91.js', 'application/javascript; charset=utf-8'),
            '/style.css': ('web/style_v91.css', 'text/css; charset=utf-8'),
            '/style-v9-base.css': ('web/style_v9.css', 'text/css; charset=utf-8'),
        }
        if path in files:
            filename, content_type = files[path]
            return self.send_data((v9.ROOT / filename).read_bytes(), content_type)
        return super().do_GET()

    def js(self, x, code=200):
        # V9's original request handling, origin checks and error paths stay intact.
        # Only new single simulation results are polished before display/explicit save.
        if (code == 200 and urlparse(self.path).path == '/api/action'
                and isinstance(x, dict) and x.get('report_id') in v9.REPORTS
                and x.get('simulation_analysis', {}).get('canonical_cases')
                and not x.get('saved_at')):
            x = polish_result(x)
            v9.REPORTS[x['report_id']] = x
        return super().js(x, code)


if __name__ == '__main__':
    url = 'http://127.0.0.1:8765'
    server = HTTPServer(('127.0.0.1', 8765), Handler)
    print('AeroGuard V9.1 — moteur V9 inchangé : ' + url, flush=True)
    if '--no-browser' not in sys.argv:
        threading.Timer(.6, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.server_close()
