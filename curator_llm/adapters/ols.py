"""EBI OLS4 client for exact-label ontology lookups (GO, ChEBI, PSI-MOD)."""
from typing import Dict, List

import requests

URL = 'https://www.ebi.ac.uk/ols4/api/search'


class OlsClient:
    def __init__(self, session=None, timeout: float = 20.0):
        self.http = session or requests
        self.timeout = timeout

    def search(self, name: str, ontology: str) -> List[Dict]:
        r = self.http.get(URL, params={'q': name, 'ontology': ontology, 'exact': 'true',
                                       'queryFields': 'label,synonym', 'rows': 5, 'obsoletes': 'false'},
                          timeout=self.timeout)
        r.raise_for_status()
        out = []
        for d in r.json().get('response', {}).get('docs', []):
            ident = d.get('obo_id') or d.get('short_form', '').replace('_', ':')
            if ident:
                out.append({'identifier': ident, 'label': d.get('label', '')})
        return out


V2 = 'https://www.ebi.ac.uk/ols4/api/v2/entities'
# where Reactome takes cell types from: the Cell Ontology, and for a few anatomical cell types UBERON
CELL_ONTOLOGIES = ('cl', 'uberon')


def _first(v):
    return (v[0] if isinstance(v, list) and v else v) or ''


def _definition(values) -> str:
    """The curated definition: OLS lists it as a 'reification' (it carries its sources), sometimes after a stray note."""
    values = values if isinstance(values, list) else [values] if values else []
    curated = [v.get('value') for v in values if isinstance(v, dict) and v.get('value')]
    plain = [v for v in values if isinstance(v, str)]
    return (curated or plain or [''])[0]


def _term(e: Dict) -> Dict:
    syn = e.get('synonym') or []
    return {'identifier': e.get('curie', ''), 'label': _first(e.get('label')), 'definition': _definition(e.get('definition')),
            'synonyms': [s if isinstance(s, str) else s.get('value', '') for s in (syn if isinstance(syn, list) else [syn])],
            'ontology': (e.get('ontologyId') or '').upper()}


def cell_type_terms(self, name: str, ontologies=CELL_ONTOLOGIES):
    """(the term whose label or synonym is exactly `name`, the Cell Ontology first; [up to 3 close terms]) for a cell
    type. Obsolete terms are left out."""
    close: List[Dict] = []
    for exact in (True, False):
        for onto in ontologies:
            # spaces as %20: OLS hangs on a query with '+' for spaces (what requests' params= would send)
            from urllib.parse import quote
            r = self.http.get(f'{V2}?search={quote(name)}&ontologyId={onto}&exactMatch={str(exact).lower()}'
                              f'&isObsolete=false&size=3', timeout=max(self.timeout, 45))   # OLS search: 1-25 s
            r.raise_for_status()
            hits = [_term(e) for e in r.json().get('elements', []) if str(e.get('isObsolete', 'False')).lower() != 'true'
                    and (e.get('curie') or '').upper().startswith(onto.upper() + ':')]
            if exact and hits:
                return hits[0], []
            if not exact:
                close += hits
    return None, close[:3]


OlsClient.cell_type_terms = cell_type_terms
