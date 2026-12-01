"""Reactome's defining attributes, read from curator-tool-ws (GET api/curation/getAttributes/{class}), which takes them
from the curation schema: the attributes that decide whether two instances are the same (a Reaction: input, output,
catalystActivity, entityFunctionalStatus; an EWAS: referenceEntity, compartment, hasModifiedResidue, ...). Read once
per class per process, so the rules are ws's, never a copy that can drift."""
import threading
from typing import Dict, List

import requests

from curator_llm.ports.events import AttrDef

_KIND = {'ALL_DEFINING': 'all', 'ANY_DEFINING': 'any'}


class WsDefiningAttributes:
    def __init__(self, base_url: str, token_getter, timeout: float = 15.0, session=None):
        self.base = base_url.rstrip('/') + '/api/curation/getAttributes/'
        self.token_getter, self.timeout = token_getter, timeout
        self.http = session or requests
        self._cache: Dict[str, List[AttrDef]] = {}
        self._lock = threading.Lock()

    def defining(self, class_name: str) -> List[AttrDef]:
        with self._lock:
            if class_name in self._cache:
                return self._cache[class_name]
        r = self.http.get(self.base + class_name, timeout=self.timeout,
                          headers={'Authorization': f'Bearer {self.token_getter()}'})
        r.raise_for_status()
        out = []
        for a in (r.json() if r.content else None) or []:
            kind = _KIND.get(a.get('definingType'))
            if kind:
                classes = (a.get('properties') or {}).get('attributeClasses') or []
                out.append(AttrDef(a['name'], kind, any(c.get('valueTypeDatabaseObject') for c in classes)))
        with self._lock:
            self._cache[class_name] = out
        return out
