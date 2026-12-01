"""Reactome's defining attributes, read from curator-tool-ws (GET api/curation/getAttributes/{class}), which takes them
from the curation schema: the attributes that decide whether two instances are the same (a Reaction: input, output,
catalystActivity, entityFunctionalStatus; an EWAS: referenceEntity, compartment, hasModifiedResidue, ...).

Whose token: ws answers only an authenticated request. The REST service needs no account of its own: the first curator
request it verifies hands its token to `prime`, which reads every class the comparison uses at once (an annotation job
runs longer than a ws access token lives, so nothing is read later with an old token). They are the schema's, fixed
while ws runs, so they are kept for the life of the process, and saved to `cache_file` each time they are read. The
command line, which has no curator token, reads that file (written by the service, or by an earlier run with a token);
with WS_USERNAME / WS_PASSWORD set it may log in itself (`token_getter`). The file is only ever written from ws, never
by hand."""
import json
import logging
import os
import threading
import time
from typing import Callable, Dict, Iterable, List, Optional

import requests

from curator_llm.ports.events import AttrDef

logger = logging.getLogger(__name__)
_KIND = {'ALL_DEFINING': 'all', 'ANY_DEFINING': 'any'}


class DefinitionsUnavailable(LookupError):
    pass


class WsDefiningAttributes:
    def __init__(self, base_url: str, token_getter: Optional[Callable[[], str]] = None, timeout: float = 15.0,
                 session=None, cache_file: Optional[str] = None, classes: Iterable[str] = ()):
        self.base = base_url.rstrip('/') + '/api/curation/getAttributes/'
        self.token_getter, self.timeout = token_getter, timeout
        self.http = session or requests
        self.cache_file = cache_file
        self.classes = list(classes)               # what `prime` reads (the classes the comparison uses)
        self._cache: Dict[str, List[AttrDef]] = {}
        self._lock = threading.Lock()
        self.primed = False                        # read from ws by this process (a file alone does not count)
        self._load()

    # ── reading ────────────────────────────────────────────────────────────────────────────────────────────────
    def _fetch(self, class_name: str, token: str) -> List[AttrDef]:
        r = self.http.get(self.base + class_name, timeout=self.timeout, headers={'Authorization': f'Bearer {token}'})
        if r.status_code in (400, 404):            # not a class ws knows: nothing is defining
            return []
        r.raise_for_status()
        out = []
        for a in (r.json() if r.content else None) or []:
            kind = _KIND.get(a.get('definingType'))
            if kind:
                classes = (a.get('properties') or {}).get('attributeClasses') or []
                out.append(AttrDef(a['name'], kind, any(c.get('valueTypeDatabaseObject') for c in classes)))
        return out

    def prime(self, token: str) -> bool:
        """Read every class the comparison uses with this (fresh) token, keep them and save the file. Once per process;
        True when they are now loaded."""
        if self.primed:
            return True
        with self._lock:
            if self.primed:
                return True
            got = {c: self._fetch(c, token) for c in self.classes}
            self._cache.update(got)
            self.primed = True
            self._save()
        logger.info('defining attributes of %d classes read from curator-tool-ws', len(got))
        return True

    def defining(self, class_name: str) -> List[AttrDef]:
        with self._lock:
            if class_name in self._cache:
                return self._cache[class_name]
        if self.token_getter is None:
            raise DefinitionsUnavailable(
                'Reactome\'s defining attributes have not been read from curator-tool-ws yet: they are read with the '
                'first curator request the service gets (the command line reads what the service saved, '
                f'{self.cache_file or "no file"}), or set WS_USERNAME / WS_PASSWORD')
        defs = self._fetch(class_name, self.token_getter())
        with self._lock:
            self._cache[class_name] = defs
        self._save()
        return defs

    # ── the file ───────────────────────────────────────────────────────────────────────────────────────────────
    def _load(self):
        if not self.cache_file or not os.path.exists(self.cache_file):
            return
        try:
            data = json.load(open(self.cache_file))
            self._cache = {c: [AttrDef(*a) for a in atts] for c, atts in data.get('classes', {}).items()}
        except Exception as e:
            logger.warning('could not read %s: %s', self.cache_file, e)

    def _save(self):
        if not self.cache_file:
            return
        try:
            os.makedirs(os.path.dirname(self.cache_file) or '.', exist_ok=True)
            tmp = self.cache_file + '.tmp'
            with open(tmp, 'w') as f:
                json.dump({'read_from': self.base, 'saved_at': time.strftime('%Y-%m-%dT%H:%M:%S'),
                           'classes': {c: [[a.name, a.kind, a.reference] for a in atts] for c, atts in self._cache.items()}},
                          f, indent=1)
            os.replace(tmp, self.cache_file)
        except Exception as e:
            logger.warning('could not save %s: %s', self.cache_file, e)
