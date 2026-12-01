"""The EventLookup the existing-reaction check uses: Reactome's events and instances from the Neo4j graph, and the
defining attributes (which attributes decide that two instances are the same) from curator-tool-ws."""
import os
from typing import List

from curator_llm.ports.events import AttrDef


class DefiningEvents:
    def __init__(self, graph, definitions):
        self.graph, self.definitions = graph, definitions

    def events_citing(self, pmid: str):
        return self.graph.events_citing(pmid)

    def candidate_events(self, catalyst_accessions, participant_accessions, limit: int = 100):
        return self.graph.candidate_events(catalyst_accessions, participant_accessions, limit)

    def events_with_participants(self, db_ids, limit: int = 50):
        return self.graph.events_with_participants(db_ids, limit)

    def instance_nodes(self, db_ids, attributes):
        return self.graph.instance_nodes(db_ids, attributes)

    def defining(self, class_name: str) -> List[AttrDef]:
        return self.definitions.defining(class_name)

    @property
    def primed(self) -> bool:
        return getattr(self.definitions, 'primed', True)

    def prime(self, token: str) -> bool:
        """Read the defining attributes from curator-tool-ws with a curator's token (the REST service, on the first
        request it verifies)."""
        prime = getattr(self.definitions, 'prime', None)
        return prime(token) if prime else True


def build_events(graph):
    """The graph with ws's defining attributes. The service reads them with the token of the curator who calls it
    (`prime`, from the API's authentication); the command line reads what the service saved
    (WS_DEFINITIONS_FILE, default data/ws_defining_attributes.json), or logs in itself when WS_USERNAME / WS_PASSWORD
    are set."""
    from curator_llm.adapters.ws_schema import WsDefiningAttributes
    from curator_llm.services.defining_compare import STRUCTURAL
    base = os.getenv('WS_BASE_URL', 'http://localhost:9090')
    user, pwd = os.getenv('WS_USERNAME'), os.getenv('WS_PASSWORD')
    token_getter = None
    if user and pwd:
        from curator_llm.adapters.ws_login import WsLoginTokenGetter
        token_getter = WsLoginTokenGetter(base, user, pwd)
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
    cache = os.getenv('WS_DEFINITIONS_FILE', os.path.join(root, 'data', 'ws_defining_attributes.json'))
    return DefiningEvents(graph, WsDefiningAttributes(base, token_getter, cache_file=cache, classes=sorted(STRUCTURAL)))
