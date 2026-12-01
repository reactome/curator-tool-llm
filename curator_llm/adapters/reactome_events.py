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


def build_events(graph):
    """The graph with ws's defining attributes, logging in to curator-tool-ws with the service account (WS_BASE_URL,
    WS_USERNAME, WS_PASSWORD), for the service's background jobs and the command line alike. Without the account: the
    graph alone, and the check reports that it could not compare."""
    user, pwd = os.getenv('WS_USERNAME'), os.getenv('WS_PASSWORD')
    if not (user and pwd):
        return graph
    from curator_llm.adapters.ws_login import WsLoginTokenGetter
    from curator_llm.adapters.ws_schema import WsDefiningAttributes
    base = os.getenv('WS_BASE_URL', 'http://localhost:9090')
    return DefiningEvents(graph, WsDefiningAttributes(base, WsLoginTokenGetter(base, user, pwd)))
