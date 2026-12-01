from dataclasses import dataclass, field
from typing import List, Protocol


@dataclass
class EventRow:
    """An existing Reactome reaction-like event with the UniProt accessions of its participants
    (complex components and set members flattened; small molecules have no accession)."""
    db_id: int
    display_name: str
    st_id: str = ''
    schema_class: str = ''
    inputs: List[str] = field(default_factory=list)
    outputs: List[str] = field(default_factory=list)
    catalysts: List[str] = field(default_factory=list)


class EventLookup(Protocol):
    def events_citing(self, pmid: str) -> List[EventRow]:
        """Events whose literatureReference is this PMID: is the paper already curated?"""
        ...

    def candidate_events(self, catalyst_accessions: List[str], participant_accessions: List[str],
                         limit: int = 100) -> List[EventRow]:
        """Events catalysed by one of the accessions, or (when none given) sharing the most participants."""
        ...


@dataclass
class AttrDef:
    """One defining attribute of a Reactome class, as curator-tool-ws defines it (curation_schema_attributes)."""
    name: str
    kind: str = 'all'            # 'all' (ALL_DEFINING: every value must be the same) | 'any' (ANY_DEFINING)
    reference: bool = False      # its values are instances (matched by what they are), not plain values


@dataclass
class InstanceNode:
    """An instance as far as identity goes: its class, its plain attribute values and its references (target dbId and
    count: the graph keeps a repeated input or component as one relationship with a stoichiometry)."""
    db_id: int
    schema_class: str
    display_name: str = ''
    st_id: str = ''
    identifier: str = ''
    values: dict = field(default_factory=dict)       # attribute -> list of plain values
    refs: dict = field(default_factory=dict)         # attribute -> list of (dbId, count)


class DefiningEventLookup(EventLookup, Protocol):
    """An EventLookup that can also compare by Reactome's defining attributes."""

    def defining(self, class_name: str) -> List[AttrDef]:
        """The defining attributes of a class (from curator-tool-ws)."""
        ...

    def instance_nodes(self, db_ids: List[int], attributes: List[str]) -> dict:
        """{dbId: InstanceNode} for existing instances, with references for these attribute names only."""
        ...

    def events_with_participants(self, db_ids: List[int], limit: int = 50) -> List[EventRow]:
        """Events that have one of these instances as an input or output."""
        ...
