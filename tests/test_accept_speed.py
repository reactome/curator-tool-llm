"""Accepting an edit resolves again only what the edit changed: re-resolving a whole draft was ~45 UniProt and Neo4j round
trips (13 s with cold caches on a 23-reaction paper) for an edit that touched one entity."""
from curator_llm.adapters.sessions_memory import InMemorySessionStore
from curator_llm.models.reactome import EwasSpec, ExistingRef, ReactionSpec, ReactomeDraft
from curator_llm.models.session import Proposal, Session
from curator_llm.services.resolvers import Resolver
from curator_llm.services.session_service import SessionService, changed_keys
from tests.fakes.ports import FakeInstanceLookup, FakeUniProt

PM = ExistingRef(db_id=876, display_name='plasma membrane', schema_class='Compartment')


class CountingUniProt(FakeUniProt):
    def __init__(self):
        entry = lambda acc, gene: {'accession': acc, 'genes': [gene], 'names': [], 'reviewed': True, 'organism': 'Homo sapiens'}
        super().__init__({'P1': entry('P1', 'A'), 'P2': entry('P2', 'B'), 'P3': entry('P3', 'C')})
        self.fetched = []

    def fetch(self, accession):
        self.fetched.append(accession)
        return super().fetch(accession)


def draft():
    d = ReactomeDraft()
    d.participants = {'a': EwasSpec(key='a', name='A', uniprot='P1'), 'b': EwasSpec(key='b', name='B', uniprot='P2'),
                      'c': EwasSpec(key='c', name='C', uniprot='P3')}
    d.reactions = [ReactionSpec(key='r', name='A binds B', inputs=['a', 'b'], outputs=['c'])]
    return d


def test_the_resolver_resolves_only_the_keys_it_is_given():
    uniprot = CountingUniProt()
    d = draft()
    Resolver(FakeInstanceLookup([]), uniprot).resolve(d)
    assert sorted(uniprot.fetched) == ['P1', 'P2', 'P3']
    uniprot.fetched.clear()
    d.participants['b'].needs_resolution = ['uniprot-unchecked']          # left from before: kept as it was
    Resolver(FakeInstanceLookup([]), uniprot).resolve(d, participants={'a'}, reactions=set())
    assert uniprot.fetched == ['P1'] and d.participants['b'].needs_resolution == ['uniprot-unchecked']


def test_changed_keys_are_the_added_and_edited_ones():
    old, new = draft(), draft()
    new.participants['a'].compartment = PM
    new.participants['d'] = EwasSpec(key='d', name='D')
    new.reactions[0].name = 'A binds B tightly'
    assert changed_keys(old, new) == ({'a', 'd'}, {'r'})


def test_accepting_a_compartment_resolves_only_that_entity():
    uniprot = CountingUniProt()
    store = InMemorySessionStore()
    d = draft()
    Resolver(FakeInstanceLookup([]), uniprot).resolve(d)
    s = Session(owner='u', draft=d, status='ready')
    ops = [{'op': 'replace', 'path': '/participants/a/compartment', 'value': PM.model_dump()}]
    s.proposals.append(Proposal(id='p-1', ops=ops, actor='suggestions', reaction_keys=[], summary=['a: compartment']))
    store.save(s)
    uniprot.fetched.clear()
    svc = SessionService(store, None, None, resolver_factory=lambda: Resolver(FakeInstanceLookup([]), uniprot))
    out = svc.accept('u', s.id, 'p-1')
    assert uniprot.fetched == ['P1'] and out.draft.participants['a'].compartment.db_id == 876
