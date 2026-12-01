"""Does Reactome already have this reaction? Compared by Reactome's defining attributes (from curator-tool-ws), against a
small fake Reactome graph."""
from curator_llm.models.reactome import (CatalystSpec, ComplexSpec, DefinedSetSpec, EwasSpec, ExistingRef,
                                         ModifiedResidueSpec, ReactionSpec, ReactomeDraft, SimpleEntitySpec)
from curator_llm.ports.events import AttrDef, EventRow, InstanceNode
from curator_llm.services.existing_events import find_existing

R = lambda *names: [AttrDef(n, 'all', True) for n in names]
V = lambda *names: [AttrDef(n, 'all', False) for n in names]
# as curator-tool-ws defines them (curation_schema_attributes.json)
DEFS = {'Reaction': R('catalystActivity', 'output', 'input', 'entityFunctionalStatus'),
        'BlackBoxEvent': R('output', 'input', 'entityFunctionalStatus'),
        'CatalystActivity': R('activity', 'physicalEntity', 'activeUnit'),
        'Complex': R('hasComponent', 'cellType'), 'DefinedSet': R('hasMember', 'cellType'),
        'EntityWithAccessionedSequence': R('compartment', 'hasModifiedResidue', 'referenceEntity', 'cellType')
        + V('startCoordinate', 'endCoordinate'),
        'SimpleEntity': R('referenceEntity', 'cellType', 'species', 'compartment'),
        'ModifiedResidue': V('coordinate') + R('psiMod', 'referenceSequence'),
        'ReferenceGeneProduct': V('identifier') + R('species', 'referenceDatabase')}


def N(i, cls, name='', ident='', values=None, **refs):
    return InstanceNode(i, cls, name or cls, '', ident, values or {},
                        {k: [(t, 1) if isinstance(t, int) else t for t in v] for k, v in refs.items()})


CYTOSOL, MOM = 70101, 7
REACTOME = {
    CYTOSOL: N(CYTOSOL, 'Compartment', 'cytosol'), MOM: N(MOM, 'Compartment', 'mitochondrial outer membrane'),
    100: N(100, 'ReferenceGeneProduct', 'UniProt:P0CG47 UBB', 'P0CG47'),
    101: N(101, 'ReferenceGeneProduct', 'UniProt:Q9BXM7 PINK1', 'Q9BXM7'),
    102: N(102, 'ReferenceGeneProduct', 'UniProt:O60260 PRKN', 'O60260'),
    103: N(103, 'ReferenceGeneProduct', 'UniProt:X1 OTHER', 'X1'),
    110: N(110, 'EntityWithAccessionedSequence', 'UB', referenceEntity=[100]),
    111: N(111, 'EntityWithAccessionedSequence', 'PINK1', referenceEntity=[101], values={'startCoordinate': [1]}),
    112: N(112, 'EntityWithAccessionedSequence', 'UB [mitochondrial outer membrane]', referenceEntity=[100], compartment=[MOM]),
    113: N(113, 'EntityWithAccessionedSequence', 'PRKN', referenceEntity=[102]),
    114: N(114, 'EntityWithAccessionedSequence', 'OTHER', referenceEntity=[103]),
    120: N(120, 'SimpleEntity', 'ATP'),
    130: N(130, 'CatalystActivity', 'activity of PINK1', physicalEntity=[111]),
    150: N(150, 'Disease', 'Parkinson disease'),
    # PINK1 phosphorylates ubiquitin, as the draft below has it
    9834945: N(9834945, 'Reaction', 'PINK1 phosphorylates Ub', input=[110, 120], output=[110], catalystActivity=[130]),
    # the same, with ubiquitin on the mitochondrial outer membrane
    9834946: N(9834946, 'Reaction', 'PINK1 phosphorylates Ub on the MOM', input=[112, 120], output=[112], catalystActivity=[130]),
    # the same molecules, a disease variant
    9834947: N(9834947, 'Reaction', 'PINK1 variant phosphorylates Ub', input=[110, 120], output=[110], catalystActivity=[130],
               entityFunctionalStatus=[150]),
    # ATP twice (a stoichiometry of 2 in the graph)
    9834948: N(9834948, 'Reaction', 'PINK1 phosphorylates Ub with 2 ATP', input=[110, (120, 2)], output=[110], catalystActivity=[130]),
    # bindings that share one input and nothing else
    200: N(200, 'Complex', 'PRKN:OTHER', hasComponent=[113, 114]),
    9000: N(9000, 'Reaction', 'PRKN binds OTHER', input=[113, 114], output=[200]),
    201: N(201, 'DefinedSet', 'PRKN/OTHER', hasMember=[113, 114]),
    202: N(202, 'Complex', 'UB:PRKN/OTHER', hasComponent=[110, 201]),
    9001: N(9001, 'Reaction', 'UB binds PRKN/OTHER', input=[110, 201], output=[202]),
}
row = lambda i, cls='Reaction': EventRow(i, REACTOME[i].display_name, f'R-HSA-{i}', cls)
EXISTING = row(9834945)


class FakeEvents:
    def __init__(self, citing=(), candidates=(), fail=False, nodes=None, defs=None, defs_fail=False):
        self.citing, self.candidates, self.fail, self.calls = list(citing), list(candidates), fail, []
        self.nodes, self.defs, self.defs_fail = dict(nodes or REACTOME), dict(defs or DEFS), defs_fail

    def events_citing(self, pmid):
        if self.fail:
            raise ConnectionError('graph down')
        return self.citing

    def candidate_events(self, cats, accs, limit=100):
        self.calls.append((cats, accs))
        return self.candidates

    def events_with_participants(self, ids, limit=50):
        return []

    def instance_nodes(self, ids, attributes):
        return {i: self.nodes[i] for i in ids if i in self.nodes}

    def defining(self, cls):
        if self.defs_fail:
            raise ConnectionError('ws down')
        return self.defs.get(cls, [])


def draft(**kw):
    d = ReactomeDraft()
    d.participants = {'pink1': EwasSpec(key='pink1', name='PINK1', uniprot='Q9BXM7'),
                      'ub': EwasSpec(key='ub', name='UB', uniprot='P0CG47'),
                      'atp': SimpleEntitySpec(key='atp', name='ATP'),
                      'prkn': EwasSpec(key='prkn', name='PRKN', uniprot='O60260')}
    d.reactions = [ReactionSpec(key='r0', name='PINK1 phosphorylates ubiquitin', inputs=['ub', 'atp'], outputs=['ub'],
                                catalyst=CatalystSpec(entity='pink1'), **kw)]
    return d


def test_identical_by_every_defining_attribute_is_the_same_reaction():
    m, issues = find_existing(draft(), '1', FakeEvents(citing=[EXISTING], candidates=[EXISTING]))
    assert [(x.db_id, x.level) for x in m] == [(9834945, 'same')] and m[0].cites_pmid and m[0].catalyst_match
    assert 'every defining attribute matches' in m[0].reasons
    codes = {i.code for i in issues}
    assert {'existing_reaction_match', 'paper_already_curated'} <= codes


def test_a_different_compartment_is_similar_and_says_where():
    m, issues = find_existing(draft(), None, FakeEvents(candidates=[row(9834946)]))
    assert m[0].level == 'similar' and m[0].score < 1
    assert any('differs in compartment (none here, mitochondrial outer membrane in Reactome)' in r for r in m[0].reasons)
    assert any('catalyst: identical' in r for r in m[0].reasons)


def test_a_modified_residue_makes_a_different_instance():
    d = draft()
    d.participants['pub'] = EwasSpec(key='pub', name='UB', uniprot='P0CG47',
                                     modifications=[ModifiedResidueSpec(psi_mod='MOD:00046', residue='S', coordinate=65)])
    d.reactions[0].outputs = ['pub']
    m, _ = find_existing(d, None, FakeEvents(candidates=[EXISTING]))
    assert m[0].level == 'similar'
    assert any('outputs: none identical, 1 the same molecules' in r and 'modified residues' in r for r in m[0].reasons)


def test_a_disease_variant_is_not_the_same_reaction():
    m, _ = find_existing(draft(), None, FakeEvents(candidates=[row(9834947)]))
    assert m[0].level == 'similar' and m[0].score <= 0.5
    assert any('disease variant' in r for r in m[0].reasons)


def test_stoichiometry_counts():
    d = draft()
    m, _ = find_existing(d, None, FakeEvents(candidates=[row(9834948)]))
    assert m[0].level == 'similar' and any('inputs: 1 of 2 identical' in r or 'only in Reactome: ATP' in r
                                           for r in m[0].reasons)
    d.reactions[0].inputs = ['ub', 'atp', 'atp']                                   # two ATP, as Reactome has it
    m, _ = find_existing(d, None, FakeEvents(candidates=[row(9834948)]))
    assert m[0].level == 'same'


def test_sharing_one_input_and_no_catalyst_is_not_similar_but_a_set_member_counts():
    d = draft()
    d.participants['cx'] = ComplexSpec(key='cx', name='PRKN:UB', components=['prkn', 'ub'])
    d.reactions = [ReactionSpec(key='r1', name='PRKN binds UB', inputs=['prkn', 'ub'], outputs=['cx'])]
    m, _ = find_existing(d, None, FakeEvents(candidates=[row(9000)]))
    assert m == []                                    # one shared input, and "no catalyst" on both sides proves nothing
    m, _ = find_existing(d, None, FakeEvents(candidates=[row(9001)]))
    assert m and m[0].level == 'similar'              # UB identical, PRKN is a member of Reactome's set PRKN/OTHER
    assert any('PRKN shares molecules with PRKN/OTHER' in r for r in m[0].reasons)


def test_without_the_defining_attributes_nothing_is_compared_but_the_paper_is_still_checked():
    m, issues = find_existing(draft(), '1', FakeEvents(citing=[EXISTING], candidates=[EXISTING], defs_fail=True))
    assert m == [] and {i.code for i in issues} == {'paper_already_curated', 'existing_check_unavailable'}

    class NoDefinitions:
        def events_citing(self, pmid):
            return [EXISTING]
    m, issues = find_existing(draft(), '1', NoDefinitions())
    assert m == [] and any('curator-tool-ws' in i.message for i in issues)


def test_graph_down_is_an_issue_not_an_error():
    m, issues = find_existing(draft(), '1', FakeEvents(fail=True))
    assert m == [] and issues[0].code == 'existing_check_unavailable'


def test_an_existing_reaction_is_not_checked_and_only_limits_the_check():
    d = draft(existing=ExistingRef(db_id=9834945, display_name='x', schema_class='Reaction'))
    assert find_existing(d, None, FakeEvents(candidates=[EXISTING]))[0] == []
    assert find_existing(draft(), None, FakeEvents(candidates=[EXISTING]), only=['other'])[0] == []


def test_a_mouse_reaction_and_its_inferred_human_reaction_are_both_compared():
    mmu = {**REACTOME,
           300: N(300, 'ReferenceGeneProduct', 'UniProt:Q99 Pink1', 'Q99'),
           301: N(301, 'EntityWithAccessionedSequence', 'Pink1', referenceEntity=[300]),
           302: N(302, 'CatalystActivity', 'activity of Pink1', physicalEntity=[301]),
           303: N(303, 'ReferenceGeneProduct', 'UniProt:P62 Ubb', 'P62'),
           304: N(304, 'EntityWithAccessionedSequence', 'Ubb', referenceEntity=[303]),
           9100: N(9100, 'Reaction', 'Pink1 phosphorylates Ubb', input=[304, 120], output=[304], catalystActivity=[302])}
    d = ReactomeDraft()
    mouse = lambda k, n, acc, human, hacc: EwasSpec(key=k, name=n, uniprot=acc, species='Mus musculus',
                                                    ortholog=EwasSpec(key=k, name=human, uniprot=hacc))
    d.participants = {'pink1': mouse('pink1', 'Pink1', 'Q99', 'PINK1', 'Q9BXM7'), 'ub': mouse('ub', 'Ubb', 'P62', 'UB', 'P0CG47'),
                      'atp': SimpleEntitySpec(key='atp', name='ATP')}
    d.reactions = [ReactionSpec(key='r0', name='Pink1 phosphorylates Ubb', inputs=['ub', 'atp'], outputs=['ub'],
                                catalyst=CatalystSpec(entity='pink1'))]
    m, issues = find_existing(d, None, FakeEvents(candidates=[EventRow(9100, 'Pink1 phosphorylates Ubb', 'R-MMU-9100', 'Reaction'), EXISTING], nodes=mmu))
    assert {(x.db_id, x.level) for x in m} == {(9100, 'same'), (9834945, 'same')}
    human = next(x for x in m if x.db_id == 9834945)
    assert human.reaction_key == 'r0' and human.reasons[0].startswith('the human reaction inferred from it')
    assert any(i.message.startswith('The human reaction inferred from "Pink1 phosphorylates Ubb" is already in Reactome')
               for i in issues)


def test_the_defining_attributes_are_read_from_ws_once_per_class():
    from curator_llm.adapters.ws_schema import WsDefiningAttributes

    class Http:
        calls = []

        def get(self, url, timeout=None, headers=None):
            self.calls.append((url, headers['Authorization']))
            ref = {'attributeClasses': [{'type': 'x.Compartment', 'valueTypeDatabaseObject': True}]}
            body = [{'name': 'compartment', 'definingType': 'ALL_DEFINING', 'properties': ref},
                    {'name': 'startCoordinate', 'definingType': 'ALL_DEFINING', 'properties': {'attributeClasses': [{'type': 'java.lang.Integer'}]}},
                    {'name': 'name', 'definingType': 'UNDEFINED', 'properties': {}}]

            class Resp:
                status_code, content = 200, b'x'
                def raise_for_status(self): pass
                def json(self): return body
            return Resp()
    http = Http()
    ws = WsDefiningAttributes('http://ws', lambda: 'tok', session=http)
    got = ws.defining('EntityWithAccessionedSequence')
    assert [(d.name, d.kind, d.reference) for d in got] == [('compartment', 'all', True), ('startCoordinate', 'all', False)]
    ws.defining('EntityWithAccessionedSequence')
    assert http.calls == [('http://ws/api/curation/getAttributes/EntityWithAccessionedSequence', 'Bearer tok')]


def test_the_service_reads_the_definitions_once_with_the_first_curators_token_and_saves_them(tmp_path):
    from fastapi.testclient import TestClient
    from curator_llm.adapters.reactome_events import DefiningEvents
    from curator_llm.adapters.sessions_memory import InMemorySessionStore
    from curator_llm.adapters.ws_schema import DefinitionsUnavailable, WsDefiningAttributes
    from curator_llm.api.app import create_app
    from tests.fakes.ports import FakeAuthProvider, SyncJobRunner
    from tests.test_edit_api import H, TOKENS

    class Http:
        def __init__(self):
            self.calls = []

        def get(self, url, timeout=None, headers=None):
            self.calls.append((url.rsplit('/', 1)[-1], headers['Authorization']))
            body = [{'name': 'input', 'definingType': 'ALL_DEFINING',
                     'properties': {'attributeClasses': [{'valueTypeDatabaseObject': True}]}}]

            class R:
                status_code, content = 200, b'x'
                def raise_for_status(self): pass
                def json(self): return body
            return R()
    http, cache = Http(), str(tmp_path / 'defs.json')
    defs = WsDefiningAttributes('http://ws', None, session=http, cache_file=cache, classes=['Reaction', 'Complex'])
    try:
        defs.defining('Reaction')                       # no token yet, no file: cannot read them
        assert False
    except DefinitionsUnavailable:
        pass
    events = DefiningEvents(FakeEvents(), defs)
    c = TestClient(create_app(FakeAuthProvider(TOKENS), InMemorySessionStore(), SyncJobRunner(), None, events=events))
    c.get('/api/llm/sessions', headers=H())
    c.get('/api/llm/sessions', headers=H())
    assert sorted(x[0] for x in http.calls) == ['Complex', 'Reaction'] and all(x[1].startswith('Bearer ') for x in http.calls)
    assert [d.name for d in events.defining('Reaction')] == ['input']
    # the command line, with no token: what the service saved
    later = WsDefiningAttributes('http://ws', None, session=Http(), cache_file=cache)
    assert [(d.name, d.kind, d.reference) for d in later.defining('Reaction')] == [('input', 'all', True)]
