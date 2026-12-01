"""Experimental conditions, cell type, active units and fragments, read from each reaction's own quotes
(services/reaction_details.py), and how they reach Reactome's instances and the existing-reaction check."""
from curator_llm.models.evidence import Evidence
from curator_llm.models.reactome import (CatalystSpec, ComplexSpec, EwasSpec, ExistingRef, PathwaySpec, ReactionSpec,
                                         ReactomeDraft, RegulationSpec)
from curator_llm.ports.events import InstanceNode
from curator_llm.services.emitter import emit_user_instances
from curator_llm.services.existing_events import find_existing
from curator_llm.services.orthology import human_counterparts
from curator_llm.services.reaction_details import (ActiveUnit, CellTypeClaim, DetailsBatch, Fragment, QuoteContext,
                                                   ReactionDetails, add_details, context_sentence, prompt_for)
from curator_llm.services.resolvers import Resolver
from tests.fakes.ports import FakeInstanceLookup, FakeUniProt
from tests.test_existing_events import DEFS, REACTOME, FakeEvents, N

NEURON = {'dbId': 9000001, 'displayName': 'neuron', 'schemaClassName': 'CellType'}


class Model:
    def __init__(self, reply):
        self.reply, self.prompts = reply, []

    def with_structured_output(self, schema, method=None):
        return self

    def invoke(self, msgs, config=None):
        self.prompts.append(msgs[0].content[1]['text'])
        return self.reply


def draft():
    d = ReactomeDraft()
    d.participants = {'ptch1': EwasSpec(key='ptch1', name='Ptch1'), 'smurf1': EwasSpec(key='smurf1', name='Smurf1'),
                      'cx': ComplexSpec(key='cx', name='Ptch1:Smurf1', components=['ptch1', 'smurf1']),
                      'ub': EwasSpec(key='ub', name='Ub'), 'pub': EwasSpec(key='pub', name='Ptch1 fragment')}
    d.reactions = [ReactionSpec(key='r1', name='Smurf1 ubiquitinates Ptch1', inputs=['cx', 'ub'], outputs=['pub'],
                                catalyst=CatalystSpec(entity='cx'), evidence_ids=['e1', 'e2'],
                                regulations=[RegulationSpec(kind='positive', regulator='cx')]),
                   ReactionSpec(key='r2', name='Ptch1 binds Smurf1', inputs=['ptch1', 'smurf1'], outputs=['cx'],
                                evidence_ids=['e3'])]
    d.pathway = PathwaySpec(name='Hh', reactions=['r1', 'r2'])
    return d


EV = {'e1': Evidence(id='e1', quote='Ptch1 was ubiquitinated in primary cerebellar neurons treated with ShhN.'),
      'e2': Evidence(id='e2', quote='Co-immunoprecipitation in HEK293T cells.'),
      'e3': Evidence(id='e3', quote='FRET in MEFs.')}


def reply(**r1):
    base = dict(reaction='r1', contexts=[
        QuoteContext(quote='e1', system='primary cerebellar neurons', treatments=['ShhN'], assays=['ubiquitination assay']),
        QuoteContext(quote='e2', system='HEK293T cells', assays=['co-immunoprecipitation']),
        QuoteContext(quote='e3', system='should not be used: another reaction\'s quote')])
    base.update(r1)
    return DetailsBatch(reactions=[ReactionDetails(**base),
                                   ReactionDetails(reaction='r2', contexts=[QuoteContext(quote='e3', system='MEFs', assays=['FRET'])])])


def run(rep, lookup=None, ontology=None):
    d = draft()
    ev = {k: v.model_copy() for k, v in EV.items()}
    model = Model(rep)
    issues = add_details(d, ev, model, lookup, ontology)
    return d, ev, issues, model


def test_conditions_go_on_each_quote_and_into_one_sentence_for_the_summation():
    d, ev, _, model = run(reply())
    assert ev['e1'].cell_system == 'primary cerebellar neurons' and ev['e1'].treatments == ['ShhN']
    assert ev['e3'].cell_system == 'MEFs'                                     # r2's answer, not r1's misuse of e3
    r1 = d.reactions[0]
    assert r1.experimental_context == ('Shown by ubiquitination assay and co-immunoprecipitation in primary cerebellar '
                                       'neurons and HEK293T cells, with ShhN.')
    assert d.reactions[1].experimental_context == 'Shown by FRET in MEFs.'
    assert '[e1] Ptch1 was ubiquitinated' in model.prompts[0] and 'parts: ptch1=Ptch1, smurf1=Smurf1' in model.prompts[0]
    r1.summation = 'Smurf1 ubiquitinates Ptch1.'
    ui = emit_user_instances(d).user_instances['newInstances']
    summ = next(i for i in ui if i['schemaClassName'] == 'Summation' and 'Smurf1 ubiquitinates' in i['attributes']['text'])
    assert summ['attributes']['text'].endswith('neurons and HEK293T cells, with ShhN.')


def test_a_cell_type_from_reactome_makes_cell_type_specific_molecules_where_shared():
    claim = CellTypeClaim(quotes=['e1'], reason='shown in neurons', cell_type='neuron')
    d, _, issues, _ = run(reply(cell_type=claim), lookup=lambda n: NEURON if n == 'neuron' else None)
    r1, r2 = d.reactions
    P = d.participants
    # the complex is used by r2 as well (its output): r1 gets a neuron-specific copy; Ub and the fragment only by r1
    assert r1.inputs == ['cx_neuron', 'ub'] and r1.catalyst.entity == 'cx_neuron' and r2.outputs == ['cx']
    assert [c.db_id for c in P['cx_neuron'].cell_types] == [9000001] and P['cx'].cell_types == []
    assert [c.db_id for c in P['ub'].cell_types] == [9000001] and 'neurons' in P['ub'].cell_type_quote
    assert any(i.code == 'cell_type_from_paper' for i in issues)
    ui = emit_user_instances(d).user_instances['newInstances']
    ub = next(i for i in ui if i['displayName'] == 'Ub')
    assert ub['attributes']['cellType'] == [{'dbId': 9000001, 'displayName': 'neuron', 'schemaClassName': 'CellType'}]


NEURON_TERM = {'identifier': 'CL:0000540', 'label': 'neuron', 'definition': 'The basic cellular unit of nervous tissue.',
               'synonyms': ['nerve cell'], 'ontology': 'CL'}
CL_DB = ExistingRef(db_id=2473614, display_name='CL', schema_class='ReferenceDatabase')


class Ols:
    def __init__(self, term=None, close=()):
        self.term, self.close, self.asked = term, list(close), []

    def cell_type_terms(self, name):
        self.asked.append(name)
        return self.term, self.close


def test_a_cell_type_reactome_lacks_becomes_a_new_cell_type_from_the_cell_ontology():
    claim = CellTypeClaim(quotes=['e1'], reason='shown in neurons', cell_type='neuron')
    d = draft()
    ev = {k: v.model_copy() for k, v in EV.items()}
    issues = add_details(d, ev, Model(reply(cell_type=claim)), lambda n: None, Ols(NEURON_TERM), None,
                         lambda db: CL_DB if db == 'CL' else None)
    ub = d.participants['ub']
    assert ub.cell_types == [] and [t.identifier for t in ub.cell_type_terms] == ['CL:0000540']
    assert d.reactions[0].inputs == ['cx_neuron', 'ub']
    msg = next(i.message for i in issues if i.code == 'cell_type_from_paper')
    assert 'a new one is made from CL:0000540 (neuron)' in msg
    ui = emit_user_instances(d).user_instances['newInstances']
    cts = [i for i in ui if i['schemaClassName'] == 'CellType']
    assert len(cts) == 1                                                        # one CellType, used by every molecule
    a = cts[0]['attributes']
    assert (a['name'], a['identifier'], a['definition'], a['synonym']) == (
        ['neuron'], '0000540', 'The basic cellular unit of nervous tissue.', ['nerve cell'])
    assert a['referenceDatabase']['dbId'] == 2473614
    assert next(i for i in ui if i['displayName'] == 'Ub')['attributes']['cellType'][0]['dbId'] == cts[0]['dbId']


def test_a_term_reactome_has_under_another_name_is_found_by_its_id_and_no_term_is_an_issue():
    claim = CellTypeClaim(quotes=['e1'], reason='', cell_type='nerve cell')
    lookup = lambda n: NEURON if n == 'CL:0000540' else None           # Reactome's "neuron", not "nerve cell"
    d, _, issues, _ = run(reply(cell_type=claim), lookup=lookup, ontology=Ols(NEURON_TERM))
    assert [c.db_id for c in d.participants['ub'].cell_types] == [9000001] and not d.participants['ub'].cell_type_terms
    close = [{'identifier': 'CL:4023055', 'label': 'corticothalamic VAL/VM projecting neuron'}]
    d, _, issues, _ = run(reply(cell_type=claim), lookup=lambda n: None, ontology=Ols(None, close))
    msg = next(i.message for i in issues if i.code == 'cell_type_not_in_reactome')
    assert 'close: CL:4023055 corticothalamic' in msg and not d.participants['ub'].cell_type_terms


def test_ols_gives_the_curated_definition_and_sends_spaces_as_percent_20():
    from curator_llm.adapters.ols import OlsClient

    class Http:
        urls = []

        def get(self, url, timeout=None, params=None):
            self.urls.append(url)
            exact = 'exactMatch=true' in url and 'ontologyId=cl' in url
            els = [{'curie': 'CL:0000540', 'label': ['neuron', 'neuron'], 'synonym': ['nerve cell'], 'ontologyId': 'cl',
                    'isObsolete': 'False', 'definition': ['A stray note.', {'type': ['reification'],
                                                                             'value': 'The basic cellular unit.'}]}]

            class R:
                def raise_for_status(self): pass
                def json(self): return {'elements': els if exact else []}
            return R()
    http = Http()
    term, close = OlsClient(session=http).cell_type_terms('nerve cell')
    assert term == {'identifier': 'CL:0000540', 'label': 'neuron', 'definition': 'The basic cellular unit.',
                    'synonyms': ['nerve cell'], 'ontology': 'CL'}
    assert 'search=nerve%20cell' in http.urls[0] and '+' not in http.urls[0]


def test_claims_need_the_reactions_own_quotes_and_an_active_unit_must_be_a_part():
    claim = CellTypeClaim(quotes=['e3'], reason='', cell_type='neuron')          # e3 is r2's quote
    units = [ActiveUnit(entity='cx', quotes=['e2'], reason='Smurf1 is the E3', component='smurf1'),
             ActiveUnit(entity='cx', quotes=['e2'], reason='', component='ub')]   # not a part of cx
    d, _, issues, _ = run(reply(cell_type=claim, active_units=units), lookup=lambda n: NEURON)
    r1 = d.reactions[0]
    assert all(not p.cell_types for p in d.participants.values())
    assert r1.catalyst.active_unit == 'smurf1' and r1.regulations[0].active_unit == 'smurf1'
    assert any(i.code == 'active_unit_rejected' for i in issues)
    ui = emit_user_instances(d).user_instances['newInstances']
    smurf1 = next(i for i in ui if i['displayName'] == 'Smurf1')
    ca = next(i for i in ui if i['schemaClassName'] == 'CatalystActivity')
    reg = next(i for i in ui if i['schemaClassName'] == 'PositiveRegulation')
    assert ca['attributes']['activeUnit'][0]['dbId'] == smurf1['dbId'] == reg['attributes']['activeUnit'][0]['dbId']


def test_a_fragment_the_paper_describes_gets_its_residues():
    frag = [Fragment(participant='pub', quotes=['e1'], start=1, end=110), Fragment(participant='ub', quotes=['e1'], start=9, end=2)]
    d, _, issues, _ = run(reply(fragments=frag))
    p = d.participants['pub']
    assert (p.start_coordinate, p.end_coordinate, p.coordinates_source) == (1, 110, 'paper') and 'neurons' in p.coordinates_quote
    assert d.participants['ub'].start_coordinate is None                       # end before start: dropped
    assert any(i.code == 'fragment_from_paper' for i in issues)


def test_context_sentence_leaves_out_cited_work():
    from curator_llm.models.evidence import ClaimOrigin
    cited = Evidence(id='x', quote='q', claim_origin=ClaimOrigin.CITED, cell_system='HeLa', assays=['IP'])
    assert context_sentence([cited]) == ''


def test_a_whole_protein_spans_its_uniprot_sequence():
    d = ReactomeDraft()
    d.participants = {'p': EwasSpec(key='p', name='PTCH1', uniprot='Q13635'),
                      'f': EwasSpec(key='f', name='PTCH1', uniprot='Q13635', start_coordinate=1, end_coordinate=110,
                                    coordinates_source='paper')}
    entry = {'accession': 'Q13635', 'genes': ['PTCH1'], 'names': [], 'reviewed': True, 'organism': 'Homo sapiens',
             'length': 1447}
    Resolver(FakeInstanceLookup([]), FakeUniProt({'Q13635': entry})).resolve(d)
    assert (d.participants['p'].start_coordinate, d.participants['p'].end_coordinate) == (1, 1447)
    assert (d.participants['f'].start_coordinate, d.participants['f'].end_coordinate) == (1, 110)


def test_an_existing_instance_is_reused_only_with_the_same_cell_types():
    cyto = ExistingRef(db_id=70101, display_name='cytosol', schema_class='Compartment')
    neuron = ExistingRef(db_id=9000001, display_name='neuron', schema_class='CellType')

    class Lookup(FakeInstanceLookup):
        def instance_nodes(self, ids, atts):
            return {i: InstanceNode(i, 'EntityWithAccessionedSequence', refs={'cellType': [(9000001, 1)]} if i == 5 else {})
                    for i in ids}
    lookup = Lookup([{'dbId': 5, 'displayName': 'X [cytosol]', 'schemaClassName': 'EntityWithAccessionedSequence'}])
    d = ReactomeDraft()
    d.participants = {'a': EwasSpec(key='a', name='X', compartment=cyto),
                      'b': EwasSpec(key='b', name='X', compartment=cyto, cell_types=[neuron])}
    Resolver(lookup).match_existing(d)
    assert d.participants['a'].existing is None                       # Reactome's X [cytosol] is the neuron one
    assert d.participants['b'].existing.db_id == 5


def test_the_existing_check_compares_cell_type_coordinates_and_active_unit():
    nodes = {**REACTOME,
             100: N(100, 'ReferenceGeneProduct', 'UniProt:P0CG47 UBB', 'P0CG47', values={'sequenceLength': [229]}),
             110: N(110, 'EntityWithAccessionedSequence', 'UB', referenceEntity=[100],
                    values={'startCoordinate': [1], 'endCoordinate': [-1]}),
             131: N(131, 'CatalystActivity', 'activity of PINK1 (active unit)', physicalEntity=[111], activeUnit=[111]),
             9200: N(9200, 'Reaction', 'with active unit', input=[110, 120], output=[110], catalystActivity=[131])}
    from tests.test_existing_events import draft as base, row
    rows = lambda i, name: [__import__('curator_llm.ports.events', fromlist=['EventRow']).EventRow(i, name, f'R-HSA-{i}', 'Reaction')]
    d = base()
    ub = d.participants['ub']
    ub.start_coordinate, ub.end_coordinate, ub.coordinates_source = 1, 229, 'uniprot'     # = Reactome's 1..-1
    m, _ = find_existing(d, None, FakeEvents(candidates=rows(9834945, 'x'), nodes=nodes))
    assert m[0].level == 'same'
    m, _ = find_existing(d, None, FakeEvents(candidates=rows(9200, 'with active unit'), nodes=nodes))
    assert m[0].level == 'same' and any('active unit' in r for r in m[0].reasons)   # the draft names none
    ub.end_coordinate, ub.coordinates_source = 76, 'paper'                             # a fragment: not the same
    m, _ = find_existing(d, None, FakeEvents(candidates=rows(9834945, 'x'), nodes=nodes))
    assert m[0].level == 'similar' and any('residues' in r for r in m[0].reasons)
    d = base()
    d.participants['ub'].cell_types = [ExistingRef(db_id=9000001, display_name='neuron', schema_class='CellType')]
    nodes[9000001] = N(9000001, 'CellType', 'neuron')
    m, _ = find_existing(d, None, FakeEvents(candidates=rows(9834945, 'x'), nodes=nodes))
    assert m[0].level == 'similar' and any('cell type (neuron here, none in Reactome)' in r for r in m[0].reasons)


def test_the_human_counterpart_keeps_the_active_unit_and_cell_types():
    neuron = ExistingRef(db_id=9000001, display_name='neuron', schema_class='CellType')
    m = lambda k, n: EwasSpec(key=k, name=n, species='Mus musculus', cell_types=[neuron], ortholog=EwasSpec(key=k, name=n.upper()))
    d = ReactomeDraft()
    d.participants = {'a': m('a', 'Smurf1'), 'b': m('b', 'Ptch1'),
                      'cx': ComplexSpec(key='cx', name='Ptch1:Smurf1', components=['b', 'a'])}
    d.reactions = [ReactionSpec(key='r', name='Ptch1:Smurf1 acts on Ptch1', inputs=['b'], outputs=['b'],
                                catalyst=CatalystSpec(entity='cx', active_unit='a'))]
    out, _ = human_counterparts(d)
    h = next(r for r in out.reactions if r.key == 'r__human')
    assert h.catalyst.entity == 'cx__human' and h.catalyst.active_unit == 'a__human'
    from curator_llm.services.orthology import sync
    sync(d.participants['a'])
    assert [c.db_id for c in d.participants['a'].ortholog.cell_types] == [9000001]
