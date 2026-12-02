"""A paper whose experiments are in a model organism (Yue et al. 2014, PMID 24925320: Smurf1/2 ubiquitinate Ptch1 in
mouse cells). Reactome curates the mouse reaction with mouse proteins and a human reaction inferredFrom it; only the
human one goes into the pathway. The draft holds the mouse molecules, each with its human counterpart; the emitter
derives the human reactions."""
from curator_llm.models.evidence import Evidence
from curator_llm.models.reactome import (CatalystSpec, ComplexSpec, EwasSpec, ExistingRef, ModifiedResidueSpec,
                                         PathwaySpec, ReactionSpec, ReactomeDraft, SimpleEntitySpec)
from curator_llm.services import qa
from curator_llm.services.draft_builder import DraftExtraction, LlmEntity, LlmReaction, _items, assemble, build_prompt
from curator_llm.services.emitter import emit_user_instances
from curator_llm.services.orthology import human_counterparts, reaction_organism
from curator_llm.services.resolvers import Resolver
from tests.fakes.ports import FakeInstanceLookup, FakeUniProt

MMU = {'dbId': 48892, 'displayName': 'Mus musculus', 'schemaClassName': 'Species', 'taxId': '10090'}
MMU_REF = ExistingRef(db_id=48892, display_name='Mus musculus', schema_class='Species')
_ENTRY = lambda acc, gene, org: {'accession': acc, 'genes': [gene], 'names': [], 'reviewed': True, 'organism': org}
UNIPROT = FakeUniProt({'Q9CUN6': _ENTRY('Q9CUN6', 'Smurf1', 'Mus musculus'),
                       'Q9HCE7': _ENTRY('Q9HCE7', 'SMURF1', 'Homo sapiens'),
                       'Q61115': _ENTRY('Q61115', 'Ptch1', 'Mus musculus'),
                       'Q13635': _ENTRY('Q13635', 'PTCH1', 'Homo sapiens')})


class GraphLookup(FakeInstanceLookup):
    def find_species(self, name):
        return MMU if name.lower() in ('mus musculus', 'mouse') else None

    def find_accession(self, name, species):
        self.calls.append(('accession', name, species))
        return {('smurf1', 'Mus musculus'): 'Q9CUN6', ('ptch1', 'Mus musculus'): 'Q61115'}.get((name.lower(), species))

    def find_human_accession(self, name):
        return {'SMURF1': 'Q9HCE7', 'PTCH1': 'Q13635'}.get(name)


def test_the_draft_step_sees_the_experimental_organism_and_keeps_mouse_molecules_with_their_human_ortholog():
    record = {'source': 'PMID:24925320', 'annotation_result': {
        'name': 'Smurf1 ubiquitinates Ptch1', 'evidence': ['q1', 'q2'],
        'evidence_details': {'q1': {'experimental_species': 'mouse'}, 'q2': {'experimental_species': 'Mus musculus'}}}}
    assert _items([record])[0]['experimental_species'] == ['Mus musculus']
    assert 'human_ortholog' in build_prompt('PTCH1', [record], None) and 'MODEL ORGANISMS' in build_prompt('PTCH1', [], None)
    ex = DraftExtraction(entities=[
        LlmEntity(key='smurf1', kind='protein', name='Smurf1', species='mouse', human_ortholog='SMURF1'),
        LlmEntity(key='ptch1_gene', kind='gene', name='Ptch1 gene', species='Mus musculus', human_ortholog='PTCH1'),
        LlmEntity(key='lana', kind='protein', name='LANA1', species='Human herpesvirus 8', human_ortholog='X'),
        LlmEntity(key='ub', kind='small_molecule', name='ubiquitin')],
        reactions=[LlmReaction(source_index=0, name='Smurf1 ubiquitinates Ptch1', inputs=['smurf1'], outputs=[])])
    d, _ = assemble('PTCH1', [record], ex)
    s = d.participants['smurf1']
    assert s.species == 'Mus musculus' and s.ortholog.name == 'SMURF1' and s.ortholog.molecule == 'protein'
    g = d.participants['ptch1_gene']
    assert g.ortholog.name == 'PTCH1 gene' and g.ortholog.molecule == 'dna'
    assert d.participants['lana'].ortholog is None              # a pathogen has no human counterpart


def _mouse_draft(ortholog=True):
    p = lambda key, name, human: EwasSpec(
        key=key, name=name, species='Mus musculus', ortholog=EwasSpec(key=key, name=human) if ortholog else None)
    d = ReactomeDraft()
    d.participants = {'smurf1': p('smurf1', 'Smurf1', 'SMURF1'), 'ptch1': p('ptch1', 'Ptch1', 'PTCH1'),
                      'ub': SimpleEntitySpec(key='ub', name='ubiquitin', chebi='CHEBI:1'),
                      'cx': ComplexSpec(key='cx', name='Ptch1:Smurf1', components=['ptch1', 'smurf1']),
                      'ubptch1': EwasSpec(key='ubptch1', name='Ptch1', species='Mus musculus',
                                          ortholog=EwasSpec(key='x', name='PTCH1') if ortholog else None,
                                          modifications=[ModifiedResidueSpec(psi_mod='MOD:01148', residue='K',
                                                                             coordinate=1413)])}
    d.reactions = [ReactionSpec(key='r1', name='Smurf1 binds Ptch1', inputs=['smurf1', 'ptch1'], outputs=['cx'],
                                pmids=['24925320'], evidence_ids=['e1'], summation='Mouse Smurf1 binds Ptch1.'),
                   ReactionSpec(key='r2', name='Smurf1 ubiquitinates Ptch1', inputs=['cx', 'ub'], outputs=['ubptch1'],
                                catalyst=CatalystSpec(entity='cx'), pmids=['24925320'], preceding=['r1'])]
    d.pathway = PathwaySpec(name='Hedgehog signalling', reactions=['r1', 'r2'])
    return d


def test_the_resolver_finds_mouse_proteins_in_mouse_and_their_counterparts_in_human():
    d = _mouse_draft()
    d.participants['ptch1'].ortholog = None                  # none given: the same symbol in upper case
    d.participants['ptch1'].compartment = ExistingRef(db_id=876, display_name='plasma membrane', schema_class='Compartment')
    lookup = GraphLookup([])
    notes = Resolver(lookup, UNIPROT).resolve(d)
    s, p = d.participants['smurf1'], d.participants['ptch1']
    assert s.uniprot == 'Q9CUN6' and s.species_ref.db_id == 48892 and ('accession', 'Smurf1', 'Mus musculus') in lookup.calls
    assert s.ortholog.uniprot == 'Q9HCE7' and s.ortholog.species == 'Homo sapiens' and s.ortholog.species_ref is None
    assert p.ortholog.name == 'PTCH1' and p.ortholog.uniprot == 'Q13635'
    assert p.ortholog.compartment.db_id == 876                 # where the mouse protein is
    assert d.participants['ubptch1'].ortholog.modifications[0].coordinate == 1413
    assert any(n.startswith('Smurf1: human counterpart SMURF1: UniProt Q9HCE7') for n in notes)
    assert any(n.startswith('Ptch1: the human PTCH1 is given the same modified residues (K1413)') for n in notes)


def test_a_human_reaction_is_inferred_from_each_mouse_reaction_and_takes_its_place_in_the_pathway():
    d = _mouse_draft()
    Resolver(GraphLookup([]), UNIPROT).resolve(d)
    assert reaction_organism(d, d.reactions[0]) == 'Mus musculus'
    res = emit_user_instances(d, {'e1': Evidence(id='e1', quote='q')})
    out = res.user_instances['newInstances']
    by = {(i['schemaClassName'], i['displayName']): i for i in out}
    names = lambda vals: sorted(v['displayName'] for v in ([vals] if isinstance(vals, dict) else vals))
    mouse, human = by[('Reaction', 'Smurf1 binds Ptch1')], by[('Reaction', 'SMURF1 binds PTCH1')]
    assert names(mouse['attributes']['species']) == ['Mus musculus'] and 'relatedSpecies' not in mouse['attributes']
    assert names(mouse['attributes']['input']) == ['Ptch1', 'Smurf1']
    assert names(human['attributes']['species']) == ['Homo sapiens'] and 'relatedSpecies' not in human['attributes']
    assert names(human['attributes']['input']) == ['PTCH1', 'SMURF1']
    assert human['attributes']['inferredFrom'] == [{'dbId': mouse['dbId'], 'displayName': 'Smurf1 binds Ptch1',
                                                    'schemaClassName': 'Reaction'}]
    assert names(human['attributes']['output']) == ['PTCH1:SMURF1']
    assert names(by[('Complex', 'PTCH1:SMURF1')]['attributes']['species']) == ['Homo sapiens']
    assert names(by[('Complex', 'Ptch1:Smurf1')]['attributes']['species']) == ['Mus musculus']
    assert names(by[('EntityWithAccessionedSequence', 'Smurf1')]['attributes']['species']) == ['Mus musculus']
    ub = by[('Reaction', 'SMURF1 ubiquitinates PTCH1')]
    assert names(ub['attributes']['precedingEvent']) == ['SMURF1 binds PTCH1']
    assert 'ubiquitin' in names(ub['attributes']['input'])                      # small molecules are shared
    pw = by[('Pathway', 'Hedgehog signalling')]['attributes']
    assert names(pw['hasEvent']) == ['SMURF1 binds PTCH1', 'SMURF1 ubiquitinates PTCH1']
    assert 'relatedSpecies' not in pw
    links = {l['instanceDbId'] for l in res.evidence_links}
    assert links == {mouse['dbId']}                                            # the quotes are the mouse reaction's
    assert len(d.reactions) == 2 and 'smurf1__human' not in d.participants    # the draft itself is untouched


def test_without_a_human_ortholog_no_human_reaction_is_made_and_the_curator_is_told():
    d = _mouse_draft(ortholog=False)
    d.participants['smurf1'].ortholog = EwasSpec(key='smurf1', name='SMURF1')
    out, notes = human_counterparts(d)
    assert [r.key for r in out.reactions] == ['r1', 'r2']
    assert out.pathway.reactions == ['r1', 'r2']
    assert notes and notes[0].startswith('Smurf1 binds Ptch1: no human counterpart for Ptch1')


def test_a_human_or_virus_draft_is_left_as_it_is():
    d = ReactomeDraft()
    d.participants = {'a': EwasSpec(key='a', name='BUB1'),
                      'v': EwasSpec(key='v', name='LANA1', species='Human herpesvirus 8')}
    d.reactions = [ReactionSpec(key='r', name='LANA1 binds BUB1', inputs=['a', 'v'])]
    out, notes = human_counterparts(d)
    assert out is d and not notes and reaction_organism(d, d.reactions[0]) is None


def test_checks_flag_mixed_organisms_and_mouse_evidence_on_a_human_reaction():
    d = _mouse_draft()
    d.participants['hs'] = EwasSpec(key='hs', name='SMO')
    d.reactions.append(ReactionSpec(key='r3', name='Ptch1 binds SMO', inputs=['ptch1', 'hs'], evidence_ids=['e3']))
    d.reactions.append(ReactionSpec(key='r4', name='SMO moves', inputs=['hs'], outputs=['hs'], evidence_ids=['e4']))
    ev = [Evidence(id='e1', quote='q1', experimental_species='Mus musculus'),
          Evidence(id='e3', quote='q3', experimental_species='Mus musculus'),
          Evidence(id='e4', quote='q4', experimental_species='mouse')]
    found = {(k, f.code): f.message for k, f in qa.auto_findings(d, ev)}
    assert ('r1', 'qa_non_human_evidence') not in found                       # a mouse reaction with mouse evidence
    assert 'Homo sapiens, Mus musculus' in found[('r3', 'qa_mixed_species')]
    assert ('r3', 'qa_non_human_evidence') not in found
    assert 'give its proteins/genes the species Mus musculus' in found[('r4', 'qa_non_human_evidence')]


def test_a_draft_reply_that_stops_early_is_asked_again():
    from curator_llm.services.draft_builder import build_draft

    class Model:
        def __init__(self, replies):
            self.replies, self.calls = list(replies), 0

        def with_structured_output(self, *a, **k):
            return self

        def invoke(self, prompt, config=None):
            self.calls += 1
            return self.replies.pop(0)

    full = DraftExtraction(entities=[LlmEntity(key='a', kind='protein', name='A')],
                           reactions=[LlmReaction(source_index=i, name=f'r{i}', inputs=['a']) for i in range(2)])
    short = DraftExtraction(entities=[LlmEntity(key='a', kind='protein', name='A')])
    recs = [{'annotation_result': {'name': f'r{i}'}} for i in range(2)]
    m = Model([short, full])
    d, notes = build_draft('A', recs, model=m)
    assert m.calls == 2 and len(d.reactions) == 2 and notes[0] == 'the draft step returned 0 of 2 reactions; asked again'
    m = Model([full])
    d, notes = build_draft('A', recs, model=m)
    assert m.calls == 1 and len(d.reactions) == 2


def test_a_mouse_reaction_carries_its_species_and_qa_is_told_the_human_one_is_inferred():
    d = _mouse_draft()
    Resolver(GraphLookup([]), UNIPROT).resolve(d)
    assert [r.species for r in d.reactions] == ['Mus musculus', 'Mus musculus']
    prompt = qa._llm_prompt(d, d.reactions[0], {}, [])
    assert '"species": "Mus musculus"' in prompt and 'inferredFrom this one' in prompt


def test_the_session_lists_each_mouse_reactions_inferred_human_reaction():
    from curator_llm.api.app import reaction_refs
    from curator_llm.models.session import Session
    from curator_llm.services.session_service import SessionService
    d = _mouse_draft()
    Resolver(GraphLookup([]), UNIPROT).resolve(d)
    s = Session(owner='u', draft=d, status='ready')
    SessionService.refresh(s)
    rows = reaction_refs(s, detail=True)
    r1 = rows[0]
    assert r1['species'] == 'Mus musculus' and r1['inferred']['name'] == 'SMURF1 binds PTCH1'
    assert r1['inferred']['dbId'] == s.key_to_db_id['r1__human'] < 0 and r1['dbId'] != r1['inferred']['dbId']
    assert 'equation' in r1 and 'equation' not in reaction_refs(s)[0]
