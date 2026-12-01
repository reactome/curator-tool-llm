"""Alternatives the paper names together are one DefinedSet (Yue et al. 2014: "Ptch1-CFP was localized in close
proximity with Smurf1-YFP or Smurf2-YFP" is Reactome's "Ptch1 binds Smurf1/2", whose complex has the set
"Smurf1/2 [cytosol]" as a component)."""
from curator_llm.models.evidence import Evidence
from curator_llm.models.reactome import (ComplexSpec, DefinedSetSpec, EwasSpec, ExistingRef, PathwaySpec, ReactionSpec,
                                         ReactomeDraft)
from curator_llm.services import issues as iss
from curator_llm.services import qa
from curator_llm.services.compartments import set_members
from curator_llm.services.draft_builder import build_prompt
from curator_llm.services.emitter import emit_user_instances
from curator_llm.services.entity_sets import alternatives, set_name, set_ops
from curator_llm.services.patching import apply_patch
from curator_llm.services.resolvers import Resolver
from curator_llm.services.suggestions import suggest_fixes
from tests.fakes.ports import FakeInstanceLookup

CYTOSOL = ExistingRef(db_id=70101, display_name='cytosol', schema_class='Compartment')
VESICLE = ExistingRef(db_id=437051, display_name='cytoplasmic vesicle membrane', schema_class='Compartment')
QUOTE = ('FRET analysis showed that Ptch1-CFP was localized in close proximity with Smurf1-YFP or Smurf2-YFP at '
         'punctate intracellular vesicles in MEFs')
EV = {'e1': Evidence(id='e1', quote=QUOTE)}


def _draft(name='Ptch1 binds Smurf1 and Smurf2', quote=True):
    d = ReactomeDraft()
    d.participants = {'ptch1': EwasSpec(key='ptch1', name='Ptch1'),
                      'smurf1': EwasSpec(key='smurf1', name='Smurf1', compartment=CYTOSOL),
                      'smurf2': EwasSpec(key='smurf2', name='Smurf2', compartment=CYTOSOL),
                      'cx': ComplexSpec(key='cx', name='Ptch1:Smurf1:Smurf2 complex',
                                        components=['ptch1', 'smurf1', 'smurf2'])}
    d.reactions = [ReactionSpec(key='r3', name=name, inputs=['ptch1', 'smurf1', 'smurf2'], outputs=['cx'],
                                evidence_ids=['e1'] if quote else [])]
    d.pathway = PathwaySpec(name='Hh', reactions=['r3'])
    return d


def test_set_names_follow_reactome():
    assert set_name(['Smurf1', 'Smurf2']) == 'Smurf1/2'
    assert set_name(['NEDD4L', 'SMURF2']) == 'NEDD4L/SMURF2'


def test_alternatives_are_found_in_the_quote_name_or_summation_but_not_for_and():
    found = alternatives(_draft(), _draft().reactions[0], EV)                  # "Smurf1-YFP or Smurf2-YFP"
    assert found == [('inputs', ['smurf1', 'smurf2']), ('cx', ['smurf1', 'smurf2'])]
    d = _draft('Ptch1 binds Smurf1/2', quote=False)
    assert alternatives(d, d.reactions[0], {})
    d = _draft('Ptch1 binds Smurf1/Smurf2', quote=False)
    assert alternatives(d, d.reactions[0], {})
    d = _draft(quote=False)                                                    # "Smurf1 and Smurf2": both, not either
    assert alternatives(d, d.reactions[0], {}) == []


def test_the_suggested_fix_puts_one_set_in_the_inputs_and_in_the_complex():
    d = _draft()
    ops, names = set_ops(d, d.reactions[0], alternatives(d, d.reactions[0], EV))
    assert names == ['Smurf1/2']
    new = apply_patch(d, ops)
    st = new.participants['smurf1_2_set']
    assert isinstance(st, DefinedSetSpec) and st.members == ['smurf1', 'smurf2'] and st.name == 'Smurf1/2'
    assert st.compartment.db_id == 70101 and st.compartment_source == 'parts'   # both members are in the cytosol
    assert new.reactions[0].inputs == ['ptch1', 'smurf1_2_set']
    assert new.participants['cx'].components == ['ptch1', 'smurf1_2_set'] and new.participants['cx'].name == 'Ptch1:Smurf1/2'
    assert alternatives(new, new.reactions[0], EV) == []                       # fixed: nothing left to flag


def test_the_check_and_its_suggestion_are_linked_in_the_issue_list():
    d = _draft()
    found = {(k, f.code): f.message for k, f in qa.auto_findings(d, list(EV.values()))}
    assert 'one DefinedSet (Smurf1/2)' in found[('r3', 'qa_alternatives_not_set')]
    fixes = [s for s in suggest_fixes(d, list(EV.values())) if s.code == 'defined_set']
    assert len(fixes) == 1 and 'use a new DefinedSet Smurf1/2' in fixes[0].reason

    class P:                                                                   # a pending suggestion as the session has it
        id, actor, status, ops = 'p1', 'suggestions', 'pending', fixes[0].ops
    issue = iss.Issue(source='checks', severity='warning', code='qa_alternatives_not_set', message='m', reaction_key='r3')
    iss.organize([issue], d, [P()])
    assert issue.proposal_id == 'p1'


def test_a_placed_set_puts_its_members_where_it_is():
    d = _draft()
    d.participants['set'] = DefinedSetSpec(key='set', name='Smurf1/2', members=['smurf1', 'smurf2'], compartment=VESICLE,
                                           compartment_quote='q')
    d.participants['solo'] = EwasSpec(key='solo', name='Smo')
    d.participants['set2'] = DefinedSetSpec(key='set2', name='Smo/X', members=['solo'])
    d.reactions[0].inputs = ['ptch1', 'set']
    d.reactions.append(ReactionSpec(key='r9', name='Smurf1 acts', inputs=['smurf1']))   # Smurf1 in the cytosol stays
    set_members(d)
    members = [d.participants[k] for k in d.participants['set'].members]
    assert [m.compartment.db_id for m in members] == [437051, 437051] and members[0].compartment_source == 'set'
    assert d.participants['smurf1'].compartment.db_id == 70101                 # the copy is in the set, not this one
    assert d.participants['set'].members != ['smurf1', 'smurf2']
    unplaced = DefinedSetSpec(key='u', name='Smurf1/2', members=['smurf1', 'smurf2'])
    d.participants['u'] = unplaced
    set_members(d)
    assert unplaced.compartment.db_id == 70101 and unplaced.compartment_source == 'parts'


class SetLookup(FakeInstanceLookup):
    def find_by_display_name(self, display_name, class_names):
        return {'Smurf1 [cytosol]': {'dbId': 5632467, 'displayName': 'Smurf1 [cytosol]', 'schemaClassName': 'EWAS'},
                'Smurf2 [cytosol]': {'dbId': 5632468, 'displayName': 'Smurf2 [cytosol]', 'schemaClassName': 'EWAS'},
                'SMURF1 [cytosol]': {'dbId': 975972, 'displayName': 'SMURF1 [cytosol]', 'schemaClassName': 'EWAS'},
                'SMURF2 [cytosol]': {'dbId': 173537, 'displayName': 'SMURF2 [cytosol]', 'schemaClassName': 'EWAS'},
                }.get(display_name)

    def find_set_by_members(self, ids):
        return {(5632467, 5632468): {'dbId': 5632465, 'displayName': 'Smurf1/2 [cytosol]', 'schemaClassName': 'DefinedSet'},
                (173537, 975972): {'dbId': 173533, 'displayName': 'SMURF [cytosol]', 'schemaClassName': 'DefinedSet'},
                }.get(tuple(sorted(ids)))


def test_an_existing_set_with_the_same_members_is_reused_for_the_mouse_set_and_its_human_counterpart():
    d = ReactomeDraft()
    mouse = lambda k, n: EwasSpec(key=k, name=n, species='Mus musculus', compartment=CYTOSOL,
                                  ortholog=EwasSpec(key=k, name=n.upper()))
    d.participants = {'smurf1': mouse('smurf1', 'Smurf1'), 'smurf2': mouse('smurf2', 'Smurf2'),
                      'ptch1': mouse('ptch1', 'Ptch1'),
                      'set': DefinedSetSpec(key='set', name='Smurf1/2', members=['smurf1', 'smurf2'], compartment=CYTOSOL),
                      'cx': ComplexSpec(key='cx', name='Ptch1:Smurf1/2', components=['ptch1', 'set'])}
    d.reactions = [ReactionSpec(key='r3', name='Ptch1 binds Smurf1/2', inputs=['ptch1', 'set'], outputs=['cx'])]
    d.pathway = PathwaySpec(name='Hh', reactions=['r3'])
    notes = Resolver(SetLookup([])).match_existing(d)
    assert d.participants['set'].existing.db_id == 5632465
    assert d.participants['set'].ortholog_existing.db_id == 173533
    assert any('existing Reactome set Smurf1/2 [cytosol]' in n for n in notes)
    out = emit_user_instances(d).user_instances['newInstances']
    human_cx = next(i for i in out if i['displayName'].startswith('PTCH1:SMURF1/2'))
    assert {c['dbId'] for c in human_cx['attributes']['hasComponent']} >= {173533}     # SMURF [cytosol] reused
    mouse_cx = next(i for i in out if i['displayName'].startswith('Ptch1:Smurf1/2'))
    assert {c['dbId'] for c in mouse_cx['attributes']['hasComponent']} >= {5632465}


def test_the_draft_step_is_told_to_make_a_set_of_alternatives():
    p = build_prompt('PTCH1', [], None)
    assert 'SETS (Reactome DefinedSet)' in p and '"Ptch1:Smurf1/2"' in p


def test_the_pipeline_makes_the_set_in_the_draft_itself():
    from curator_llm.services.entity_sets import make_sets
    d = _draft()
    new, notes = make_sets(d, EV)
    assert new.reactions[0].inputs == ['ptch1', 'smurf1_2_set']
    assert new.participants['cx'].components == ['ptch1', 'smurf1_2_set'] and new.participants['cx'].name == 'Ptch1:Smurf1/2'
    assert notes == ['Ptch1 binds Smurf1 and Smurf2: the paper names Smurf1 or Smurf2 (as inputs); Smurf1 or Smurf2 (in '
                     'Ptch1:Smurf1:Smurf2 complex) as alternatives, so they are one DefinedSet (Smurf1/2) in the draft']
    again, more = make_sets(new, EV)                                           # nothing left to do
    assert not more and again.participants.keys() == new.participants.keys()
    plain = _draft(quote=False)                                                # "Smurf1 and Smurf2": left as it is
    assert make_sets(plain, {})[0] is plain
