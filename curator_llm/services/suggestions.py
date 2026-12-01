"""Suggested fixes for problems the checks find. A suggestion is only ever held as a pending proposal: the curator reads
it and accepts or rejects it, and nothing in the draft changes before that. Only fixes with one clear answer are made;
a problem that needs judgement (an invented state, two related reactions that might be one, evidence from another
species) is left to the curator.
"""
from dataclasses import dataclass
from typing import Collection, Dict, Iterable, List

from curator_llm.models.evidence import Evidence
from curator_llm.models.reactome import ReactomeDraft


@dataclass
class Suggestion:
    reaction_key: str
    code: str               # the kind of fix: 'enzyme_as_input' | 'missing_pmids' | 'remove_reaction' | 'compartment' |
                            # 'defined_set'
    reason: str
    ops: List[dict]         # RFC 6902 patch against the draft


def _enzyme_as_input(draft: ReactomeDraft) -> List[Suggestion]:
    """A reaction whose catalyst is also an input and not an output consumes its own enzyme. Take it out of the inputs
    (the catalyst stays). Not suggested when that would leave the reaction with no input."""
    out = []
    for r in draft.reactions:
        if not r.catalyst or r.catalyst.entity not in r.inputs or r.catalyst.entity in r.outputs:
            continue
        rest = [k for k in r.inputs if k != r.catalyst.entity]
        if not rest:
            continue
        name = draft.participants[r.catalyst.entity].name
        ops = [{'op': 'remove', 'path': f'/reactions/{r.key}/inputs/{i}'}
               for i in sorted((i for i, k in enumerate(r.inputs) if k == r.catalyst.entity), reverse=True)]
        out.append(Suggestion(r.key, 'enzyme_as_input', f'"{name}" is the catalyst of "{r.name}", so it is not consumed: '
                              f'remove it from the inputs (it stays as the catalyst)', ops))
    return out


def _missing_pmids(draft: ReactomeDraft, evidence: Dict[str, Evidence]) -> List[Suggestion]:
    """A reaction with no literature reference whose quotes come from PubMed papers: cite those papers."""
    out = []
    for r in draft.reactions:
        if r.pmids:
            continue
        pmids = list(dict.fromkeys(e.source.split(':', 1)[1] for i in r.evidence_ids if (e := evidence.get(i))
                                   and e.source and e.source.startswith('PMID:')))
        if pmids:
            out.append(Suggestion(r.key, 'missing_pmids', f'"{r.name}" has no literature reference, and its quotes come '
                                  f'from {", ".join("PMID " + p for p in pmids)}: cite {"it" if len(pmids) == 1 else "them"}',
                                  [{'op': 'replace', 'path': f'/reactions/{r.key}/pmids', 'value': pmids}]))
    return out


def remove_reaction_ops(draft: ReactomeDraft, key: str) -> List[dict]:
    """The patch that removes reaction `key`: out of the pathway, out of every other reaction's preceding list, then
    the reaction itself (its participants stay; one no reaction uses is harmless and the curator can drop it)."""
    ops = []
    for path, pw in (draft.pathway.walk() if draft.pathway else ()):   # every pathway listing it, nested ones too
        ops += [{'op': 'remove', 'path': f'{path}/reactions/{i}'}
                for i in sorted((i for i, k in enumerate(pw.reactions) if k == key), reverse=True)]
    for r in draft.reactions:
        ops += [{'op': 'remove', 'path': f'/reactions/{r.key}/preceding/{i}'}
                for i in sorted((i for i, k in enumerate(r.preceding) if k == key), reverse=True)]
    return ops + [{'op': 'remove', 'path': f'/reactions/{key}'}]


# the automatic checks (services/qa.py) that question whether a reaction should exist: no quote shows it as a result of
# this paper. Removing it is the fix on offer; the curator decides (keeping it means finding the sentence that shows it).
_REMOVE_FOR = {
    'qa_only_cited': 'every quote states earlier work, not a result of this paper (Reactome needs direct evidence)',
    'qa_negative_only': 'every quote reports a negative or negligible result, which does not show the reaction happens',
    'qa_hedged_only': 'every quote stating it is hedged (a hypothesis, "may", "suggests"), not shown as a result',
    'qa_methods_only': 'every quote comes from Methods or describes a figure panel; none states it as a result',
}


def _unsupported(draft: ReactomeDraft, evidence: Dict[str, Evidence], reviews: Collection[str],
                 issues: Iterable = ()) -> List[Suggestion]:
    from curator_llm.services.qa import rule_findings          # qa imports nothing from here; kept local all the same
    # the QA review's "not a molecular reaction" answer, while the curator has not dismissed it
    not_reaction = {i.reaction_key: i.message for i in issues
                    if getattr(i, 'code', None) == 'qa_not_a_reaction' and i.status == 'open'}
    out = []
    for r in draft.reactions:
        why = [_REMOVE_FOR[f.code] for f in rule_findings(draft, r, evidence, reviews) if f.code in _REMOVE_FOR]
        if r.key in not_reaction:
            why.append(not_reaction[r.key].replace('not a molecular reaction: ', 'the QA review finds it is not a molecular reaction: ', 1))
        if why:
            out.append(Suggestion(r.key, 'remove_reaction', f'remove "{r.name}": {"; ".join(why)}',
                                  remove_reaction_ops(draft, r.key)))
    return out


def _compartments(draft: ReactomeDraft, gone: set) -> List[Suggestion]:
    """A participant the paper does not place, with a compartment suggested from general knowledge
    (services/compartments.py): place it there. Accepting makes it the curator's assertion (source 'curator')."""
    out = []
    users: Dict[str, List[str]] = {}
    for r in draft.reactions:
        for k in r.inputs + r.outputs + ([r.catalyst.entity] if r.catalyst else []) + [g.regulator for g in r.regulations]:
            users.setdefault(k, []).append(r.key)
    for k, p in draft.participants.items():
        c = p.compartment_suggested
        rs = [r for r in users.get(k, []) if r not in gone]
        if p.compartment is not None or c is None or not rs:
            continue
        base = f'/participants/{k}'
        out.append(Suggestion(rs[0], 'compartment',
                              f'place {p.name} in {c.display_name} (suggested from general knowledge: the paper does not '
                              'say where it is; accepting makes it your assertion)',
                              [{'op': 'replace', 'path': f'{base}/compartment', 'value': c.model_dump(mode='json')},
                               {'op': 'replace', 'path': f'{base}/compartment_name', 'value': c.display_name},
                               {'op': 'replace', 'path': f'{base}/compartment_source', 'value': 'curator'},
                               {'op': 'replace', 'path': f'{base}/compartment_suggested', 'value': None}]))
    return out


def _alternatives(draft: ReactomeDraft, evidence: Dict[str, Evidence], gone: set) -> List[Suggestion]:
    """Alternatives the paper names together ("Smurf1 or Smurf2") listed as separate participants: one DefinedSet in
    their place (services/entity_sets.py)."""
    from curator_llm.services.entity_sets import alternatives, described, set_ops
    out = []
    for r in draft.reactions:
        found = alternatives(draft, r, evidence) if r.key not in gone else []
        if found:
            ops, names = set_ops(draft, r, found)
            made = f'a new DefinedSet {", ".join(names)}' if names else 'the DefinedSet the draft already has'
            out.append(Suggestion(r.key, 'defined_set', f'"{r.name}": the paper names {described(draft, found)} as '
                                  f'alternatives; use {made} in their place', ops))
    return out


def suggest_fixes(draft: ReactomeDraft, evidence: List[Evidence], reviews: Collection[str] = (),
                  issues: Iterable = ()) -> List[Suggestion]:
    """`reviews`: source tags of the papers that are review articles (their cited statements are evidence). `issues`: the
    session's issues, for the QA review's open "not a molecular reaction" findings."""
    by_id = {e.id: e for e in evidence}
    removed = _unsupported(draft, by_id, reviews, list(issues))
    gone = {s.reaction_key for s in removed}               # no point fixing the inputs of a reaction to be removed
    return (removed + [s for s in _enzyme_as_input(draft) + _missing_pmids(draft, by_id) if s.reaction_key not in gone]
            + _alternatives(draft, by_id, gone) + _compartments(draft, gone))
