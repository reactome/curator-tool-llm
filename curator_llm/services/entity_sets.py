"""Alternatives the paper names together ("Smurf1 or Smurf2", "Smurf1/2") are one Reactome DefinedSet.

A DefinedSet is one participant that may be any of its members. Listing the alternatives separately says something
else: as inputs of one reaction, that both are consumed together; as components of one complex, that both are in it
(Yue et al. 2014: "Ptch1-CFP was localized in close proximity with Smurf1-YFP or Smurf2-YFP" is Reactome's "Ptch1 binds
Smurf1/2", whose complex "Ptch1:Smurf1/2" has the set "Smurf1/2 [cytosol]" as a component).

The draft step is asked to make the set (draft_builder prompt). This finds the cases it missed, from the reaction's own
wording and quotes, for a check (qa_alternatives_not_set) and a suggested fix that puts a set in their place."""
import re
from typing import Dict, List, Optional, Tuple

from curator_llm.models.evidence import Evidence
from curator_llm.models.reactome import ComplexSpec, DefinedSetSpec, EwasSpec, ReactionSpec, ReactomeDraft

_SEP = r'\s*(?:/|,?\s+or\s+|\s+and/or\s+)\s*'
_TAG = r'(?:[-\u2010][A-Z][A-Za-z0-9]{1,5})?'      # a fusion tag the quote keeps: "Smurf1-YFP or Smurf2-YFP"


def _word(s: str) -> str:
    return r'(?<![A-Za-z0-9])' + s + r'(?![A-Za-z0-9])'


def _named_as_alternatives(a: str, b: str, text: str) -> bool:
    """"A or B", "A/B", "A and/or B" (either order), or with a shared prefix "Smurf1/2"."""
    for x, y in ((a, b), (b, a)):
        if re.search(_word(re.escape(x) + _TAG + _SEP + re.escape(y)), text, re.I):
            return True
        n = len(_common_prefix(x, y))
        if n >= 2 and len(x) - n <= 3 and len(y) - n <= 3 and x[n:] and y[n:]:
            if re.search(_word(re.escape(x) + r'\s*/\s*' + re.escape(y[n:])), text, re.I):
                return True
    return False


def _common_prefix(a: str, b: str) -> str:
    i = 0
    while i < min(len(a), len(b)) and a[i].lower() == b[i].lower():
        i += 1
    return a[:i]


def set_name(names: List[str]) -> str:
    """Reactome style: "Smurf1/2" for a shared prefix, else "NEDD4L/SMURF2"."""
    if len(names) >= 2:
        p = names[0]
        for n in names[1:]:
            p = _common_prefix(p, n)
        if len(p) >= 2 and all(0 < len(n) - len(p) <= 3 for n in names):
            return p + '/'.join(n[len(p):] for n in names)
    return '/'.join(names)


def _same_kind(a, b) -> bool:
    return (isinstance(a, EwasSpec) and isinstance(b, EwasSpec) and a.molecule == b.molecule and a.species == b.species
            and a.name.lower() != b.name.lower() and not a.modifications and not b.modifications)


def _groups(keys: List[str], P, text: str) -> List[List[str]]:
    """Connected groups (2+) of these participants named as alternatives of each other in `text`."""
    keys = [k for k in dict.fromkeys(keys) if isinstance(P.get(k), EwasSpec)]
    link: Dict[str, set] = {k: {k} for k in keys}
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            if link[a] is not link[b] and _same_kind(P[a], P[b]) and _named_as_alternatives(P[a].name, P[b].name, text):
                merged = link[a] | link[b]
                for k in merged:
                    link[k] = merged
    out = []
    for k in keys:
        g = link[k]
        if len(g) > 1 and g not in out:
            out.append(g)
    return [[k for k in keys if k in g] for g in out]


def alternatives(draft: ReactomeDraft, r: ReactionSpec, evidence: Dict[str, Evidence]) -> List[Tuple[str, List[str]]]:
    """(where, keys) for each group of separate participants of `r` that its name, summation or quotes name as
    alternatives: where is 'inputs' or the key of a complex (an input or output of r) holding them as components."""
    P = draft.participants
    text = '\n'.join([r.name, r.summation] + [evidence[i].quote for i in r.evidence_ids if i in evidence])
    found = [('inputs', g) for g in _groups(list(r.inputs), P, text)]
    for k in dict.fromkeys(r.inputs + r.outputs):
        c = P.get(k)
        if isinstance(c, ComplexSpec):
            found += [(k, g) for g in _groups(list(c.components), P, text)]
    return found


def _replace(keys: List[str], group: List[str], new: str) -> List[str]:
    out, done = [], False
    for k in keys:
        if k in group:
            if not done:
                out.append(new)
                done = True
        else:
            out.append(k)
    return out


def set_ops(draft: ReactomeDraft, r: ReactionSpec, found: List[Tuple[str, List[str]]]) -> Tuple[List[dict], List[str]]:
    """The patch that puts one DefinedSet in place of each group of alternatives in `r` (its inputs, and the complexes
    it uses or forms, renamed after their components), reusing a set of the draft with exactly those members. Returns
    (ops, set names)."""
    P = draft.participants
    ops: List[dict] = [{'op': 'test', 'path': f'/reactions/{r.key}/name', 'value': r.name}]   # still the same reaction
    names, made, inputs, complexes = [], {}, list(r.inputs), {}
    for where, group in found:
        members = tuple(sorted(group))
        if members not in made:
            have = next((k for k, p in P.items() if isinstance(p, DefinedSetSpec) and sorted(p.members) == list(members)),
                        None)
            if have is None:
                name = set_name([P[k].name for k in group])
                have = re.sub(r'[^a-z0-9]+', '_', name.lower()).strip('_') + '_set'
                n = 2
                while have in P or have in made.values():
                    have, n = f'{have.rsplit("_set", 1)[0]}_set{n}', n + 1
                comps = {P[k].compartment.db_id: P[k].compartment for k in group if P[k].compartment is not None}
                placed = all(P[k].compartment is not None for k in group)
                ref = next(iter(comps.values())) if placed and len(comps) == 1 else None   # members all in one place
                value = DefinedSetSpec(key=have, name=name, members=list(group), compartment=ref,
                                       compartment_name=ref.display_name if ref else None,
                                       compartment_source='parts' if ref else None)
                ops.append({'op': 'add', 'path': f'/participants/{have}', 'value': value.model_dump(mode='json')})
                names.append(name)
            made[members] = have
        if where == 'inputs':
            inputs = _replace(inputs, group, made[members])
        else:
            comps = complexes.get(where, list(P[where].components))
            complexes[where] = _replace(comps, group, made[members])
    if inputs != list(r.inputs):
        ops.append({'op': 'replace', 'path': f'/reactions/{r.key}/inputs', 'value': inputs})
    set_names = {v: (P[v].name if v in P else next(o['value']['name'] for o in ops
                                                    if o['op'] == 'add' and o['path'].endswith('/' + v)))
                 for v in made.values()}
    for k, comps in complexes.items():
        ops.append({'op': 'replace', 'path': f'/participants/{k}/components', 'value': comps})
        label = ':'.join(set_names.get(c) or (P[c].name if c in P else c) for c in comps)
        ops.append({'op': 'replace', 'path': f'/participants/{k}/name', 'value': label})
        ops.append({'op': 'replace', 'path': f'/participants/{k}/existing', 'value': None})
    return ops, names


def described(draft: ReactomeDraft, found: List[Tuple[str, List[str]]]) -> str:
    P = draft.participants
    parts = []
    for where, group in found:
        names = ' or '.join(P[k].name for k in group)
        parts.append(f'{names} ({"as inputs" if where == "inputs" else "in " + P[where].name})')
    return '; '.join(parts)


def needs_set(draft: ReactomeDraft, r: ReactionSpec, evidence: Dict[str, Evidence]) -> Optional[str]:
    """The finding's message when `r` lists alternatives separately; None otherwise."""
    found = alternatives(draft, r, evidence)
    if not found:
        return None
    return (f'the paper names {described(draft, found)} as alternatives: in Reactome that is one DefinedSet '
            f'({", ".join(sorted({set_name([draft.participants[k].name for k in g]) for _, g in found}))}) in their place, '
            f'not separate participants (separate inputs are all consumed; separate components are all bound)')


def make_sets(draft: ReactomeDraft, evidence: Dict[str, Evidence]) -> Tuple[ReactomeDraft, List[str]]:
    """Part of building the draft (DefaultPipeline, after the draft step): every reaction that lists alternatives
    separately gets one DefinedSet in their place, as the paper describes it. Returns (draft, notes for the curator)."""
    from curator_llm.services.patching import PatchError, apply_patch
    notes: List[str] = []
    for key in [r.key for r in draft.reactions]:
        r = next(x for x in draft.reactions if x.key == key)
        found = alternatives(draft, r, evidence)
        if not found:
            continue
        what = described(draft, found)
        ops, names = set_ops(draft, r, found)
        try:
            draft = apply_patch(draft, ops)
        except PatchError as e:
            notes.append(f'{r.name}: the paper names {what} as alternatives, but they could not be made one set ({e})')
            continue
        sets = ', '.join(names) or 'the set the draft already has'
        notes.append(f'{r.name}: the paper names {what} as alternatives, so they are one DefinedSet ({sets}) in the draft')
    return draft, notes
