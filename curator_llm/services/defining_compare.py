"""Compare a draft reaction with Reactome's events by Reactome's DEFINING attributes, the attributes the curation schema
says decide whether two instances are the same (read from curator-tool-ws, `DefiningEventLookup.defining`):

  Reaction          input, output, catalystActivity, entityFunctionalStatus
  CatalystActivity  physicalEntity, activity (GO molecular function), activeUnit
  Complex           hasComponent          DefinedSet  hasMember
  EWAS              referenceEntity, compartment, hasModifiedResidue, start/endCoordinate
  ModifiedResidue   referenceSequence, coordinate, psiMod
  SimpleEntity      referenceEntity, compartment, species

Identity is built bottom-up: an instance's SIGNATURE is its class and, for each defining attribute, the signatures of
the instances it points to (as many times as they occur: stoichiometry) or its plain values. Reference data is the
leaf: a ReferenceEntity by its identifier (UniProt accession, ChEBI id), anything else (Compartment, PsiMod, GO term,
Species) by dbId. The draft's instances come from the emitter (new ones have negative dbIds) and Reactome's from the
graph; both get the same signature, so a draft reaction is the SAME as an event exactly when every defining attribute
matches all the way down, which is what ws's matchInstances checks one level at a time.

Coordinates are compared as 'full' (a whole chain, however Reactome wrote it) or a residue range. An active unit Reactome
names where the draft names none is not a difference (the paper did not say which part acts).

When a reaction is not the same, each defining attribute is compared on its own, and the differences are said in words:
"outputs: same molecules; differs in compartment (cytosol here, plasma membrane in Reactome)"."""
import collections
from typing import Dict, List, Optional, Tuple

from curator_llm.ports.events import AttrDef, InstanceNode

NOT_MODELLED = frozenset()     # every defining attribute is compared (coordinates as 'full' or a range, see coordinates)
EVENTS = ('Reaction', 'BlackBoxEvent', 'Polymerisation', 'Depolymerisation', 'FailedReaction', 'CellDevelopmentStep')
STRUCTURAL = frozenset(EVENTS + (
    'CatalystActivity', 'EntityWithAccessionedSequence', 'SimpleEntity', 'Complex', 'DefinedSet', 'CandidateSet',
    'Polymer', 'GenomeEncodedEntity', 'OtherEntity', 'ChemicalDrug', 'ProteinDrug', 'RNADrug', 'Cell',
    'ModifiedResidue', 'GroupModifiedResidue', 'CrosslinkedResidue', 'InterChainCrosslinkedResidue',
    'IntraChainCrosslinkedResidue', 'ModifiedNucleotide', 'FragmentInsertionModification',
    'FragmentDeletionModification', 'FragmentReplacedModification'))
_LABEL = {'input': 'inputs', 'output': 'outputs', 'catalystActivity': 'catalyst', 'entityFunctionalStatus':
          'functional status (disease variant)', 'compartment': 'compartment', 'hasModifiedResidue': 'modified residues',
          'activity': 'GO molecular function', 'hasComponent': 'components', 'hasMember': 'members',
          'physicalEntity': 'catalyst entity', 'referenceEntity': 'reference (identifier)', 'species': 'species',
          'coordinate': 'residue position', 'psiMod': 'modification type', 'referenceSequence': 'reference sequence',
          'cellType': 'cell type', 'activeUnit': 'active unit', 'startCoordinate': 'residues', 'endCoordinate': 'residues'}


# references that are not molecules of the instance: a modified residue names its protein's sequence again
_NOT_MOLECULES = frozenset({'hasModifiedResidue', 'referenceSequence', 'secondReferenceSequence', 'psiMod'})


def _is_set(cls: str) -> bool:
    return cls in ('DefinedSet', 'CandidateSet', 'OpenSet', 'EntitySet')


def is_reference_entity(cls: str) -> bool:
    return cls.startswith('Reference') and cls not in ('ReferenceDatabase',)


def node_from_emitted(inst: dict) -> InstanceNode:
    """An instance the emitter made (UserInstances JSON) as an InstanceNode."""
    values, refs = {}, {}
    for k, v in (inst.get('attributes') or {}).items():
        if k in ('dbId', 'displayName') or v is None:
            continue
        items = v if isinstance(v, list) else [v]
        if items and all(isinstance(x, dict) and 'dbId' in x for x in items):
            refs[k] = [(int(x['dbId']), 1) for x in items]
        else:
            values[k] = items
    ident = values.get('identifier', [''])[0]
    return InstanceNode(int(inst['dbId']), inst.get('schemaClassName', ''), inst.get('displayName', ''), '',
                        str(ident or ''), values, refs)


class Graph:
    """The instances of one comparison: the draft's (emitted) and Reactome's (fetched as needed, cached)."""

    def __init__(self, events, emitted: List[dict]):
        self.events = events
        self.nodes: Dict[int, InstanceNode] = {i['dbId']: node_from_emitted(i) for i in emitted}
        self._defs: Dict[str, List[AttrDef]] = {}
        self._sigs: Dict[Tuple[int, Optional[tuple]], tuple] = {}
        self._ref_atts: Optional[List[str]] = None
        self._walked: set = set()                  # instances whose references have been followed
        self.ignore: frozenset = frozenset()       # defining attributes left out of signatures (compare_reactions)

    def defs(self, cls: str) -> List[AttrDef]:
        if cls not in self._defs:
            self._defs[cls] = sorted((d for d in self.events.defining(cls) if d.name not in NOT_MODELLED),
                                     key=lambda d: d.name)
        return self._defs[cls]

    def ref_attributes(self) -> List[str]:
        if self._ref_atts is None:
            self._ref_atts = sorted({d.name for c in STRUCTURAL for d in self.defs(c) if d.reference})
        return self._ref_atts

    def load(self, ids) -> None:
        """Fetch these instances and everything their defining attributes point to, a level at a time."""
        frontier = {int(i) for i in ids} - self._walked
        while frontier:
            self._walked |= frontier
            missing = [i for i in frontier if i > 0 and i not in self.nodes]
            if missing:
                self.nodes.update(self.events.instance_nodes(missing, self.ref_attributes()))
            nxt = set()
            for i in frontier:
                n = self.nodes.get(i)
                if n is None or n.schema_class not in STRUCTURAL:
                    continue
                for d in self.defs(n.schema_class):
                    if d.reference:
                        nxt |= {t for t, _ in n.refs.get(d.name, [])}
            frontier = nxt - self._walked

    def node(self, i: int) -> Optional[InstanceNode]:
        return self.nodes.get(i)

    def children(self, i: int, att: str) -> List[int]:
        n = self.nodes.get(i)
        return [t for t, c in (n.refs.get(att, []) if n else []) for _ in range(c)]

    def coordinates(self, i: int) -> str:
        """'full' for a whole chain (start 1, or none, to the end: -1, none, or the reference's sequenceLength), else
        'start-end'. Reactome records a whole chain both as 1..-1 and 1..length; a draft without a known length is whole."""
        n = self.nodes[i]
        first = lambda k: (n.values.get(k) or [None])[0]
        start, end = first('startCoordinate'), first('endCoordinate')
        ref = next((self.nodes.get(t) for t in self.children(i, 'referenceEntity')), None)
        length = (ref.values.get('sequenceLength') or [None])[0] if ref else None
        if start in (None, 1, '1') and (end in (None, -1, '-1') or (length is not None and str(end) == str(length))):
            return 'full'
        return f'{start}-{end}'

    def sig(self, i: int, defs: Optional[List[AttrDef]] = None, _depth: int = 0) -> tuple:
        key = (i, tuple(d.name for d in defs) if defs is not None else None, self.ignore)
        if key in self._sigs:
            return self._sigs[key]
        n = self.nodes.get(i)
        if n is None:
            out = ('missing', i)
        elif is_reference_entity(n.schema_class):
            out = ('ref', n.identifier or f'#{i}')
        elif n.schema_class not in STRUCTURAL or _depth > 12:
            out = ('id', i, n.display_name) if i > 0 else ('new', i, n.display_name)
        else:
            parts = []
            for d in (defs if defs is not None else self.defs(n.schema_class)):
                if d.name in self.ignore:
                    continue
                if d.name in ('startCoordinate', 'endCoordinate'):
                    if d.name == 'startCoordinate' or not any(x.name == 'startCoordinate' for x in
                                                              (defs or self.defs(n.schema_class))):
                        parts.append(('coordinates', (self.coordinates(i),)))
                    continue
                if d.reference:
                    vals = tuple(sorted((self.sig(t, None, _depth + 1) for t in self.children(i, d.name)), key=repr))
                else:
                    vals = tuple(sorted(str(v) for v in n.values.get(d.name, []) if v is not None))
                parts.append((d.name, vals))
            out = ('event' if defs is not None else n.schema_class, tuple(parts))
        self._sigs[key] = out
        return out

    # ── what an instance is made of, for saying how two differ ──────────────────────────────────────────────────
    def core(self, i: int) -> collections.Counter:
        """The reference identifiers (accessions, ChEBI ids) inside an instance: the molecules, however assembled."""
        out = collections.Counter()

        def walk(s):
            if s[0] == 'ref':
                out[s[1]] += 1
            elif s[0] not in ('id', 'new', 'missing'):
                for att, vals in s[1]:
                    if att in _NOT_MOLECULES:
                        continue
                    for v in vals:
                        if isinstance(v, tuple):
                            walk(v)
        walk(self.sig(i))
        return out

    def name(self, i: int) -> str:
        n = self.nodes.get(i)
        return n.display_name if n else f'#{i}'


def _differs(g: Graph, a: int, b: int, depth: int = 0) -> str:
    """How instance a (draft) differs from b (Reactome), in words, by defining attribute."""
    na, nb = g.node(a), g.node(b)
    if na is None or nb is None or na.schema_class != nb.schema_class:
        return f'a {nb.schema_class if nb else "?"} in Reactome' if nb else 'not found'
    out = []
    for d in g.defs(na.schema_class):
        if d.reference:
            xa, xb = g.children(a, d.name), g.children(b, d.name)
            if sorted(map(repr, (g.sig(x) for x in xa))) == sorted(map(repr, (g.sig(x) for x in xb))):
                continue
            label = _LABEL.get(d.name, d.name)
            if d.name in ('compartment', 'activity', 'species', 'psiMod', 'cellType'):
                out.append(f'{label} ({", ".join(g.name(x) for x in xa) or "none"} here, '
                           f'{", ".join(g.name(x) for x in xb) or "none"} in Reactome)')
            elif len(xa) == 1 and len(xb) == 1 and depth < 2 and g.core(xa[0]) == g.core(xb[0]):
                out.append(f'{label}: {g.name(xa[0])} differs in {_differs(g, xa[0], xb[0], depth + 1)}')
            else:
                out.append(label)
        elif d.name in ('startCoordinate', 'endCoordinate'):
            ca, cb = g.coordinates(a), g.coordinates(b)
            if d.name == 'startCoordinate' and ca != cb:
                say = lambda c: 'the whole chain' if c == 'full' else c
                out.append(f'residues ({say(ca)} here, {say(cb)} in Reactome)')
        else:
            va = sorted(map(str, g.node(a).values.get(d.name, [])))
            vb = sorted(map(str, g.node(b).values.get(d.name, [])))
            if va != vb:
                out.append(f'{_LABEL.get(d.name, d.name)} ({", ".join(va) or "none"} here, {", ".join(vb) or "none"} '
                           f'in Reactome)')
    return '; '.join(out) or 'details'


def compare_list(g: Graph, mine: List[int], theirs: List[int]) -> Tuple[float, str]:
    """(score 0-1, words) for one defining attribute holding a list of instances (inputs, outputs, catalysts)."""
    if not mine and not theirs:
        return 1.0, 'none on either side'
    a = collections.Counter(repr(g.sig(i)) for i in mine)
    b = collections.Counter(repr(g.sig(i)) for i in theirs)
    if a == b:
        return 1.0, 'identical'
    # take out the identical ones, then pair the rest that are the same molecules assembled or placed differently
    left_a = [i for i in mine]
    left_b = [i for i in theirs]
    for s in (a & b).elements():
        left_a.remove(next(i for i in left_a if repr(g.sig(i)) == s))
        left_b.remove(next(i for i in left_b if repr(g.sig(i)) == s))
    exact = sum((a & b).values())
    notes, close = [], 0
    for i in list(left_a):
        j = next((j for j in left_b if g.core(j) == g.core(i) and g.core(i)
                  and g.node(i) and g.node(j) and g.node(i).schema_class == g.node(j).schema_class), None)
        if j is not None:
            close += 1
            notes.append(f'{g.name(i)} is {g.name(j)} in Reactome: differs in {_differs(g, i, j)}')
            left_a.remove(i)
            left_b.remove(j)
    if left_a:
        notes.append('only here: ' + ', '.join(g.name(i) for i in left_a))
    if left_b:
        notes.append('only in Reactome: ' + ', '.join(g.name(i) for i in left_b))
    n = max(len(mine), len(theirs))
    # what is left: some credit for an instance of the same kind sharing molecules (Ptch1:Smurf1 against
    # Ptch1:Smurf1/2), or a set and one of its members (Smurf1 against Smurf1/2); not a protein against a complex
    partial, rest = 0.0, list(left_b)
    for i in left_a:
        best, bj = 0.0, None
        for j in rest:
            ci, cj, ki, kj = g.core(i), g.core(j), g.node(i), g.node(j)
            if not (ki and kj) or not (ki.schema_class == kj.schema_class or
                                       (_is_set(kj.schema_class) and not (ci - cj)) or
                                       (_is_set(ki.schema_class) and not (cj - ci))):
                continue
            union = sum((ci | cj).values())
            jac = sum((ci & cj).values()) / union if union else 0.0
            if jac > best:
                best, bj = jac, j
        if bj is not None:
            partial += 0.4 * best
            rest.remove(bj)
            notes.append(f'{g.name(i)} shares molecules with {g.name(bj)} ({best:.0%})')
    score = (exact + 0.75 * close + partial) / n
    head = (f'{exact} of {n} identical' if exact else 'none identical') + (f', {close} the same molecules' if close else '')
    return score, head + ('; ' + '; '.join(notes) if notes else '')


def compare_reactions(g: Graph, draft_id: int, event_id: int) -> Tuple[bool, float, Dict[str, str], List[str]]:
    """(identical?, score, {attribute: words}, reasons) for a draft reaction against an existing event, on the draft
    reaction's defining attributes (a BlackBoxEvent in Reactome is compared on the same attributes)."""
    cls = g.node(draft_id).schema_class
    defs = g.defs(cls)
    same = g.sig(draft_id, defs) == g.sig(event_id, defs)
    unit_note = []
    if not same and not _names_active_unit(g, draft_id):
        # the draft does not say which part of a catalyst or regulator acts: Reactome naming one is no difference
        g.ignore = frozenset({'activeUnit'})
        try:
            same = g.sig(draft_id, defs) == g.sig(event_id, defs)
        finally:
            g.ignore = frozenset()
        unit_note = ['Reactome also names the active unit, which the draft does not'] if same else []
    detail, scores, reasons, disease = {}, [], [], False
    for d in defs:
        if not d.reference:
            continue
        s, words = compare_list(g, g.children(draft_id, d.name), g.children(event_id, d.name))
        detail[d.name] = words
        if d.name == 'entityFunctionalStatus':
            disease = s < 1
            continue
        if words == 'none on either side':        # agreeing on having none is no evidence of being the same reaction
            continue
        scores.append(s)
        reasons.append(f'{_LABEL.get(d.name, d.name)}: {words}')
    if same:
        return True, 1.0, detail, unit_note
    score = sum(scores) / len(scores) if scores else 0.0
    if disease:                                   # the same molecules in a disease variant are not this reaction
        score *= 0.5
        reasons.append('Reactome\'s is a disease variant (entityFunctionalStatus differs)')
    return False, score, detail, reasons


def _names_active_unit(g: Graph, rid: int) -> bool:
    """Does the draft reaction name an active unit for its catalyst or a regulator?"""
    kids = g.children(rid, 'catalystActivity') + g.children(rid, 'regulatedBy')
    return any(g.children(k, 'activeUnit') for k in kids)
