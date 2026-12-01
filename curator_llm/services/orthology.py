"""Reactions shown in a model organism, and the human reactions Reactome infers from them.

Reactome annotates human biology. When a paper's experiments are in mouse (or rat, fly, yeast ...), curators annotate
the mouse reaction with the mouse proteins, citing the paper, and a human reaction with the human orthologs that is
`inferredFrom` the mouse one; only the human reaction goes into the pathway (Yue et al. 2014, PMID 24925320: "Smurf1/2
ubiquitinates Ptch1" [Mus musculus] -> "SMURF1/2 ubiquitinates PTCH1" [Homo sapiens]).

The draft holds what the paper shows: the mouse molecules (`EwasSpec.species`), each with its human counterpart
(`EwasSpec.ortholog`, resolved like any human entity). The human reactions are derived when instances are emitted
(`human_counterparts`), so a curator reviews and edits each finding once and the human copy always follows it.

A pathogen's molecules (a viral protein in a host-pathogen paper) are not a model organism: their reactions stay human,
with the pathogen as relatedSpecies (emitter._container_species)."""
import re
from typing import Dict, List, Optional, Set, Tuple

from curator_llm.models.reactome import ComplexSpec, DefinedSetSpec, EwasSpec, ReactomeDraft, ReactionSpec

HUMAN = 'Homo sapiens'
SUFFIX = '__human'          # key of a derived human participant or reaction: "<model key>__human"

# Organisms Reactome curates experiments in and infers human events from (named as Reactome's Species are).
MODEL_ORGANISMS = frozenset({
    'Mus musculus', 'Rattus norvegicus', 'Bos taurus', 'Sus scrofa', 'Canis familiaris', 'Oryctolagus cuniculus',
    'Cricetulus griseus', 'Macaca mulatta', 'Gallus gallus', 'Xenopus laevis', 'Xenopus tropicalis', 'Danio rerio',
    'Drosophila melanogaster', 'Caenorhabditis elegans', 'Saccharomyces cerevisiae', 'Schizosaccharomyces pombe',
    'Dictyostelium discoideum'})
_COMMON = {'human': HUMAN, 'humans': HUMAN, 'h. sapiens': HUMAN, '9606': HUMAN,
           'mouse': 'Mus musculus', 'mice': 'Mus musculus', 'murine': 'Mus musculus', 'm. musculus': 'Mus musculus',
           '10090': 'Mus musculus', 'rat': 'Rattus norvegicus', 'rats': 'Rattus norvegicus',
           'r. norvegicus': 'Rattus norvegicus', '10116': 'Rattus norvegicus', 'bovine': 'Bos taurus',
           'cow': 'Bos taurus', 'pig': 'Sus scrofa', 'porcine': 'Sus scrofa', 'dog': 'Canis familiaris',
           'canine': 'Canis familiaris', 'canis lupus familiaris': 'Canis familiaris', 'rabbit': 'Oryctolagus cuniculus',
           'hamster': 'Cricetulus griseus', 'chinese hamster': 'Cricetulus griseus', 'rhesus macaque': 'Macaca mulatta',
           'chicken': 'Gallus gallus', 'xenopus': 'Xenopus laevis', 'frog': 'Xenopus laevis',
           'zebrafish': 'Danio rerio', 'fly': 'Drosophila melanogaster', 'drosophila': 'Drosophila melanogaster',
           'fruit fly': 'Drosophila melanogaster', 'worm': 'Caenorhabditis elegans', 'c. elegans': 'Caenorhabditis elegans',
           'yeast': 'Saccharomyces cerevisiae', 'budding yeast': 'Saccharomyces cerevisiae',
           's. cerevisiae': 'Saccharomyces cerevisiae', 'fission yeast': 'Schizosaccharomyces pombe',
           's. pombe': 'Schizosaccharomyces pombe'}
_MODEL_LOWER = {m.lower(): m for m in MODEL_ORGANISMS}


def organism_name(name: Optional[str]) -> Optional[str]:
    """The Latin name for a common or Latin organism name ("mouse", "mus musculus" -> "Mus musculus"); other names are
    returned stripped, unchanged; empty -> None."""
    if not name or not str(name).strip():
        return None
    n = str(name).strip()
    return _COMMON.get(n.lower()) or _MODEL_LOWER.get(n.lower()) or n


def is_model_organism(species: Optional[str]) -> bool:
    return organism_name(species) in MODEL_ORGANISMS


def default_ortholog_name(p: EwasSpec) -> str:
    """The human gene symbol is usually the mouse/rat one in upper case (Smurf1 -> SMURF1); genes and transcripts keep
    their suffix ("Ptch1 gene" -> "PTCH1 gene")."""
    m = re.match(r'^(.*?)(\s+(?:gene|mRNA|RNA|transcript))?$', p.name, flags=re.I)
    return m.group(1).upper() + (m.group(2) or '')


def sync(p: EwasSpec) -> None:
    """Keep the human counterpart in step with the model organism's molecule: same compartment, same kind of molecule,
    same modified residues. An existing instance found for an earlier compartment or modification no longer holds."""
    o = p.ortholog
    if o is None:
        return
    before = (o.compartment.db_id if o.compartment else None, o.compartment_name,
              [(m.psi_mod, m.coordinate) for m in o.modifications])
    o.key = p.key + SUFFIX
    o.species, o.species_ref, o.molecule = HUMAN, None, p.molecule
    o.compartment, o.compartment_name = p.compartment, p.compartment_name
    o.compartment_source, o.compartment_quote = p.compartment_source, p.compartment_quote
    o.modifications = [m.model_copy(deep=True) for m in p.modifications]
    o.cell_types, o.cell_type_name, o.cell_type_quote = list(p.cell_types), p.cell_type_name, p.cell_type_quote
    o.cell_type_terms = [t.model_copy() for t in p.cell_type_terms]
    o.ortholog = None
    if before != (o.compartment.db_id if o.compartment else None, o.compartment_name,
                  [(m.psi_mod, m.coordinate) for m in o.modifications]):
        o.existing = None


def reaction_keys(r: ReactionSpec) -> List[str]:
    return list(r.inputs) + list(r.outputs) + [g.regulator for g in r.regulations] + \
        ([r.catalyst.entity] if r.catalyst else [])


def organisms(draft: ReactomeDraft, keys, seen: Optional[Set[str]] = None) -> Set[str]:
    """The organisms of the proteins, genes and transcripts among these participants and inside their complexes/sets."""
    seen = set() if seen is None else seen
    out: Set[str] = set()
    for k in keys:
        p = draft.participants.get(k)
        if p is None or k in seen:
            continue
        seen.add(k)
        if isinstance(p, EwasSpec):
            out.add(organism_name(p.species) or HUMAN)
        elif isinstance(p, (ComplexSpec, DefinedSetSpec)):
            out |= organisms(draft, p.components if isinstance(p, ComplexSpec) else p.members, seen)
    return out


def reaction_organism(draft: ReactomeDraft, r: ReactionSpec) -> Optional[str]:
    """The model organism a reaction is shown in: all its proteins/genes/transcripts are of that one organism. None for
    a human reaction, a host-pathogen one, or one mixing organisms (`mixed_organisms` reports those)."""
    orgs = organisms(draft, reaction_keys(r))
    if len(orgs) == 1:
        (o,) = orgs
        return o if o in MODEL_ORGANISMS else None
    return None


def mixed_organisms(draft: ReactomeDraft, r: ReactionSpec) -> List[str]:
    """The organisms of a reaction that mixes a model organism's molecules with another organism's (human SMURF1 with
    mouse Ptch1): a curator should make them one organism. Empty when it does not."""
    orgs = organisms(draft, reaction_keys(r))
    return sorted(orgs) if len(orgs) > 1 and orgs & MODEL_ORGANISMS else []


def _rename(text: str, names: Dict[str, str]) -> str:
    """Model-organism names -> human ones in a name ("Smurf1 ubiquitinates Ptch1" -> "SMURF1 ubiquitinates PTCH1")."""
    for old in sorted(names, key=len, reverse=True):
        if old != names[old]:
            text = re.sub(r'(?<![A-Za-z0-9])' + re.escape(old) + r'(?![A-Za-z0-9])', names[old], text, flags=re.I)
    return text


def human_counterparts(draft: ReactomeDraft) -> Tuple[ReactomeDraft, List[str]]:
    """A copy of the draft with, for each new reaction shown in a model organism, a human reaction inferredFrom it
    (key "<key>__human"), built from the human counterparts of its molecules (and of the complexes and sets holding
    them). The human reaction takes the model one's place in the pathway; the model reaction stays out of it, as in
    Reactome. Returns (draft, notes); the draft itself is returned when nothing is to be inferred."""
    targets = [r for r in draft.reactions if r.existing is None and reaction_organism(draft, r)]
    if not targets:
        return draft, []
    d = draft.model_copy(deep=True)
    notes: List[str] = []
    mapped: Dict[str, Optional[str]] = {}
    names: Dict[str, str] = {}

    def human(key: str) -> Optional[str]:
        """The human participant for this one: itself when nothing in it is of a model organism, None when a part has
        no human counterpart."""
        if key in mapped:
            return mapped[key]
        mapped[key] = key                                   # a complex containing itself must not recurse forever
        p = d.participants.get(key)
        out: Optional[str] = key
        if isinstance(p, EwasSpec) and is_model_organism(p.species):
            if p.ortholog is None:
                out = None
            else:
                sync(p)
                out = key + SUFFIX
                d.participants[out] = p.ortholog.model_copy(deep=True, update={'key': out})
                names[p.name] = p.ortholog.name
        elif isinstance(p, (ComplexSpec, DefinedSetSpec)):
            parts = p.components if isinstance(p, ComplexSpec) else p.members
            hs = [human(k) for k in parts]
            if None in hs:
                out = None
            elif hs != list(parts):
                out = key + SUFFIX
                field = 'components' if isinstance(p, ComplexSpec) else 'members'
                d.participants[out] = p.model_copy(deep=True, update={
                    'key': out, field: hs, 'name': _rename(p.name, names),
                    'existing': p.ortholog_existing if isinstance(p, DefinedSetSpec) else None})
        mapped[key] = out
        return out

    made: Dict[str, str] = {}
    for r in targets:
        keys = reaction_keys(r)
        hs = {k: human(k) for k in keys}
        missing = sorted({_missing_name(d, k) for k, v in hs.items() if v is None})
        if missing:
            notes.append(f'{r.name}: no human counterpart for {", ".join(missing)}, so the human reaction inferred from '
                         f'it was not made; give them a human ortholog')
            continue
        hk = r.key + SUFFIX
        made[r.key] = hk
        h = r.model_copy(deep=True, update={
            'key': hk, 'name': _rename(r.name, names), 'species': HUMAN, 'existing': None,
            'inputs': [hs[k] for k in r.inputs], 'outputs': [hs[k] for k in r.outputs],
            'evidence_ids': [], 'inferred_from': [], 'inferred_from_keys': [r.key]})
        if h.catalyst is not None:
            h.catalyst.entity = hs[h.catalyst.entity]
            h.catalyst.active_unit = human(h.catalyst.active_unit) if h.catalyst.active_unit else None
        for g in h.regulations:
            g.regulator = hs[g.regulator]
            g.active_unit = human(g.active_unit) if g.active_unit else None
        d.reactions.append(h)
        for x in d.reactions:
            if x.key == r.key:
                x.species = reaction_organism(d, r) or x.species
    for h in d.reactions:
        if h.inferred_from_keys and h.key.endswith(SUFFIX):
            h.preceding = [made.get(k, k) for k in h.preceding]
    if d.pathway is not None:
        for _, pw in d.pathway.walk():
            pw.reactions = list(dict.fromkeys(made.get(k, k) for k in pw.reactions))
    return d, notes


def _missing_name(d: ReactomeDraft, key: str) -> str:
    """The model-organism molecule(s) in this participant that have no human counterpart, for the note."""
    p = d.participants.get(key)
    if isinstance(p, EwasSpec):
        return p.name
    if isinstance(p, (ComplexSpec, DefinedSetSpec)):
        parts = p.components if isinstance(p, ComplexSpec) else p.members
        inner = [_missing_name(d, k) for k in parts
                 if isinstance(d.participants.get(k), (EwasSpec, ComplexSpec, DefinedSetSpec))
                 and _lacks(d, k, set())]
        return ', '.join(dict.fromkeys(inner)) or p.name
    return key


def _lacks(d: ReactomeDraft, key: str, seen: Set[str]) -> bool:
    if key in seen:
        return False
    seen.add(key)
    p = d.participants.get(key)
    if isinstance(p, EwasSpec):
        return is_model_organism(p.species) and p.ortholog is None
    if isinstance(p, (ComplexSpec, DefinedSetSpec)):
        return any(_lacks(d, k, seen) for k in (p.components if isinstance(p, ComplexSpec) else p.members))
    return False
