"""Details of each reaction that its quotes state, beyond its participants: how it was shown, the cell type it happens in,
which part of a catalyst or regulator complex does the work, and fragments the biology makes.

The MODEL reads only each reaction's own quotes (by evidence id) and reports, citing quote ids:
  contexts      per quote: the cells or material used, what was applied, the method. Reactome has no attribute for
                these, so CODE writes them as one sentence, `ReactionSpec.experimental_context`, which the emitter puts at
                the end of the summation ("Shown by co-immunoprecipitation and FRET in mouse embryonic fibroblasts
                (MEFs) treated with ShhN.") and keeps them on each Evidence (cell_system, treatments, assays).
  cell_type     the cell type the reaction happens in, in the organism's biology ("in primary cortical neurons"). Never a
                cell line or cells used as a test system (HEK293, HeLa, MEFs): those are conditions. Reactome's cellType
                is a DEFINING attribute of a molecule, so code gives the reaction's molecules a cell-type-specific copy
                where another reaction uses them without it. Mapped to Reactome's CellType instances; a cell type
                Reactome lacks is an issue (with its Cell Ontology id from OLS when found), not applied.
  active_units  for a catalyst or regulator that is a complex or set: the component that does the work (Reactome's
                activeUnit), only one of its own components.
  fragments     a participant that is a fragment the biology makes (a cleavage product), with its residue range;
                never an experimental construct.
CODE checks every claim: the quotes cited must be the reaction's own, the active unit a component of that complex, the
fragment range sensible. Anything else is dropped with an issue. One structured call per batch of reactions, the
instructions prompt-cached; model role 'details' (model_settings.py); DETAILS=0 turns the step off."""
import collections
import logging
import re
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Dict, List, Optional

from pydantic import BaseModel, Field

from curator_llm.models.reactome import (CellTypeTerm, ComplexSpec, DefinedSetSpec, EwasSpec, ExistingRef,
                                         ReactomeDraft)
from curator_llm.models.session import Issue

logger = logging.getLogger(__name__)
BATCH = 12
WORKERS = 4


class QuoteContext(BaseModel):
    quote: str = Field(..., description="The quote id, e.g. ev-012")
    system: Optional[str] = Field(None, description="The cells, tissue or material the experiment used, as the quote "
                                  "says: 'mouse embryonic fibroblasts (MEFs)', 'HEK293T cells', 'recombinant proteins in "
                                  "vitro', 'mouse cerebellum'. Null if the quote does not say")
    treatments: List[str] = Field(default_factory=list, description="What was applied: 'ShhN', 'CCCP', 'siRNA against "
                                  "Smurf1', 'cycloheximide'. Empty if none")
    assays: List[str] = Field(default_factory=list, description="The method: 'co-immunoprecipitation', 'FRET', 'in vitro "
                              "kinase assay', 'immunofluorescence'. Empty if the quote does not say")


class CellTypeClaim(BaseModel):
    quotes: List[str] = Field(..., description="Ids of the quotes that show it")
    reason: str
    cell_type: str = Field(..., description="Cell Ontology name: 'neuron', 'cardiac muscle cell', 'hepatocyte'")


class ActiveUnit(BaseModel):
    entity: str = Field(..., description="Key of the catalyst or regulator complex/set")
    quotes: List[str]
    reason: str
    component: str = Field(..., description="Key of the component that does the work, one of those listed for it")


class Fragment(BaseModel):
    participant: str
    quotes: List[str]
    start: int
    end: int


class ReactionDetails(BaseModel):
    reaction: str
    contexts: List[QuoteContext] = Field(default_factory=list)
    cell_type: Optional[CellTypeClaim] = None
    active_units: List[ActiveUnit] = Field(default_factory=list)
    fragments: List[Fragment] = Field(default_factory=list)


class DetailsBatch(BaseModel):
    reactions: List[ReactionDetails] = Field(default_factory=list)


INSTRUCTIONS = """You read the quotes that support each reaction of a Reactome draft and report what they state. Use ONLY
the quotes given for that reaction; every claim cites the ids of the quotes it rests on. Leave out what they do not say.

For each reaction:
1. contexts: one entry per quote id. These become one sentence in Reactome's summation, so keep them short and plain.
   system: the cells, tissue or material, named once, with a genotype only when it matters to the result ("MEFs",
   "Smurf1/2-deficient MEFs", "HEK293 cells", "purified recombinant proteins", "mouse cerebellum"); null if not stated.
   treatments: only agents applied to the cells or proteins: a ligand, drug, inhibitor, siRNA or knockdown ("ShhN",
   "MG132", "chloroquine", "Smurf1/2 siRNA"). NOT expressed or tagged constructs, mutants, controls, reagents of the
   assay itself (HA-Ub, an ATP regeneration system), or the proteins studied. [] if none.
   assays: the method, by its standard short name, once each ("co-immunoprecipitation", "FRET", "immunofluorescence
   microscopy", "in vitro ubiquitination assay", "sucrose gradient fractionation", "luciferase reporter assay"); not
   read-outs or analysis steps (western blot of an IP, a colocalization coefficient). [] if not stated.
2. cell_type: ONLY when the quotes show the reaction happening in a particular cell type as part of the organism's
   biology ("in primary cortical neurons", "in cardiomyocytes in vivo", "in naive CD4 T cells"). A cell line or cells
   used as a test system (HEK293, HeLa, COS-7, MEFs, NIH-3T3, insect cells, yeast as an expression host) is NOT a cell
   type: it is a condition (put it in contexts). Give the Cell Ontology name ("neuron", "cardiac muscle cell"). Null
   otherwise; null is the usual answer.
3. active_units: for a catalyst or regulator that is a complex or a set, the component the quotes show does the work
   (the kinase subunit, the E3 ligase in the complex). component must be one of the keys listed as its parts. Leave it
   out when the quotes do not say which part acts.
4. fragments: a participant that is a FRAGMENT the biology produces (a cleavage product, a processed chain), with the
   residue range the quotes state. Never an experimental construct (a truncation mutant, a tagged fragment)."""


def _parts(draft: ReactomeDraft, key: str) -> List[str]:
    p = draft.participants.get(key)
    return list(p.components if isinstance(p, ComplexSpec) else p.members if isinstance(p, DefinedSetSpec) else [])


def prompt_for(draft: ReactomeDraft, reactions, evidence: Dict[str, Any]) -> str:
    P, lines = draft.participants, []
    for r in reactions:
        rows = []
        roles = [('input', k) for k in r.inputs] + [('output', k) for k in r.outputs]
        roles += [('catalyst', r.catalyst.entity)] if r.catalyst else []
        roles += [(f'{g.kind} regulator', g.regulator) for g in r.regulations]
        for role, k in roles:
            if k not in P:
                continue
            parts = _parts(draft, k)
            inner = f'; parts: {", ".join(f"{x}={P[x].name}" for x in parts if x in P)}' if parts else ''
            rows.append(f'    {role}: {k} = {P[k].name} ({P[k].kind}){inner}')
        quotes = [f'    [{i}] {evidence[i].quote}' for i in r.evidence_ids if i in evidence]
        lines.append(f'- {r.key}: {r.name}\n' + '\n'.join(rows) + '\n  quotes:\n' + '\n'.join(quotes or ['    (none)']))
    return 'REACTIONS\n' + '\n'.join(lines)


def _ask(model, batch: str):
    from langchain_core.callbacks import UsageMetadataCallbackHandler
    from langchain_core.messages import HumanMessage
    counter = UsageMetadataCallbackHandler()
    msg = HumanMessage(content=[{'type': 'text', 'text': INSTRUCTIONS, 'cache_control': {'type': 'ephemeral'}},
                                {'type': 'text', 'text': batch}])
    out = model.with_structured_output(DetailsBatch, method='json_schema').invoke([msg], config={'callbacks': [counter]})
    return out, counter.usage_metadata


MAX_ITEMS = 3                 # per list in the sentence: it is a summary, the quotes keep the rest


def _distinct(items: List[str]) -> List[str]:
    """Each once, ignoring case; one another names contains is dropped ("colocalization" when "confocal
    colocalization" is there); at most MAX_ITEMS, the most often named first."""
    counts = collections.Counter(i.strip() for i in items if i and i.strip())
    names = sorted(counts, key=lambda x: -counts[x])
    low = {n: n.lower() for n in names}
    keep = []
    for n in names:
        if any(low[n] != k.lower() and re.search(r'\b' + re.escape(low[n]) + r'\b', k.lower()) for k in names):
            continue
        if low[n] not in {k.lower() for k in keep}:
            keep.append(n)
    return keep[:MAX_ITEMS]


def _join(items: List[str]) -> str:
    return items[0] if len(items) == 1 else ', '.join(items[:-1]) + ' and ' + items[-1] if items else ''


def context_sentence(evs) -> str:
    """One sentence on how the paper showed it, from its quotes' conditions (the paper's own data only)."""
    evs = [e for e in evs if (e.cell_system or e.assays or e.treatments) and getattr(e.claim_origin, 'value', '') != 'cited']
    assays = _join(_distinct([a for e in evs for a in e.assays]))
    systems = _join(_distinct([e.cell_system for e in evs if e.cell_system]))
    treats = _join(_distinct([t for e in evs for t in e.treatments]))
    if not (assays or systems):
        return f'Experimental treatment: {treats}.' if treats else ''
    out = 'Shown' + (f' by {assays}' if assays else '') + (f' in {systems}' if systems else '')
    return out + (f', with {treats}' if treats else '') + '.'


def _cell_ids(p) -> List[str]:
    return sorted([f'db:{c.db_id}' for c in p.cell_types] + [t.identifier for t in p.cell_type_terms])


def _cell_type_copy(draft: ReactomeDraft, r, key: str, cell, name: str, quote: str) -> str:
    """The participant `key` as a molecule of this cell type (an existing CellType, ExistingRef, or a new one from the
    Cell Ontology, CellTypeTerm), for reaction `r`: itself when only r uses it (and it has no other cell type), else an
    existing copy with this cell type or a new one (r, and a complex it forms, use the copy)."""
    from curator_llm.services.compartments import _swap
    P = draft.participants
    p = P[key]
    new = isinstance(cell, CellTypeTerm)
    ident = cell.identifier if new else f'db:{cell.db_id}'

    def give(x):
        x.cell_types, x.cell_type_terms = ([] if new else [cell]), ([cell] if new else [])
        x.cell_type_name, x.cell_type_quote, x.existing = name, quote, None
    if _cell_ids(p) == [ident]:
        return key
    used_elsewhere = any(key in (x.inputs + x.outputs + ([x.catalyst.entity] if x.catalyst else []) +
                                 [g.regulator for g in x.regulations]) for x in draft.reactions if x.key != r.key)
    if not _cell_ids(p) and not used_elsewhere:
        give(p)
        return key
    slug = re.sub(r'[^a-z0-9]+', '_', (cell.name if new else cell.display_name).lower()).strip('_')
    new_key = f'{key}_{slug}'
    if new_key not in P:
        copy = p.model_copy(deep=True)
        copy.key = new_key
        give(copy)
        P[new_key] = copy
    _swap(r, key, new_key, draft)
    return new_key


def _resolve_cell_type(name: str, find_cell_type, ontology, find_reference_database):
    """(an existing CellType ExistingRef, or a CellTypeTerm to create, or None; words for the issue). Reactome by name
    first; else the Cell Ontology (then UBERON) by exact label or synonym, and Reactome again by that term's id (it may
    hold it under another name); else a new CellType from the term, with the attributes the ontology gives."""
    row = find_cell_type(name) if find_cell_type else None
    if row is not None:
        return _existing(row, name), ''
    terms = getattr(ontology, 'cell_type_terms', None)
    if terms is None:
        return None, 'no ontology service to look it up in'
    try:
        term, close = terms(name)
    except Exception as e:
        return None, f'the ontology lookup failed ({type(e).__name__})'
    if term is None:
        near = '; '.join(f'{t["identifier"]} {t["label"]}' for t in close)
        return None, f'no Cell Ontology or UBERON term is named so' + (f' (close: {near})' if near else '')
    row = find_cell_type(term['identifier']) if find_cell_type else None
    if row is not None:
        return _existing(row, name), ''
    db = term['identifier'].split(':')[0].upper()
    ref_db = find_reference_database(db) if find_reference_database else None
    return CellTypeTerm(identifier=term['identifier'], name=term['label'] or name, definition=term.get('definition', ''),
                        synonyms=[x for x in term.get('synonyms', []) if x], reference_database=ref_db), ''


def _existing(row, name) -> ExistingRef:
    return ExistingRef(db_id=row['dbId'], display_name=row.get('displayName', name),
                       schema_class=row.get('schemaClassName', 'CellType'))


def add_details(draft: ReactomeDraft, evidence: Dict[str, Any], model, find_cell_type: Optional[Callable] = None,
                ontology=None, usage: Optional[list] = None,
                find_reference_database: Optional[Callable] = None) -> List[Issue]:
    """Ask, check and apply (see the module docstring). `draft` and the Evidence objects are changed in place.
    `find_cell_type(name or CL/UBERON id)` -> Reactome CellType row or None; `ontology`: an OntologyClient with
    cell_type_terms, to make a CellType Reactome lacks from the Cell Ontology / UBERON; `find_reference_database("CL")` ->
    Reactome's ReferenceDatabase for it."""
    rxs = [r for r in draft.reactions if any(i in evidence for i in r.evidence_ids)]
    if not rxs:
        return []
    batches = [prompt_for(draft, rxs[i:i + BATCH], evidence) for i in range(0, len(rxs), BATCH)]
    first = _ask(model, batches[0])                       # writes the cache the other calls read
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        answers = [first] + list(pool.map(lambda b: _ask(model, b), batches[1:]))
    if usage is not None:
        from curator_llm.models.usage import UsageEntry
        for _, meta in answers:
            for name, u in meta.items():
                d = u.get('input_token_details') or {}
                read = d.get('cache_read') or 0
                write = d.get('cache_creation') or 0
                usage.append(UsageEntry(step='details', calls=1, model=name,
                                        input_tokens=max(0, u.get('input_tokens', 0) - read - write),
                                        output_tokens=u.get('output_tokens', 0), cache_read_tokens=read,
                                        cache_write_tokens=write))
    by_key = {r.key: r for r in rxs}
    issues: List[Issue] = []
    P = draft.participants
    for out, _ in answers:
        for rd in (out.reactions if isinstance(out, DetailsBatch) else []):
            r = by_key.get(rd.reaction)
            if r is None:
                continue
            own = set(r.evidence_ids)
            cited = lambda ids: [i for i in ids if i in own and i in evidence]
            for c in rd.contexts:                                    # conditions, on the quote itself
                if c.quote in own and c.quote in evidence:
                    e = evidence[c.quote]
                    e.cell_system = (c.system or '').strip() or None
                    e.treatments = [t.strip() for t in c.treatments if t.strip()]
                    e.assays = [a.strip() for a in c.assays if a.strip()]
            r.experimental_context = context_sentence([evidence[i] for i in r.evidence_ids if i in evidence])
            for a in rd.active_units:
                q = cited(a.quotes)
                targets = ([r.catalyst] if r.catalyst and r.catalyst.entity == a.entity else []) + \
                          [g for g in r.regulations if g.regulator == a.entity]
                if not q or not targets or a.component not in _parts(draft, a.entity):
                    issues.append(Issue(source='details', severity='info', code='active_unit_rejected', reaction_key=r.key,
                                        message=f'{r.name}: active unit {a.component} of {a.entity} not set: it must be '
                                                f'one of that complex\'s parts, shown by one of the reaction\'s quotes'))
                    continue
                for t in targets:
                    t.active_unit = a.component
            for f in rd.fragments:
                p = P.get(f.participant)
                q = cited(f.quotes)
                if not q or not isinstance(p, EwasSpec) or not (0 < f.start < f.end) or f.participant not in (
                        r.inputs + r.outputs):
                    continue
                p.start_coordinate, p.end_coordinate = f.start, f.end
                p.coordinates_source, p.coordinates_quote = 'paper', evidence[q[0]].quote
                issues.append(Issue(source='details', severity='info', code='fragment_from_paper', reaction_key=r.key,
                                    participant_key=f.participant,
                                    message=f'{p.name}: residues {f.start}-{f.end}, a fragment the paper describes; check it'))
            ct = rd.cell_type
            q = cited(ct.quotes) if ct else []
            if ct and q and ct.cell_type.strip():
                name = ct.cell_type.strip()
                cell, why = _resolve_cell_type(name, find_cell_type, ontology, find_reference_database)
                if cell is None:
                    issues.append(Issue(source='details', severity='warning', code='cell_type_not_in_reactome',
                                        reaction_key=r.key,
                                        message=f'{r.name}: the paper shows it in {name}, which is not a CellType in '
                                                f'Reactome, and {why}; set the cell type of its molecules by hand'))
                    continue
                label = cell.name if isinstance(cell, CellTypeTerm) else cell.display_name
                keys = r.inputs + r.outputs + ([r.catalyst.entity] if r.catalyst else [])
                for k in dict.fromkeys(k for k in keys if isinstance(P.get(k), (EwasSpec, ComplexSpec, DefinedSetSpec))):
                    _cell_type_copy(draft, r, k, cell, name, evidence[q[0]].quote)
                made = (f'; Reactome has no CellType for it, so a new one is made from {cell.identifier} ({label})'
                        + ('' if cell.reference_database else ': set its referenceDatabase')
                        if isinstance(cell, CellTypeTerm) else '')
                issues.append(Issue(source='details', severity='info', code='cell_type_from_paper', reaction_key=r.key,
                                    message=f'{r.name}: shown in {label} ({ct.reason}); its molecules are '
                                            f'{label}-specific instances{made}'))
    return issues
