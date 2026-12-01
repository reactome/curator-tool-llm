"""Extracted reactions -> typed ReactomeDraft (one structured LLM call, then code).

The LLM only does what needs judgement: classify participants (protein / small molecule / complex /
set), split modified forms into base entity + residue modification, and wire reactions to those
participants. Everything checkable is taken from the input or done in code afterwards: PMIDs,
summation text and evidence ids come from the source reaction (matched by `source_index`, never by
name), identifiers come from the resolvers.
"""
import json
import logging
from typing import Any, Dict, List, Literal, Optional, Tuple

from langchain_core.callbacks import UsageMetadataCallbackHandler
from pydantic import BaseModel, Field

from curator_llm.models.reactome import (CatalystSpec, ComplexSpec, DefinedSetSpec, EwasSpec, GoActivity,
                                         ModifiedResidueSpec, PathwaySpec, ReactionSpec, ReactomeDraft,
                                         RegulationSpec, SimpleEntitySpec)
from curator_llm.models.usage import UsageEntry
from curator_llm.services.orthology import is_model_organism, organism_name
from curator_llm.services.resolvers import PSI_MOD
from curator_llm.services.sources import record_pmids as _record_pmids

logger = logging.getLogger(__name__)


# ── what the LLM returns ───────────────────────────────────────────────────
class LlmModification(BaseModel):
    psi_mod: str = Field(..., description="PSI-MOD id from the allowed list, e.g. MOD:00046")
    residue: Optional[str] = Field(None, description="One-letter amino acid, e.g. S")
    coordinate: Optional[int] = Field(None, description="Residue position in the protein, e.g. 65")


class LlmEntity(BaseModel):
    key: str = Field(..., description="Short unique handle, e.g. pink1, ub, p_ub_s65")
    kind: Literal['protein', 'gene', 'rna', 'small_molecule', 'complex', 'set']
    name: str = Field(..., description="Plain entity name (gene symbol for proteins), no tags, no modification text")
    uniprot: Optional[str] = Field(None, description="UniProt accession ONLY if it was given to you; otherwise null")
    chebi: Optional[str] = Field(None, description="ChEBI id ONLY if certain; otherwise null")
    compartment: Optional[str] = Field(None, description="Compartment name ONLY if the reaction states it; otherwise null")
    species: Optional[str] = Field(None, description="Organism of a protein, gene or rna that is NOT human: the model "
                                   "organism it was studied in (e.g. 'Mus musculus') or a pathogen (e.g. 'Human "
                                   "herpesvirus 8'); null for human ones")
    human_ortholog: Optional[str] = Field(None, description="For a model organism's protein, gene or rna only: the "
                                          "official HUMAN gene symbol of its ortholog (mouse Smurf1 -> SMURF1, fly ptc "
                                          "-> PTCH1); null otherwise")
    modifications: List[LlmModification] = Field(default_factory=list)
    components: List[str] = Field(default_factory=list, description="Entity keys, for complexes")
    members: List[str] = Field(default_factory=list, description="Entity keys, for sets")


class LlmCatalyst(BaseModel):
    entity: str = Field(..., description="Entity key of the enzyme that directly performs the reaction")
    go_function: Optional[str] = Field(None, description="GO molecular function label, e.g. protein kinase activity")


class LlmRegulation(BaseModel):
    kind: Literal['positive', 'negative', 'requirement']
    regulator: str = Field(..., description="Entity key")
    note: Optional[str] = Field(None, description="Copy the input's condition note, if any")


class LlmReaction(BaseModel):
    source_index: int = Field(..., description="Index of the input reaction this converts (0-based)")
    name: str
    reaction_type: Literal['transition', 'binding', 'dissociation', 'omitted', 'blackBoxEvent'] = 'transition'
    inputs: List[str] = Field(default_factory=list, description="Entity keys")
    outputs: List[str] = Field(default_factory=list, description="Entity keys")
    catalyst: Optional[LlmCatalyst] = None
    regulations: List[LlmRegulation] = Field(default_factory=list)
    preceding_source_indexes: List[int] = Field(default_factory=list,
                                                description="Input indexes of reactions this one directly follows, only if the input says so")


class DraftExtraction(BaseModel):
    entities: List[LlmEntity] = Field(default_factory=list)
    reactions: List[LlmReaction] = Field(default_factory=list)


def _items(reactions: List[dict]) -> List[Dict[str, Any]]:
    """What the model sees: no quotes (they are looked up by evidence id later)."""
    out = []
    for i, r in enumerate(reactions):
        a = r.get('annotation_result', r)
        keep = {k: a.get(k) for k in ('name', 'reactionType', 'input', 'output', 'catalystActivity',
                                      'regulatedBy', 'compartment', 'condition', 'relationships')
                if a.get(k) not in (None, '', [], {})}
        summ = a.get('summation')
        keep['summation'] = (summ[0].get('text') if isinstance(summ, list) and summ and isinstance(summ[0], dict)
                             else summ.get('text') if isinstance(summ, dict) else summ) or ''
        pm = _record_pmids(r)
        item = {'index': i, 'pmid': pm[0] if pm else None, 'reaction': keep}
        species = sorted({organism_name(m.get('experimental_species')) for m in (a.get('evidence_details') or {}).values()
                          if isinstance(m, dict) and organism_name(m.get('experimental_species'))})
        if species:
            item['experimental_species'] = species
        out.append(item)
    return out


def build_prompt(gene: str, reactions: List[dict], accession: Optional[str]) -> str:
    mods = '\n'.join(f'  {k}: {v[0]}' for k, v in PSI_MOD.items())
    acc = (f"The UniProt accession of {gene} is {accession}; set it on the {gene} protein entity. "
           f"Leave uniprot null for every other protein (code looks those up).") if accession else \
          "Leave uniprot null for every protein (code looks them up)."
    return f"""You are a Reactome biocurator. Below are biochemical reactions already extracted from the
literature for {gene}. Convert them into typed participants and reactions. Do NOT add, drop, merge or
re-derive reactions: return exactly one output reaction per input reaction, with its source_index.

{acc}

PARTICIPANTS (entities)
- kind: protein | gene | rna | small_molecule | complex | set. One entity per DISTINCT molecular species, reused
  across reactions.
- small_molecule is ONLY for a chemical compound (ATP, NAD+, nicotinamide, a drug such as FK866 or resveratrol).
  A gene, a transcript or a protein is never a small_molecule, whatever the paper calls it.
- gene is the DNA of a gene, named "<SYMBOL> gene" (e.g. "PER2 gene"). Use it when a reaction acts ON the gene: a
  transcription factor binding it, chromatin or DNA modification at it, or the template of transcription. A
  promoter, enhancer, E-box, response element or intron is a region OF a gene, not an entity of its own: use the gene
  entity and say which element in the reaction name and summation. Never create "Per2 promoter E-box" or "Nampt
  promoter/first intron" entities.
- rna is a transcript of a gene, named "<SYMBOL> mRNA" (e.g. "PER2 mRNA"); other RNAs keep their own name
  (e.g. "miR-34a"). Use it for what transcription produces and for "expression"/"mRNA level" of a gene: an increase
  in Per2 expression is the "PER2 mRNA" entity, not a new entity. The protein is a separate protein entity.
- gene and rna entities never get uniprot or chebi. Keep the "gene"/"mRNA" suffix in the name so they stay distinct
  from the protein of the same symbol.
- Processes, phenotypes and measurements are NOT entities: "Per2 oscillation", "suppressed expression", "NAD+
  biosynthesis". They belong in the reaction name and summation.
- A MODIFIED protein is the base protein plus modifications, not a new name: "phospho-Ub (Ser65)" is
  entity name "UB" with modification MOD:00046, residue S, coordinate 65. The unmodified form is a separate
  entity (same name, no modifications). Use only these PSI-MOD ids, and only when the input states the
  residue and kind of modification:
{mods}
  If the modification is not in this list, keep the unmodified name and mention nothing invented.
- Names are plain: strip tags and fusion partners (HA-, His-, MBP-, GFP-); proteins use the gene symbol.
- A protein, gene or rna of a virus, bacterium or parasite (in a host-pathogen paper) is not human: set species to its
  organism (e.g. "Human herpesvirus 8" for KSHV, "Human gammaherpesvirus 4" for EBV, "Human immunodeficiency virus 1")
  and name it by its official UniProt gene name, which is often not what the paper calls it (KSHV LANA is "LANA1").
  Human molecules, and host molecules in such papers, leave species null.
- MODEL ORGANISMS. Each input reaction lists experimental_species: the organisms its experiments used. When they are
  all ONE non-human model organism (mouse, rat, zebrafish, Xenopus, chicken, fly, worm, yeast ...: mouse cells such as
  MEFs or NIH-3T3, mouse tissue, mouse proteins), the reaction is that organism's: its proteins, genes and rnas get
  species = the Latin name ("Mus musculus"), are named by THAT organism's gene symbol as the paper writes it (Smurf1,
  Ptch1), and get human_ortholog = the official human gene symbol of the ortholog (SMURF1, PTCH1). Code builds the
  human reaction from them. When a reaction has any human evidence (human cells such as HEK293 or HeLa, human
  proteins), or none is stated, it is human: species null, human gene symbols. A molecule used in both kinds of
  reaction is two entities (mouse Smurf1 and human SMURF1). A recombinant ortholog standing in for the human protein in
  an otherwise human study (an insect PINK1) is not a model-organism reaction: keep it human. Small molecules never
  have a species. All molecules of one reaction are of one organism (apart from a pathogen's).
- Complexes list their component entity keys. Sets list member keys. Do not create entities for phenotypes
  or measurements.
- SETS (Reactome DefinedSet). When the paper treats several molecules as ALTERNATIVES in the same role -- "Smurf1 or
  Smurf2", "Smurf1/2", "Smurf1/Smurf2", paralogs acting redundantly, either one shown to do the same thing in the same
  assay -- make ONE set entity: kind set, members = the alternatives' keys, named "<A>/<B>" in Reactome style (shared
  prefix once: "Smurf1/2", else "NEDD4L/SMURF2"). Use the set in their place: as the input, the catalyst, the regulator,
  and as the component of the complex formed ("Ptch1:Smurf1/2" has components ptch1 and the set). Never list
  alternatives as separate inputs of one reaction (that says both are consumed together) or as separate components of
  one complex, unless the paper shows them bound TOGETHER. Members are of one kind and one organism; each member is
  also an entity of its own.
- compartment: only when the reaction states where it happens or where the species is; else null.

REACTIONS
- inputs/outputs are entity keys. ATP/ADP and other cofactors are small_molecule entities when they are
  consumed or produced. A phosphorylation consumes the unmodified substrate and produces the modified one.
- catalyst: only the enzyme that directly performs the reaction (copy the input's catalyst; null if none).
  go_function is the GO molecular function label if you are sure (e.g. protein kinase activity), else null.
- regulations: copy the input's regulators (positive | negative | requirement) with their notes.
- preceding_source_indexes: only if the input explicitly says one reaction follows another.

INPUT REACTIONS (JSON):
```json
{json.dumps(_items(reactions), indent=2, default=str)}
```"""


def _is_human(species: str) -> bool:
    return organism_name(species) == 'Homo sapiens'


# ── assembly ───────────────────────────────────────────────────────────────
_KIND = {'protein': EwasSpec, 'gene': EwasSpec, 'rna': EwasSpec, 'small_molecule': SimpleEntitySpec, 'complex': ComplexSpec, 'set': DefinedSetSpec}


def assemble(gene: str, reactions: List[dict], ex: DraftExtraction,
             pathway_name: Optional[str] = None) -> Tuple[ReactomeDraft, List[str]]:
    notes: List[str] = []
    d = ReactomeDraft()
    for e in ex.entities:
        if e.key in d.participants:
            notes.append(f'duplicate entity key {e.key}: the later one was ignored')
            continue
        common = {'key': e.key, 'name': e.name, 'compartment_name': e.compartment}
        seq = {'species': organism_name(e.species)} if e.species and e.species.strip() and not _is_human(e.species) else {}
        if seq and is_model_organism(seq['species']) and e.human_ortholog and e.human_ortholog.strip():
            symbol = e.human_ortholog.strip()
            suffix = ' gene' if e.kind == 'gene' else ' mRNA' if e.kind == 'rna' and not symbol.lower().startswith('mir') else ''
            seq['ortholog'] = EwasSpec(key=e.key, name=symbol + suffix,
                                       molecule='dna' if e.kind == 'gene' else 'rna' if e.kind == 'rna' else 'protein')
        if e.kind in ('gene', 'rna'):
            d.participants[e.key] = EwasSpec(**common, **seq, molecule='dna' if e.kind == 'gene' else 'rna')
        elif e.kind == 'protein':
            mods = []
            for m in e.modifications:
                if m.psi_mod not in PSI_MOD:
                    notes.append(f'{e.name}: modification {m.psi_mod} is not an allowed PSI-MOD id; dropped')
                    continue
                mods.append(ModifiedResidueSpec(psi_mod=m.psi_mod, residue=m.residue, coordinate=m.coordinate))
            d.participants[e.key] = EwasSpec(**common, **seq, uniprot=e.uniprot, modifications=mods)
        elif e.kind == 'small_molecule':
            d.participants[e.key] = SimpleEntitySpec(**common, chebi=e.chebi)
        elif e.kind == 'complex':
            d.participants[e.key] = ComplexSpec(**common, components=list(e.components))
        else:
            d.participants[e.key] = DefinedSetSpec(**common, members=list(e.members))
    # components/members must point at real entities
    for p in d.participants.values():
        refs = p.components if isinstance(p, ComplexSpec) else p.members if isinstance(p, DefinedSetSpec) else []
        bad = [k for k in refs if k not in d.participants]
        if bad:
            notes.append(f'{p.name}: unknown component keys {bad} removed')
            refs[:] = [k for k in refs if k in d.participants]

    sigs: Dict[tuple, List[str]] = {}
    for k, p in d.participants.items():
        mods = tuple((m.psi_mod, m.coordinate) for m in getattr(p, 'modifications', []))
        sigs.setdefault((p.kind, p.name.lower(), (p.compartment_name or '').lower(), mods), []).append(k)
    for (kind, name, _c, _m), keys in sigs.items():
        if len(keys) > 1:
            notes.append(f'{len(keys)} entities are defined identically as "{name}" ({", ".join(keys)}): they are '
                         f'probably mutants or condition variants the model could not express; curator to review')

    covered, key_of_index = set(), {}
    for lr in ex.reactions:
        if not (0 <= lr.source_index < len(reactions)) or lr.source_index in covered:
            notes.append(f'reaction "{lr.name}": bad or repeated source_index {lr.source_index}; dropped')
            continue
        src = reactions[lr.source_index]
        a = src.get('annotation_result', src)
        used = set(lr.inputs + lr.outputs + [g.regulator for g in lr.regulations]
                   + ([lr.catalyst.entity] if lr.catalyst else []))
        missing = used - set(d.participants)
        if missing:
            notes.append(f'reaction "{lr.name}": unknown entity keys {sorted(missing)}; reaction dropped')
            continue
        summ = a.get('summation')
        text = (summ[0].get('text') if isinstance(summ, list) and summ and isinstance(summ[0], dict)
                else summ.get('text') if isinstance(summ, dict) else summ) or ''
        key = f'r{lr.source_index}'
        covered.add(lr.source_index)
        key_of_index[lr.source_index] = key
        d.reactions.append(ReactionSpec(
            key=key, name=lr.name or a.get('name', ''), reaction_type=lr.reaction_type,
            inputs=lr.inputs, outputs=lr.outputs,
            catalyst=CatalystSpec(entity=lr.catalyst.entity,
                                  activity=GoActivity(name=lr.catalyst.go_function) if lr.catalyst.go_function else None)
            if lr.catalyst else None,
            regulations=[RegulationSpec(kind=g.kind, regulator=g.regulator, note=g.note) for g in lr.regulations],
            summation=text, pmids=_record_pmids(src),                 # every paper the (possibly merged) reaction draws on
            evidence_ids=list(a.get('evidence_ids') or [])))
    for lr in ex.reactions:           # second pass: preceding links, now that every key exists
        if lr.source_index in key_of_index:
            spec = next(r for r in d.reactions if r.key == key_of_index[lr.source_index])
            spec.preceding = [key_of_index[i] for i in lr.preceding_source_indexes if i in key_of_index]
    for i, r in enumerate(reactions):
        if i not in covered:
            nm = r.get('annotation_result', r).get('name', '')
            notes.append(f'input reaction {i} "{nm}" is not in the draft (missing or invalid in the model output)')
    if d.reactions:
        d.pathway = PathwaySpec(name=pathway_name or f'{gene} candidate pathway (proposed - no confident placement)',
                                reactions=[r.key for r in d.reactions],
                                pmids=sorted({p for r in d.reactions for p in r.pmids}))
    return d, notes


def build_draft(gene: str, reactions: List[dict], accession: Optional[str] = None, model: Any = None,
                pathway_name: Optional[str] = None,
                usage: Optional[List[UsageEntry]] = None) -> Tuple[ReactomeDraft, List[str]]:
    """One structured LLM call, then assembly. `model` is any LangChain chat model (injected in tests).

    Pass a list as `usage` to have the call's token usage appended to it as UsageEntry rows."""
    if not reactions:
        return ReactomeDraft(), ['no reactions']
    if model is None:
        import sys, os
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'reactome_llm'))
        from ModelConfig import create_chat_model
        model = create_chat_model('draft')
    counter = UsageMetadataCallbackHandler()          # the structured-output wrapper hides the raw reply's usage
    prompt = build_prompt(gene, reactions, accession)
    ex, retried = None, []
    for attempt in range(2):
        got = model.with_structured_output(DraftExtraction, method='json_schema').invoke(
            prompt, config={'callbacks': [counter]})
        n = len({r.source_index for r in got.reactions if 0 <= r.source_index < len(reactions)}) \
            if isinstance(got, DraftExtraction) else -1
        best = len({r.source_index for r in ex.reactions if 0 <= r.source_index < len(reactions)}) if ex else -1
        if ex is None or n > best:
            ex = got if isinstance(got, DraftExtraction) else ex
        # the model sometimes stops early with a valid but short reply (PMID 24925320: 3 entities, no reactions, out
        # of 23): ask once more rather than lose the paper's reactions
        if n * 2 >= len(reactions):
            break
        retried.append(f'the draft step returned {max(n, 0)} of {len(reactions)} reactions'
                       + ('; asked again' if attempt == 0 else ''))
        logger.warning(retried[-1])
    if usage is not None:
        for name, u in counter.usage_metadata.items():
            detail = u.get('input_token_details') or {}
            usage.append(UsageEntry(step='draft', calls=attempt + 1, model=name, input_tokens=u.get('input_tokens', 0),
                                    output_tokens=u.get('output_tokens', 0),
                                    cache_read_tokens=detail.get('cache_read', 0),
                                    cache_write_tokens=detail.get('cache_creation', 0)))
    if not isinstance(ex, DraftExtraction):
        raise ValueError(f'unexpected model output: {type(ex)}')
    draft, notes = assemble(gene, reactions, ex, pathway_name)
    return draft, retried + notes
