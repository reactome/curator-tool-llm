"""Typed draft of a Reactome annotation: what the emitter turns into curator-tool instances.

Participants are typed and referenced by `key` (a local handle), never by free-text name.
Anything already in gk_central is an ExistingRef (dbId + class), so the draft never invents an
id: unresolved things stay as new instances with `needs_resolution` set for the curator.
"""
from typing import Dict, List, Literal, Optional, Union

from pydantic import BaseModel, Field, field_validator


class ExistingRef(BaseModel):
    """Pointer to an instance that already exists in gk_central."""
    db_id: int
    display_name: str
    schema_class: str


class ModifiedResidueSpec(BaseModel):
    psi_mod: Optional[str] = None            # e.g. "MOD:00046" (O-phospho-L-serine)
    mod_label: Optional[str] = None          # display label, e.g. "O-phospho-L-serine"
    short: str = 'p'                         # prefix used in display names ("p" -> p-S65-Ub)
    residue: Optional[str] = None            # one-letter residue, e.g. "S"
    coordinate: Optional[int] = None         # position in the reference sequence
    psi_mod_ref: Optional[ExistingRef] = None  # resolved PSI-MOD instance, if any


class CellTypeTerm(BaseModel):
    """A cell type Reactome has no CellType for, from the Cell Ontology (or UBERON) via OLS: the emitter makes a new
    CellType of it, with these attributes."""
    identifier: str                          # "CL:0000540"
    name: str
    definition: str = ''
    synonyms: List[str] = Field(default_factory=list)
    reference_database: Optional[ExistingRef] = None   # Reactome's ReferenceDatabase "CL" / "UBERON"


class _Participant(BaseModel):
    key: str
    name: str
    compartment: Optional[ExistingRef] = None
    compartment_name: Optional[str] = None   # kept so an unresolved compartment is not silently lost
    # how the compartment was found (services/compartments.py): stated | shown (by the paper, with compartment_quote) |
    # parts (all its components/members placed, in one compartment) | set (a member: where its DefinedSet is) |
    # curator (a suggestion the curator accepted) | None
    compartment_source: Optional[str] = None
    compartment_quote: Optional[str] = None
    # no evidence in the paper: a likely compartment from general knowledge, offered as a suggested fix (never applied);
    # accepting it sets the compartment with source 'curator'
    compartment_suggested: Optional[ExistingRef] = None
    needs_resolution: List[str] = Field(default_factory=list)   # e.g. ["uniprot", "compartment"]
    # other names of the molecule (the paper's name before a rename, UniProt short names and gene synonyms): used to
    # find it in the paper's text (services/compartments.py)
    aliases: List[str] = Field(default_factory=list)
    existing: Optional[ExistingRef] = None   # set when this exact entity already exists: emit a shell
    # the cell type(s) the paper shows this molecule's reaction in, in the organism's biology (never a cell line used as
    # a test system); Reactome's cellType, a DEFINING attribute: a cell-type-specific instance is a different instance
    # (services/reaction_details.py)
    cell_types: List[ExistingRef] = Field(default_factory=list)
    cell_type_terms: List[CellTypeTerm] = Field(default_factory=list)   # ones Reactome lacks: new CellTypes
    cell_type_name: Optional[str] = None     # as the paper / Cell Ontology names it
    cell_type_quote: Optional[str] = None

    @field_validator('needs_resolution')
    @classmethod
    def _once_each(cls, v: List[str]) -> List[str]:
        return list(dict.fromkeys(v))        # sessions saved before the resolver reset its flags repeat them


class EwasSpec(_Participant):
    kind: Literal['ewas'] = 'ewas'
    # protein: UniProt reference. dna (a gene) / rna (a transcript, e.g. an mRNA): the entity is still an
    # EntityWithAccessionedSequence, but it points at a ReferenceDNASequence / ReferenceRNASequence instead.
    molecule: Literal['protein', 'dna', 'rna'] = 'protein'
    uniprot: Optional[str] = None
    reference_entity: Optional[ExistingRef] = None   # existing ReferenceGeneProduct
    # the organism the molecule comes from: a viral or bacterial protein in a host-pathogen paper is not human.
    # species_ref is the Species instance it resolves to (None for human, which the emitter knows already).
    species: str = 'Homo sapiens'
    species_ref: Optional[ExistingRef] = None
    # a molecule of a model organism (a mouse protein in a mouse study): its human counterpart, resolved like any human
    # entity. The emitter builds the human reaction from it, inferredFrom the model organism's (services/orthology.py).
    ortholog: Optional['EwasSpec'] = None
    # first and last residue: the whole chain from UniProt's sequence length (source 'uniprot'), or a fragment the
    # biology makes, from the paper (source 'paper', with the quote)
    start_coordinate: Optional[int] = None
    end_coordinate: Optional[int] = None
    coordinates_source: Optional[str] = None
    coordinates_quote: Optional[str] = None
    modifications: List[ModifiedResidueSpec] = Field(default_factory=list)


EwasSpec.model_rebuild()


class SimpleEntitySpec(_Participant):
    kind: Literal['simple'] = 'simple'
    chebi: Optional[str] = None                      # "CHEBI:30616"
    reference_entity: Optional[ExistingRef] = None   # existing ReferenceMolecule


class ComplexSpec(_Participant):
    kind: Literal['complex'] = 'complex'
    components: List[str] = Field(default_factory=list)   # participant keys


class DefinedSetSpec(_Participant):
    kind: Literal['set'] = 'set'
    members: List[str] = Field(default_factory=list)
    # a set of a model organism's molecules (mouse Smurf1/2): the existing human set of their orthologs, if Reactome has
    # one ("SMURF [cytosol]"); the human set the emitter infers reuses it (services/orthology.py)
    ortholog_existing: Optional[ExistingRef] = None


Participant = Union[EwasSpec, SimpleEntitySpec, ComplexSpec, DefinedSetSpec]


class GoActivity(BaseModel):
    identifier: Optional[str] = None         # "GO:0004672"
    name: Optional[str] = None
    ref: Optional[ExistingRef] = None


class CatalystSpec(BaseModel):
    entity: str                              # participant key
    activity: Optional[GoActivity] = None
    active_unit: Optional[str] = None        # the component of the catalyst complex/set that does the work (its key)


class RegulationSpec(BaseModel):
    kind: Literal['positive', 'negative', 'requirement']
    regulator: str                           # participant key
    note: Optional[str] = None               # condition-dependent flag for the curator
    active_unit: Optional[str] = None        # the component of the regulator complex/set that does the work (its key)


class ReactionSpec(BaseModel):
    key: str
    name: str
    reaction_type: str = 'transition'        # transition | binding | dissociation | omitted | blackBoxEvent
    inputs: List[str] = Field(default_factory=list)      # participant keys
    outputs: List[str] = Field(default_factory=list)
    catalyst: Optional[CatalystSpec] = None
    regulations: List[RegulationSpec] = Field(default_factory=list)
    compartment: Optional[ExistingRef] = None
    compartments: List[ExistingRef] = Field(default_factory=list)   # every compartment it happens in (its participants')
    summation: str = ''
    # how the paper showed it ("Shown by co-immunoprecipitation in mouse embryonic fibroblasts treated with ShhN."),
    # made from the quotes' conditions (services/reaction_details.py); emitted at the end of the summation
    experimental_context: str = ''
    pmids: List[str] = Field(default_factory=list)
    evidence_ids: List[str] = Field(default_factory=list)
    preceding: List[str] = Field(default_factory=list)   # reaction keys this one follows
    inferred_from: List[ExistingRef] = Field(default_factory=list)
    inferred_from_keys: List[str] = Field(default_factory=list)   # reactions of this draft (a human one: the mouse one)
    species: str = 'Homo sapiens'
    existing: Optional[ExistingRef] = None   # set when Reactome already has this reaction


class PathwaySpec(BaseModel):
    name: str
    existing: Optional[ExistingRef] = None
    reactions: List[str] = Field(default_factory=list)   # reaction keys
    summation: str = ''
    pmids: List[str] = Field(default_factory=list)
    # pathways inside this one (emitted as events of it, before its reactions); a reaction may be listed in several
    subpathways: List['PathwaySpec'] = Field(default_factory=list)

    def walk(self, path: str = '/pathway'):
        """(JSON-pointer path, pathway) for this pathway and every one inside it, parents first."""
        yield path, self
        for i, sp in enumerate(self.subpathways):
            yield from sp.walk(f'{path}/subpathways/{i}')


PathwaySpec.model_rebuild()


class ReactomeDraft(BaseModel):
    participants: Dict[str, Participant] = Field(default_factory=dict)
    reactions: List[ReactionSpec] = Field(default_factory=list)
    pathway: Optional[PathwaySpec] = None
    # existing instances for shared references, filled by resolvers (key: stable string)
    publications: Dict[str, ExistingRef] = Field(default_factory=dict)   # PMID -> existing LiteratureReference
