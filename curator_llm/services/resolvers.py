"""Deterministic identifier resolution for a ReactomeDraft. The LLM never supplies a dbId: names
become identifiers here, from gk_central first (so references reuse what already exists) and
external services second (UniProt, OLS). Anything that cannot be resolved with confidence is left
empty and listed in `needs_resolution` / the returned notes for the curator."""
import os
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, List, Optional, Tuple

from curator_llm.models.reactome import (DefinedSetSpec, EwasSpec, ExistingRef, ModifiedResidueSpec, ReactomeDraft,
                                         SimpleEntitySpec)
from curator_llm.ports.external import OntologyClient, UniProtClient
from curator_llm.ports.lookup import InstanceLookup
from curator_llm.services.emitter import entity_display_name, sequence_symbol
from curator_llm.services.orthology import default_ortholog_name, is_model_organism, reaction_organism, sync

_COMPARTMENT_SYNONYMS = {'cytoplasm': 'cytosol', 'outer mitochondrial membrane': 'mitochondrial outer membrane',
                         'omm': 'mitochondrial outer membrane', 'mitochondrial matrix space': 'mitochondrial matrix'}

# Common PSI-MOD terms: label -> (id, short prefix). Looked up by id in gk_central (class PsiMod).
PSI_MOD = {
    'MOD:00046': ('O-phospho-L-serine', 'p'), 'MOD:00047': ('O-phospho-L-threonine', 'p'),
    'MOD:00048': ('O4\'-phospho-L-tyrosine', 'p'), 'MOD:00064': ('N6-acetyl-L-lysine', 'ac'),
    'MOD:01148': ('N6-glycyl-L-lysine', 'ub'), 'MOD:00085': ('N6-methyl-L-lysine', 'me'),
}
_GENE_SYMBOL = re.compile(r'^[A-Za-z][A-Za-z0-9\-]{1,11}$')
_GENE_OR_NAME = re.compile(r'^[A-Za-z][A-Za-z0-9\- ]{1,40}$')


def _ref(inst: Optional[dict]) -> Optional[ExistingRef]:
    if not inst:
        return None
    return ExistingRef(db_id=inst['dbId'], display_name=inst.get('displayName', ''),
                       schema_class=inst.get('schemaClassName', ''))


class Resolver:
    def __init__(self, lookup: InstanceLookup, uniprot: Optional[UniProtClient] = None,
                 ontology: Optional[OntologyClient] = None):
        self.lookup, self.uniprot, self.ontology = lookup, uniprot, ontology
        self.notes: List[str] = []
        self._down: set = set()     # services that failed once: not retried for the rest of this run
        self._tl = threading.local()    # per-task note buffer while lookups run in parallel
        self._species: dict = {}        # organism name -> (Species ref, NCBI taxon) or None, looked up once
        self._species_lock = threading.Lock()
        self.workers = max(1, int(os.getenv('RESOLVE_WORKERS', '8')))

    def _note(self, msg: str):
        buf = getattr(self._tl, 'buf', None)
        (self.notes if buf is None else buf).append(msg)

    def _task(self, fn: Callable, *args):
        """Run one lookup task with its own note buffer; returns (result, notes). Notes are merged in task order by
        the caller, so the output does not depend on which thread finished first."""
        self._tl.buf = buf = []
        try:
            return fn(*args), buf
        finally:
            self._tl.buf = None

    def _call(self, service: str, fn, *args, default=None):
        """Call an external service. A failure becomes one note and `default`, never an exception:
        resolution is best-effort and a slow or down service must not lose the whole draft."""
        if service in self._down:
            return default
        try:
            return fn(*args)
        except Exception as e:
            self._down.add(service)
            self._note(f'{service} unavailable ({type(e).__name__}); identifiers it would supply '
                              f'were left unresolved')
            return default

    # ── single lookups ─────────────────────────────────────────────────────
    def compartment(self, name: str) -> Optional[ExistingRef]:
        n = _COMPARTMENT_SYNONYMS.get(name.strip().lower(), name.strip())
        return _ref(self.lookup.find_by_display_name(n, ['Compartment', 'GO_CellularComponent']))

    def _by_identifier(self, cls: str, identifier: str) -> Optional[ExistingRef]:
        hits = self.lookup.search(cls, 'identifier', identifier, 'equal', 10)
        # a class search also returns subclass instances (ReferenceIsoform shares its parent's
        # identifier), so prefer the exact class; several of the SAME class is ambiguous: no guess
        exact = [h for h in hits if h.get('schemaClassName') == cls] or hits
        return _ref(exact[0]) if len(exact) == 1 else None

    def reference_gene_product(self, accession: str) -> Optional[ExistingRef]:
        return self._by_identifier('ReferenceGeneProduct', accession)

    def reference_molecule(self, chebi: Optional[str], name: Optional[str]) -> Optional[ExistingRef]:
        if chebi:
            r = self._by_identifier('ReferenceMolecule', chebi.split(':')[-1])
            if r:
                return r
        if name:
            hits = self.lookup.search('ReferenceMolecule', 'name', name, 'equal', 2)
            if len(hits) == 1:
                return _ref(hits[0])
        return None

    def go_function(self, identifier: Optional[str], name: Optional[str]):
        """(identifier, existing ref). Resolves a missing identifier from the label through OLS."""
        if not identifier and name:
            ref = _ref(self.lookup.find_by_display_name(name, ['GO_MolecularFunction']))
            if ref:                                      # curated label match: no external call needed
                hit = self.lookup.find_by_db_id(ref.db_id) or {}
                ident = hit.get('identifier')
                return (ident if not ident or ident.startswith('GO:') else f'GO:{ident}'), ref
        if not identifier and name and self.ontology:
            hits = self._call('OLS', self.ontology.search, name, 'go', default=[])
            identifier = hits[0]['identifier'] if len(hits) == 1 else None
        ref = self._by_identifier('GO_MolecularFunction', identifier.split(':')[-1]) if identifier else None
        return identifier, ref

    _SEQUENCE_CLASS = {'dna': 'ReferenceDNASequence', 'rna': 'ReferenceRNASequence'}

    def reference_sequence(self, symbol: str, molecule: str) -> Tuple[Optional[ExistingRef], Optional[str]]:
        """The human ReferenceDNASequence (a gene) or ReferenceRNASequence (a transcript) Reactome already has for this
        gene symbol: (reference, note). One match is used. Several: the one whose own symbol is exactly `symbol`, if a
        single one is, with a note to confirm it; otherwise none is guessed (a gene can have many transcripts) and the
        note says so. Nothing found: (None, None), and a new reference is created for the curator to complete."""
        cls = self._SEQUENCE_CLASS[molecule]
        hits = self._call('Reactome graph', self.lookup.search, cls, 'geneName', symbol, 'equal', 20, default=[]) or []
        human = [h for h in hits if h.get('species', 'Homo sapiens') == 'Homo sapiens']      # unknown species is not human
        if len(human) == 1:
            return _ref(human[0]), None
        exact = [h for h in human if (h.get('displayName') or '').split(' ')[-1].upper() == symbol.upper()]
        if len(human) > 1 and len(exact) == 1:
            return _ref(exact[0]), f'{symbol}: {len(human)} human {cls}s match this symbol; used {exact[0]["displayName"]}, confirm it'
        if len(human) > 1:
            return None, f'{symbol}: {len(human)} human {cls}s exist (for example {human[0]["displayName"]}); choose one'
        return None, None

    def species(self, name: str) -> Tuple[Optional[ExistingRef], Optional[int]]:
        """(Species instance, NCBI taxon id) for an organism name or synonym ("KSHV" is Human herpesvirus 8). The
        graph lookup knows synonyms and taxon ids (`find_species`); another lookup finds the instance by name only."""
        key = name.strip().lower()
        with self._species_lock:
            if key in self._species:
                return self._species[key]
        find = getattr(self.lookup, 'find_species', None)
        if find is not None:
            hit = self._call('Reactome graph', find, name, default=None)
        else:
            hits = self._call('Reactome graph', self.lookup.search, 'Species', 'name', name.strip(), 'equal', 2,
                              default=[]) or []
            hit = hits[0] if len(hits) == 1 else None
        taxon = None
        if hit and str(hit.get('taxId') or '').isdigit():
            taxon = int(hit['taxId'])
        out = (_ref(hit), taxon) if hit else (None, None)
        with self._species_lock:
            self._species[key] = out
        return out

    def psi_mod(self, mod_id: str) -> Optional[ExistingRef]:
        return self._by_identifier('PsiMod', mod_id.split(':')[-1])

    def publication(self, pmid: str) -> Optional[ExistingRef]:
        hits = self.lookup.search('LiteratureReference', 'pubMedIdentifier', pmid, 'equal', 2)
        return _ref(hits[0]) if len(hits) == 1 else None

    # ── whole draft ────────────────────────────────────────────────────────
    def _resolve_participant(self, p):
        # the flags are this run's findings, not a log: resolve() runs again after every accepted edit, so start over
        # (an accession a curator added clears its flag; a still-missing one is flagged once, not once per edit)
        p.needs_resolution = []
        if p.compartment is None and p.compartment_name:
            p.compartment = self.compartment(p.compartment_name)
            if p.compartment is None:
                p.needs_resolution.append('compartment')
                self._note(f'{p.name}: compartment "{p.compartment_name}" not found in gk_central')
        if isinstance(p, EwasSpec):
            self._ewas(p)
            self._ortholog(p)
        elif isinstance(p, SimpleEntitySpec):
            self._simple(p)

    def _ortholog(self, p: EwasSpec):
        """A model organism's molecule (mouse Smurf1) gets its human counterpart (SMURF1: the symbol the draft step
        gave, else the same symbol in upper case), resolved as a human entity in the same compartment with the same
        modified residues. The emitter infers the human reaction from it (services/orthology.py). Its notes are
        prefixed with the model molecule's name, so they are listed with that entity."""
        if not is_model_organism(p.species):
            p.ortholog = None
            return
        if p.ortholog is None:
            p.ortholog = EwasSpec(key=p.key, name=default_ortholog_name(p), molecule=p.molecule)
        sync(p)
        outer = getattr(self._tl, 'buf', None)
        self._tl.buf = inner = []
        try:
            self._resolve_participant(p.ortholog)
        finally:
            self._tl.buf = outer
        o = p.ortholog
        for n in inner:
            self._note(f'{p.name}: human counterpart {n}')
        if not o.uniprot and o.molecule == 'protein':
            self._note(f'{p.name}: no human ortholog found as {o.name}; set its human counterpart (ortholog) by hand')
        if o.modifications:
            sites = ', '.join(f'{m.residue or ""}{m.coordinate or ""}' for m in o.modifications)
            self._note(f'{p.name}: the human {o.name} is given the same modified residues ({sites}); residue numbers '
                       f'can differ between species, check them on the human sequence')

    def _resolve_catalyst(self, r):
        a = r.catalyst.activity
        a.identifier, a.ref = self.go_function(a.identifier, a.name)
        if a.ref is None:
            self._note(f'{r.name}: GO function "{a.name or a.identifier}" is not an existing GO_MolecularFunction')

    def resolve(self, draft: ReactomeDraft, participants: Optional[set] = None,
                reactions: Optional[set] = None) -> List[str]:
        """Every lookup is independent (one participant, one GO function, one publication), and each is a network
        round trip, so they run `workers` at a time. Results and notes are applied in the original order.

        `participants` / `reactions`: only these keys (an accepted edit: what it changed); the rest keep what an earlier
        resolution found, flags and notes included. None: everything (a new draft). Re-resolving a whole draft is ~45
        UniProt and Neo4j round trips on a 23-reaction paper, 13 s with cold caches, for an edit that touched one entity."""
        pmids = list(dict.fromkeys([m for r in draft.reactions for m in r.pmids] +
                                   (draft.pathway.pmids if draft.pathway else [])))
        pmids = [m for m in pmids if m not in draft.publications]
        catalysts = [r for r in draft.reactions if r.catalyst and r.catalyst.activity and
                     (reactions is None or r.key in reactions or r.catalyst.activity.ref is None)]
        todo = [p for k, p in draft.participants.items() if participants is None or k in participants]
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            parts = [pool.submit(self._task, self._resolve_participant, p) for p in todo]
            cats = [pool.submit(self._task, self._resolve_catalyst, r) for r in catalysts]
            pubs = [(m, pool.submit(self._task, self.publication, m)) for m in pmids]
            for f in parts + cats:
                self.notes += f.result()[1]
            for m, f in pubs:
                ref, notes = f.result()
                self.notes += notes
                if ref:
                    draft.publications[m] = ref
        for r in draft.reactions:                        # a reaction of mouse molecules is a mouse reaction
            r.species = reaction_organism(draft, r) or 'Homo sapiens'
        self.notes = list(dict.fromkeys(self.notes))     # the same finding for several entities reads once
        return self.notes

    def match_existing(self, draft: ReactomeDraft) -> List[str]:
        """Once compartments are known (services/compartments.py): reuse the Reactome instance of each placed molecule
        that already exists there, by display name ("LANA1 [nucleoplasm]"), else by structure (same identifier, same
        compartment, no modified residues; exactly one match). Returns notes."""
        notes: List[str] = []
        find = getattr(self.lookup, 'find_unmodified_entity', None)
        for p in draft.participants.values():
            if isinstance(p, EwasSpec):
                sync(p)                       # a human counterpart is where its model organism's molecule is
        humans = [p.ortholog for p in draft.participants.values() if isinstance(p, EwasSpec) and p.ortholog]
        for p in list(draft.participants.values()) + humans:
            if p.existing is not None or p.compartment is None or not isinstance(p, (EwasSpec, SimpleEntitySpec)):
                continue
            classes = ['EntityWithAccessionedSequence'] if isinstance(p, EwasSpec) else ['SimpleEntity']
            hit = self._by_name(p, classes)
            if hit is None and find is not None and not getattr(p, 'modifications', None):
                ident = p.uniprot if isinstance(p, EwasSpec) else ((p.chebi or '').split(':')[-1] or None)
                if not ident and p.reference_entity is not None:        # a gene/transcript/molecule found in Reactome
                    m = re.match(r'^[A-Za-z]+:(\S+)', p.reference_entity.display_name or '')
                    ident = m.group(1) if m else None
                rows = self._call('Reactome graph', find, ident, p.compartment.db_id, default=[]) if ident else []
                hit = _ref(rows[0]) if len(rows) == 1 else None
                hit = hit if hit is not None and self._fits(p, hit) else None
            if hit is not None:
                p.existing = hit
                notes.append(f'{p.name}: uses the existing Reactome instance {hit.display_name} (dbId {hit.db_id})')
        notes += self._match_sets(draft)
        return notes

    def _match_sets(self, draft: ReactomeDraft) -> List[str]:
        """A DefinedSet whose members all exist reuses the Reactome set with exactly those members, whatever its name
        ("Smurf1/2" is Reactome's "Smurf1/2 [cytosol]"); for a set of a model organism's molecules, the human set of
        their orthologs is recorded too ("SMURF [cytosol]"), for the human set the emitter infers."""
        find = getattr(self.lookup, 'find_set_by_members', None)
        if find is None:
            return []
        notes: List[str] = []
        P = draft.participants
        for p in P.values():
            if not isinstance(p, DefinedSetSpec):
                continue
            members = [P.get(m) for m in p.members]
            if len(members) < 2 or any(m is None for m in members):
                continue
            if p.existing is None and all(m.existing is not None for m in members):
                hit = _ref(self._call('Reactome graph', find, [m.existing.db_id for m in members]))
                if hit is not None:
                    p.existing = hit
                    notes.append(f'{p.name}: uses the existing Reactome set {hit.display_name} (dbId {hit.db_id}), '
                                 f'which has exactly these members')
            humans = [m.ortholog for m in members if isinstance(m, EwasSpec) and m.ortholog is not None]
            if p.ortholog_existing is None and len(humans) == len(members) and all(h.existing for h in humans):
                hit = _ref(self._call('Reactome graph', find, [h.existing.db_id for h in humans]))
                if hit is not None:
                    p.ortholog_existing = hit
                    notes.append(f'{p.name}: human counterpart: uses the existing Reactome set {hit.display_name} '
                                 f'(dbId {hit.db_id})')
        return notes

    @staticmethod
    def _ref_db(lookup, name: str) -> Optional[ExistingRef]:
        """Reactome's ReferenceDatabase called `name` ("CL", "UBERON")."""
        try:
            return _ref(lookup.find_by_display_name(name, ['ReferenceDatabase']))
        except Exception:
            return None

    def _by_name(self, p, classes: List[str]) -> Optional[ExistingRef]:
        """The existing instance with this entity's display name, if it is this entity: a display name does not show a
        cell type or a fragment's range, so those are checked too."""
        hit = _ref(self._call('Reactome graph', self.lookup.find_by_display_name, entity_display_name(p), classes))
        return hit if hit is not None and self._fits(p, hit) else None

    def _fits(self, p, hit: ExistingRef) -> bool:
        """Same cell types (Reactome's cellType is defining: a cell-type-specific instance is another instance), and for a
        fragment the paper describes, the same residues. Without a way to read the instance, only a molecule with no cell
        type and no paper fragment is taken."""
        fragment = isinstance(p, EwasSpec) and p.coordinates_source == 'paper'
        if p.cell_type_terms:                     # a cell type Reactome has no CellType for: nothing there has it
            return False
        read = getattr(self.lookup, 'instance_nodes', None)
        if read is None:
            return not p.cell_types and not fragment
        node = (self._call('Reactome graph', read, [hit.db_id], ['cellType'], default={}) or {}).get(hit.db_id)
        if node is None:
            return not p.cell_types and not fragment
        if {t for t, _ in node.refs.get('cellType', [])} != {c.db_id for c in p.cell_types}:
            return False
        if fragment:
            first = lambda k: (node.values.get(k) or [None])[0]
            return (first('startCoordinate'), first('endCoordinate')) == (p.start_coordinate, p.end_coordinate)
        return True

    def _graph_accession(self, name: str, species: str = 'Homo sapiens') -> Optional[str]:
        """The accession Reactome already uses for this protein name in this species (no external call), when the
        lookup can say."""
        if not _GENE_OR_NAME.match(name):
            return None
        if species != 'Homo sapiens':
            find = getattr(self.lookup, 'find_accession', None)
            return self._call('Reactome graph', find, name, species) if find else None
        find = getattr(self.lookup, 'find_human_accession', None)
        return self._call('Reactome graph', find, name) if find else None

    def _organism(self, p: EwasSpec) -> Tuple[bool, Optional[int]]:
        """For a molecule of another organism (a viral protein): its Species instance, named as Reactome names it.
        Returns (human, NCBI taxon): taxon None means UniProt cannot be searched for it."""
        if p.species == 'Homo sapiens':
            return True, 9606
        ref, taxon = self.species(p.species)
        if ref is None:
            p.needs_resolution.append('species')
            self._note(f'{p.name}: species "{p.species}" is not a Species in Reactome; set it, and the identifier, '
                       f'by hand')
            return False, None
        p.species_ref, p.species = ref, ref.display_name
        return False, taxon

    def _note_candidates(self, p: EwasSpec):
        """A name with no single accession may stand for a family (ubiquitin): tell the curator which genes Reactome
        groups under it, rather than guessing one."""
        find = getattr(self.lookup, 'candidate_genes', None)
        genes = self._call('Reactome graph', find, p.name) if find else None
        if genes:
            self._note(f'{p.name}: no single UniProt accession; Reactome has a set of that name whose members '
                              f'come from {", ".join(genes)}. Choose the gene(s) or use that set')

    def _ewas(self, p: EwasSpec):
        human, taxon = self._organism(p)
        if p.molecule != 'protein':          # a gene or transcript has no UniProt entry
            if p.reference_entity is None and human:     # only human reference sequences are looked up
                p.reference_entity, note = self.reference_sequence(sequence_symbol(p.name), p.molecule)
                if note:
                    self._note(note)
            if p.existing is None and p.compartment is not None:
                p.existing = self._by_name(p, ['EntityWithAccessionedSequence'])
            return
        if not p.uniprot and p.species_ref is None and not human:
            p.needs_resolution.append('uniprot')          # an organism Reactome does not have: nothing to search in
            return
        info = None
        if not p.uniprot and (acc := self._graph_accession(p.name, p.species)):
            p.uniprot = acc
            self._note(f'{p.name}: UniProt {acc} found in the Reactome graph by name' +
                       ('' if human else f' ({p.species})') + '; confirm')
        if self.uniprot:
            if p.uniprot:
                info = self._call('UniProt', self.uniprot.fetch, p.uniprot, default=False)
                if info is False:
                    p.needs_resolution.append('uniprot-unchecked')
                elif info is None:
                    if p.coordinates_source == 'uniprot':           # the chain of an accession that is gone
                        p.start_coordinate = p.end_coordinate = p.coordinates_source = None
                    self._note(f'{p.name}: UniProt accession {p.uniprot} does not exist or is obsolete; removed')
                    p.uniprot = None
                    p.needs_resolution.append('uniprot')
                elif not human and info['genes'] and p.name.upper() not in {g.upper() for g in info['genes']}:
                    # outside human the paper's name is often not the gene name (KSHV "LANA" is LANA1): use the gene
                    # name, which is what Reactome names the entity by
                    self._note(f'{p.name}: renamed {info["genes"][0]}, the UniProt gene name of {p.uniprot} '
                               f'({p.species}); confirm')
                    if p.name not in p.aliases:
                        p.aliases.append(p.name)          # the paper's name: still how the text refers to it
                    p.name = info['genes'][0]
                elif p.name.upper() not in {g.upper() for g in info['genes']} and not any(
                        p.name.lower() in n.lower() for n in info['names']):
                    self._note(f'{p.name}: UniProt {p.uniprot} is gene(s) {info["genes"]}, '
                                      f'which does not match the name; check it')
                    p.needs_resolution.append('uniprot-mismatch')
            elif _GENE_SYMBOL.match(p.name):
                acc = self._call('UniProt', self.uniprot.search_gene, p.name, taxon) if taxon is not None else None
                if acc:
                    p.uniprot = acc
                    self._note(f'{p.name}: UniProt {acc} found by gene-name search' +
                               ('' if human else f' in {p.species}') + '; confirm')
                else:
                    p.needs_resolution.append('uniprot')
                    if human:
                        self._note_candidates(p)
        if p.coordinates_source in (None, 'uniprot') and p.uniprot and isinstance(info, dict) and info.get('length'):
            # the whole chain, as Reactome records a full-length protein (a fragment from the paper is left as it is)
            p.start_coordinate, p.end_coordinate, p.coordinates_source = 1, int(info['length']), 'uniprot'
        if p.uniprot and p.reference_entity is None:
            p.reference_entity = self.reference_gene_product(p.uniprot)
        for m in p.modifications:
            self._modification(m)
        if not p.modifications and p.existing is None and p.compartment is not None:
            p.existing = self._by_name(p, ['EntityWithAccessionedSequence'])

    def _modification(self, m: ModifiedResidueSpec):
        if m.psi_mod and m.psi_mod in PSI_MOD:
            label, short = PSI_MOD[m.psi_mod]
            m.mod_label = m.mod_label or label
            m.short = short
        if m.psi_mod and m.psi_mod_ref is None:
            m.psi_mod_ref = self.psi_mod(m.psi_mod)

    def _simple(self, p: SimpleEntitySpec):
        if p.reference_entity is None:
            p.reference_entity = self.reference_molecule(p.chebi, p.name)
        if p.reference_entity is None and not p.chebi and self.ontology:
            hits = self._call('OLS', self.ontology.search, p.name, 'chebi', default=[])
            if len(hits) == 1:
                p.chebi = hits[0]['identifier']
                self._note(f'{p.name}: ChEBI {p.chebi} suggested by label search; confirm the right charge form')
        if p.existing is None and p.compartment is not None:
            p.existing = self._by_name(p, ['SimpleEntity'])
        if p.reference_entity is None and p.existing is None and not p.chebi:
            p.needs_resolution.append('chebi')
