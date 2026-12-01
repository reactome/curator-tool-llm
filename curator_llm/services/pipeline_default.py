"""The real Pipeline: paper -> (extract, merge, optional review) -> verified evidence -> typed draft
-> resolved identifiers. Extraction/merge/review still run as the existing scripts (subprocesses);
everything after them is in-process and returns objects."""
import inspect
import logging
import os
import time
from typing import Callable, Dict, List, Optional

from curator_llm.models.reactome import ExistingRef
from curator_llm.models.session import Issue
from curator_llm.ports.external import OntologyClient, UniProtClient
from curator_llm.ports.lookup import InstanceLookup
from curator_llm.models.usage import UsageEntry, entry_from_counts
from curator_llm.ports.events import EventLookup
from curator_llm.ports.extractor import Extractor
from curator_llm.ports.pipeline import PipelineFailed, PipelineInput, PipelineResult
from curator_llm.services import issues as iss
from curator_llm.services.draft_builder import build_draft
from curator_llm.services.evidence_attach import attach_evidence
from curator_llm.services.evidence_store import EvidenceStore
from curator_llm.services.entity_sets import make_sets
from curator_llm.services.existing_events import find_existing
from curator_llm.services.extraction import SubprocessExtractor
from curator_llm.services.paper_loader import load_paper_text
from curator_llm.services.paper_text import PaperText
from curator_llm.services.resolvers import Resolver

logger = logging.getLogger(__name__)
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))


class DefaultPipeline:
    def __init__(self, lookup: InstanceLookup, uniprot: Optional[UniProtClient] = None,
                 ontology: Optional[OntologyClient] = None, model=None, review: bool = False,
                 timeout: int = 1800, extractor: Optional[Extractor] = None, events: Optional[EventLookup] = None,
                 compartment_model=None, compartments: Optional[bool] = None, details_model=None,
                 details: Optional[bool] = None):
        self.lookup, self.uniprot, self.ontology = lookup, uniprot, ontology
        self.model, self.events = model, events
        # where each participant is, from the paper (services/compartments.py); COMPARTMENTS=0 turns it off
        self.compartment_model = compartment_model
        self.compartments = (os.getenv('COMPARTMENTS', '1') != '0') if compartments is None else compartments
        # each reaction's conditions, cell type, active units, fragments (services/reaction_details.py); DETAILS=0 off
        self.details_model = details_model
        self.details = (os.getenv('DETAILS', '1') != '0') if details is None else details
        self.extractor = extractor or SubprocessExtractor(timeout=timeout, review=review)

    def run(self, spec: PipelineInput, report: Callable[[str], None]) -> PipelineResult:
        refs = spec.refs()
        if not refs:
            raise ValueError('need a pmid or a pdf')
        gene = spec.focus or 'paper'
        report('extracting reactions')
        res = self._extract(spec, gene, report)
        reactions: List[dict] = res.reactions
        if not res.ok or not reactions:
            unreached = any(v.get('state') == 'incomplete' for v in res.paper_status.values())
            why = ('the model or PubMed Central could not be reached: run again to finish' if unreached else
                   'no open-access full text, or nothing reaction-like in it')
            raise PipelineFailed(('no reactions could be extracted from these papers' if len(refs) > 1 else
                                  'no reactions could be extracted from this paper') + f' ({why}): {res.error or ""}'.rstrip(': '),
                                 res.paper_status)

        paper_for, papers = self._paper_loader(spec)
        result = self.assemble(spec, reactions, paper_for, papers, report)
        # what the script steps spent comes first, then the draft call that assemble() recorded
        result.paper_status, result.complete = dict(res.paper_status), res.complete
        result.usage = [entry_from_counts(step, counts) for step, counts in res.step_usage.items()
                        if any(counts.values())] + result.usage
        if res.warnings:                          # e.g. one of several papers could not be read: say so, keep the rest
            result.issues += iss.issues_from_notes('pipeline', res.warnings)
        return result

    def _extract(self, spec: PipelineInput, gene: str, report: Callable[[str], None]):
        """Run the extractor, passing `report` (and, for one paper, `review`) along when it takes them (a custom Extractor
        may not)."""
        refs = spec.refs()
        method = self.extractor.extract if len(refs) == 1 else getattr(self.extractor, 'extract_many', None)
        if method is None:
            raise ValueError('this extractor handles one paper at a time')
        try:
            params = inspect.signature(method).parameters
        except (TypeError, ValueError):
            params = {}
        kw = {'report': report} if 'report' in params else {}
        if len(refs) == 1:
            if 'review' in params:                    # extract_many reads it from each PaperRef instead
                kw['review'] = bool(refs[0].review)
            return method(refs[0].pmid, refs[0].pdf_path, gene, **kw)
        return method(refs, gene, **kw)

    @staticmethod
    def _paper_loader(spec: PipelineInput):
        """(source -> PaperText, cache of the papers loaded). A PDF is read once; a PMID through the PMC cache."""
        papers: Dict[str, Optional[PaperText]] = {}
        refs = spec.refs()
        if len(refs) == 1 and refs[0].pdf_path:
            pdf = PaperText.from_pdf(None, refs[0].pdf_path)
            papers['main'] = pdf
            return (lambda src: pdf), papers
        by_pdf = {r.source: r.pdf_path for r in refs if r.pdf_path}       # a PDF's reactions are tagged with its file name

        def paper_for(src):
            if src not in papers:
                try:
                    papers[src] = PaperText.from_pdf(None, by_pdf[src]) if src in by_pdf else load_paper_text(src)
                except Exception as e:                                    # an unreadable PDF leaves its quotes unverified
                    logger.warning('paper text unavailable for %s: %s', src, e)
                    papers[src] = None
            papers.setdefault('main', papers[src])
            return papers[src]
        return paper_for, papers

    def _place(self, draft, store, papers: Dict[str, Optional[PaperText]], spec: PipelineInput, usage: list,
               report: Callable[[str], None]) -> List[Issue]:
        """Compartments from the paper (services/compartments.py). Never fails the annotation: a failure is an issue."""
        from curator_llm.services.compartments import assign_compartments, reference_names
        vocab_rows = getattr(self.lookup, 'compartments', None)
        refs = spec.refs()
        texts = {src: p.text for src, p in papers.items() if src != 'main' and p is not None and p.text}
        if not texts and papers.get('main') is not None and refs:          # a single PDF is loaded under 'main'
            texts = {refs[0].source: papers['main'].text}
        if vocab_rows is None or not texts:      # a lookup without Reactome's compartment list, or no text: skip
            logger.info('compartments skipped: %s', 'no compartment list' if vocab_rows is None else 'no paper text')
            return []
        report('placing each participant in its compartment, from the paper')
        try:
            vocab = {r['displayName']: ExistingRef(db_id=r['dbId'], display_name=r['displayName'],
                                                   schema_class='Compartment') for r in vocab_rows()}
            model = self.compartment_model
            if model is None:
                import sys
                sys.path.insert(0, os.path.join(ROOT, 'reactome_llm'))
                from ModelConfig import create_chat_model
                model = create_chat_model('compartments')
            return assign_compartments(draft, {e.id: e for e in store.all()}, texts, vocab, model, usage,
                                       extra_names=reference_names(self.lookup, self.uniprot))
        except Exception as e:
            logger.warning('compartments failed: %s', e)
            return [Issue(source='compartments', severity='warning', code='compartments_failed',
                          message=f'compartments could not be placed ({type(e).__name__}: {e}); set them by hand')]

    def _details(self, draft, store, usage: list) -> List[Issue]:
        """Conditions, cell type, active units and fragments from each reaction's quotes. Never fails the annotation."""
        from curator_llm.services.reaction_details import add_details
        try:
            model = self.details_model
            if model is None:
                import sys
                sys.path.insert(0, os.path.join(ROOT, 'reactome_llm'))
                from ModelConfig import create_chat_model
                model = create_chat_model('details')
            find_db = lambda name: Resolver._ref_db(self.lookup, name)
            return add_details(draft, {e.id: e for e in store.all()}, model,
                               getattr(self.lookup, 'find_cell_type', None), self.ontology, usage, find_db)
        except Exception as e:
            logger.warning('details failed: %s', e)
            return [Issue(source='details', severity='warning', code='details_failed',
                          message=f'experimental conditions and cell types could not be read ({type(e).__name__}: {e})')]

    def assemble(self, spec: PipelineInput, reactions: List[dict], paper_for, papers: Dict[str, Optional[PaperText]],
                 report: Callable[[str], None], draft=None) -> PipelineResult:
        """Everything after extraction: verify quotes, build the typed draft, resolve identifiers, look for
        existing reactions. Pass `draft` to skip the one LLM call that builds it (used to rebuild a saved result
        from files without calling any model)."""
        t = [time.time()]

        def lap(label):
            now = time.time()
            logger.info('%s took %.1fs', label, now - t[0])
            t[0] = now
        report('verifying quotes against the paper')
        usage: List[UsageEntry] = []
        store = EvidenceStore()
        attach_evidence(reactions, store, paper_for)
        issues: List[Issue] = iss.rejected_quote_issues({
            f'r{i}': (r.get('annotation_result', r).get('evidence_rejected') or [])
            for i, r in enumerate(reactions)})

        if draft is None:
            report('building the Reactome draft')
            accession = None
            if spec.focus and self.uniprot:
                try:
                    accession = self.uniprot.search_gene(spec.focus)
                except Exception as e:
                    logger.warning('UniProt lookup for focus %s failed: %s', spec.focus, e)
            draft, notes = build_draft(spec.focus or 'the paper', reactions, accession, self.model, usage=usage)
            issues += iss.issues_from_notes('builder', notes)

        # alternatives the paper names together ("Smurf1 or Smurf2") are one DefinedSet (services/entity_sets.py)
        draft, set_notes = make_sets(draft, {e.id: e for e in store.all()})
        issues += iss.issues_from_notes('builder', set_notes)
        lap('quote verification + draft build')
        report('resolving identifiers')
        resolver = Resolver(self.lookup, self.uniprot, self.ontology)
        issues += iss.issues_from_notes('resolver', resolver.resolve(draft))
        lap('identifier resolution')
        if self.compartments and draft.reactions:
            issues += self._place(draft, store, papers, spec, usage, report)
            lap('compartments')
        if self.details and draft.reactions:
            report('reading how each reaction was shown (conditions, cell type, active units)')
            issues += self._details(draft, store, usage)
            lap('details')
        if (self.compartments or self.details) and draft.reactions:
            issues += iss.issues_from_notes('resolver', resolver.match_existing(draft))
        existing = []
        if self.events is not None:
            report('checking Reactome for existing reactions')
            existing, ex_issues = find_existing(draft, [r.pmid for r in spec.refs() if r.pmid] or None, self.events)
            issues += ex_issues
            lap('existing-reaction check')
        refs = spec.refs()
        for ref in refs:                          # every paper's text goes with the session (search, quote checks for edits)
            if ref.source not in papers:
                paper_for(ref.source)
        texts = {src: p.to_dict() for src, p in papers.items() if src != 'main' and p is not None}
        main = (papers.get(refs[0].source) if refs else None) or papers.get('main')
        if len(refs) == 1 and 'main' in papers and not texts:        # a single PDF: loaded under 'main', tagged with its file name
            texts = {refs[0].source: papers['main'].to_dict()} if papers['main'] is not None else {}
        return PipelineResult(draft, store.all(), issues, main.to_dict() if main else None, existing, usage, papers=texts)
