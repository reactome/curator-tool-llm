"""Owns the life of an annotation session: start it (background job), edit it through proposals, and
(re)emit instances and issues whenever the draft changes. All writes to the store go through here."""
import functools
import inspect
import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Dict, List, Optional, Tuple

from curator_llm.models.evidence import ClaimOrigin, Evidence, Verification
from curator_llm.models.session import ChangeLogEntry, Issue, PaperInfo, Proposal, ReactionQA, Session
from curator_llm.models.usage import UsageEntry
from curator_llm.ports.jobs import JobRunner
from curator_llm.ports.pipeline import PaperRef, Pipeline, PipelineInput
from curator_llm.ports.sessions import SessionStore
from curator_llm.services import issues as iss
from curator_llm.services.emitter import emit_user_instances
from curator_llm.services.evidence_store import EvidenceStore
from curator_llm.services.existing_events import find_existing
from curator_llm.services.paper_text import PaperText
from curator_llm.services.patching import PatchError, apply_patch, describe_changes, touched_reactions
from curator_llm.services.qa import AUTO_RULE_CODES, auto_findings, qa_reaction, rank_results
from curator_llm.services.suggestions import remove_reaction_ops, suggest_fixes as make_suggestions


class ProposalError(ValueError):
    """An edit, check or decision that cannot be done; the message is safe to show to the curator or the model."""


_CLAIM_FIELDS = {'inputs', 'outputs', 'catalyst', 'regulations', 'preceding'}
_locks_guard = threading.Lock()
_locks: Dict[str, threading.Lock] = {}


logger = logging.getLogger(__name__)


def _locked(method):
    """Serialise operations that read-modify-write one session (two tabs, or chat plus the UI)."""
    @functools.wraps(method)
    def wrapper(self, owner, session_id, *args, **kwargs):
        with _locks_guard:
            lock = _locks.setdefault(session_id, threading.Lock())
        with lock:
            return method(self, owner, session_id, *args, **kwargs)
    return wrapper


def _needs_evidence(ops: List[dict]) -> bool:
    """Changing what a reaction IS (participants, catalyst, regulation, order) or adding/removing a
    reaction is a claim about the paper. Renames, summations and identifier fixes are not."""
    for op in ops:
        parts = op.get('path', '').split('/')[1:]
        if len(parts) >= 2 and parts[0] == 'reactions':
            if len(parts) == 2 and op.get('op') in ('add', 'remove'):
                return True
            if len(parts) >= 3 and parts[2] in _CLAIM_FIELDS:
                return True
    return False


def _carry_over(previous: List[Issue], fresh: List[Issue], key: Callable[[Issue], tuple]) -> None:
    """Give recurring issues the id and status they had before, so a curator's reference to an issue and
    their decision to dismiss it survive a re-run."""
    old = {key(i): (i.status, i.id) for i in previous}
    for i in fresh:
        if key(i) in old:
            i.status, i.id = old[key(i)]


def changed_keys(old, new) -> Tuple[set, set]:
    """(participant keys, reaction keys) that an edit added or changed: what needs resolving again."""
    def diff(a: dict, b: dict) -> set:
        return {k for k, v in b.items() if k not in a or a[k] != v}
    dump = lambda xs: {k: v.model_dump(mode='json') for k, v in xs}
    return (diff(dump(old.participants.items()), dump(new.participants.items())),
            diff(dump((r.key, r) for r in old.reactions), dump((r.key, r) for r in new.reactions)))


class SessionService:
    def __init__(self, store: SessionStore, jobs: JobRunner, pipeline: Pipeline,
                 resolver_factory: Optional[Callable] = None, events=None, qa_model=None, auto_qa: bool = False,
                 qa_workers: int = 8):
        self.store, self.jobs, self.pipeline = store, jobs, pipeline
        self.resolver_factory = resolver_factory     # () -> Resolver, to resolve entities an edit introduces
        self.events = events                         # EventLookup, to check for existing Reactome events
        # with auto_qa, every reaction of a new draft gets the model's QA review before the session is ready (not for a
        # replayed run, which promises no model calls); the curator can always run it again (POST .../qa)
        self.qa_model, self.auto_qa, self.qa_workers = qa_model, auto_qa, qa_workers

    def _ready(self, owner: str, session_id: str) -> Session:
        s = self.store.get(session_id, owner)
        if s is None or s.draft is None:
            raise ProposalError('session is not ready')
        return s

    # ── lifecycle ──────────────────────────────────────────────────────────
    def start(self, owner: str, spec: PipelineInput, source_label: Optional[str] = None) -> Tuple[str, str]:
        """Create the session, queue the pipeline, return (session_id, job_id)."""
        refs = spec.refs()
        papers = [PaperInfo(source=r.source, kind='pmid' if r.pmid else 'pdf', pmid=r.pmid or r.pdf_pmid,
                            name=r.label or (r.pmid if r.pmid else r.source), review=r.review) for r in refs]
        first_pmid = next((r.pmid or r.pdf_pmid for r in refs if r.pmid or r.pdf_pmid), None)
        s = Session(owner=owner, pmid=first_pmid, focus=spec.focus, papers=papers,
                    source=source_label or self._source_label(papers))
        self.store.save(s)
        job_id = self.jobs.submit(owner, lambda report: self._run(s.id, owner, spec, report))
        return s.id, job_id

    @staticmethod
    def _source_label(papers: List[PaperInfo]) -> str:
        """What the session list shows: the paper itself, or the first few of several."""
        if len(papers) == 1:
            return papers[0].name
        shown = ', '.join(p.name for p in papers[:3])
        return f'{len(papers)} papers: {shown}' + (', ...' if len(papers) > 3 else '')

    def _run(self, session_id: str, owner: str, spec: PipelineInput, report: Callable[[str], None]) -> str:
        def progress(msg: str):
            report(msg)
            cur = self.store.get(session_id, owner)
            cur.status, cur.progress = 'running', msg
            self.store.save(cur)
        progress('starting')
        try:
            result = self.pipeline.run(spec, progress)
            s = self.store.get(session_id, owner)
            s.draft, s.evidence, s.paper = result.draft, result.evidence, result.paper
            s.paper_texts = dict(result.papers)
            for p in s.papers:                                 # review or research, as decided for the run
                if p.source in result.reviews:
                    p.review = result.reviews[p.source]
            s.existing, s.issues = list(result.existing), list(result.issues)
            s.usage, s.usage_source = list(result.usage), 'saved' if result.replayed else 'run'
            for p in s.papers:                                 # a PDF's PubMed ID: its reactions cite it
                if p.kind == 'pdf' and p.pmid:
                    self.cite_paper(s, p.source, p.pmid)
            self.refresh(s)
            if self.auto_qa and self.qa_model is not None and not result.replayed and s.draft.reactions:
                progress(f'checking each reaction ({len(s.draft.reactions)})')
                self.qa_into(s, self.qa_model, self.qa_workers)
            self.refresh_suggestions(s)
            s.status, s.progress, s.error = 'ready', 'done', None
            s.change_log.append(ChangeLogEntry(actor='pipeline', action='created',
                                               detail=f'{len(result.draft.reactions)} reactions'))
        except Exception as e:
            s = self.store.get(session_id, owner)
            s.status, s.error = 'failed', f'{type(e).__name__}: {e}'
            self.store.save(s)
            raise
        self.store.save(s)
        return session_id

    def cite_paper(self, s: Session, source: str, pmid: str, old: Optional[str] = None) -> int:
        """Make the reactions from paper `source` cite `pmid` (replacing `old`, unless another paper of the session has
        that ID too): their pmids, their quotes' pmid and the pathways listing them. The LiteratureReference is the
        existing one in Reactome when there is one (resolver), else a new one the front-end fills in from PubMed.
        Returns how many reactions now cite it; `s` is not saved here."""
        d = s.draft
        if d is None:
            return 0
        if len(s.papers) <= 1:
            ev_ids = {e.id for e in s.evidence}
        else:
            ev_ids = {e.id for e in s.evidence if e.source == source}
        keep_old = old and any(p.pmid == old for p in s.papers if p.source != source)
        for e in s.evidence:
            if e.id in ev_ids:
                e.pmid = pmid
        keys = set()
        for r in d.reactions:
            if len(s.papers) <= 1 or ev_ids.intersection(r.evidence_ids):
                r.pmids = [m for m in r.pmids if m != old or keep_old]
                if pmid not in r.pmids:
                    r.pmids.append(pmid)
                keys.add(r.key)
        if d.pathway is not None:
            for _, pw in d.pathway.walk():
                if keys.intersection(pw.reactions) or (pw is d.pathway and keys):
                    pw.pmids = [m for m in pw.pmids if m != old or keep_old]
                    if pmid not in pw.pmids:
                        pw.pmids.append(pmid)
        if old and not keep_old:
            d.publications.pop(old, None)
        if pmid not in d.publications and self.resolver_factory:
            try:
                ref = self.resolver_factory().publication(pmid)
            except Exception:                                  # the graph unreachable: a new reference is fine
                ref = None
            if ref:
                d.publications[pmid] = ref
        return len(keys)

    @_locked
    def set_paper_pmid(self, owner: str, session_id: str, source: str, pmid: Optional[str]) -> Session:
        """Give an uploaded PDF its PubMed ID after the fact (or correct it): the paper, its reactions, their quotes and
        pathways get it, and the 'no PubMed ID' issue goes. `pmid` None or '' takes it away again."""
        s = self._ready(owner, session_id)
        paper = next((p for p in s.papers if p.source == source), None)
        if paper is None:
            raise ProposalError(f'no paper {source!r} in this annotation')
        if paper.kind != 'pdf':
            raise ProposalError(f'{paper.name} came from PubMed; its PubMed ID cannot be changed')
        old, new = paper.pmid, (pmid or '').strip() or None
        if new == old:
            return s
        if new is None:
            self._uncite_paper(s, source, old)
        else:
            self.cite_paper(s, source, new, old=old)
        paper.pmid = new
        if len(s.papers) == 1:
            s.pmid = new
        s.change_log.append(ChangeLogEntry(actor=owner, action='set pubmed id',
                                           detail=f'{paper.name}: {old or "none"} -> {new or "none"}'))
        self.refresh(s)
        self.refresh_suggestions(s)
        self.store.save(s)
        return s

    @staticmethod
    def _uncite_paper(s: Session, source: str, old: Optional[str]) -> None:
        if not old or s.draft is None or any(p.pmid == old for p in s.papers if p.source != source):
            return
        for r in s.draft.reactions:
            r.pmids = [m for m in r.pmids if m != old]
        if s.draft.pathway is not None:
            for _, pw in s.draft.pathway.walk():
                pw.pmids = [m for m in pw.pmids if m != old]
        s.draft.publications.pop(old, None)
        for e in s.evidence:
            if e.source == source or len(s.papers) <= 1:
                e.pmid = None

    @staticmethod
    def reviews_of(s: Session) -> List[str]:
        """Source tags of the session's papers that are review articles (their cited statements are their evidence)."""
        return [p.source for p in s.papers if p.review]

    @staticmethod
    def qa_into(s: Session, model, workers: int = 8) -> list:
        """QA every reaction of `s` (model calls concurrent) and put the findings into its issues; `s` is not saved here.
        Returns the results, most urgent first."""
        reviews = SessionService.reviews_of(s)
        keys = [r.key for r in s.draft.reactions]
        with ThreadPoolExecutor(max_workers=max(1, min(workers, len(keys) or 1))) as pool:
            results = list(pool.map(lambda k: qa_reaction(s.draft, k, s.evidence, model, reviews), keys))
        for res in results:
            SessionService._merge_qa(s, res, model)
        iss.organize(s.issues, s.draft, s.proposals)
        return rank_results(results)

    @staticmethod
    def refresh(s: Session) -> None:
        """Re-emit instances from the draft and rebuild the issue list. Emitter issues are replaced on every
        refresh; issues that recur keep the id and status they had."""
        key = lambda i: (i.code, i.message, i.reaction_key, i.participant_key)
        alive = {r.key for r in s.draft.reactions}
        for k in [k for k in s.qa if k not in alive]:              # a removed reaction takes its QA with it
            del s.qa[k]
        kept = [i for i in s.issues if i.source not in ('emitter', 'checks')
                and (i.reaction_key is None or i.reaction_key in alive)]
        emit = emit_user_instances(s.draft, {e.id: e for e in s.evidence})
        s.user_instances, s.evidence_links, s.key_to_db_id = emit.user_instances, emit.evidence_links, emit.key_to_db_id
        s.participant_to_db_id = emit.participant_to_db_id
        have = {(i.code, i.participant_key) for i in kept}
        merged = kept + [f for f in iss.issues_from_draft(s.draft) if (f.code, f.participant_key) not in have]
        merged += iss.issues_from_notes('emitter', emit.warnings)
        merged += [Issue(source='checks', severity=f.severity, code=f.code, message=f.message, reaction_key=k)
                   for k, f in auto_findings(s.draft, s.evidence, SessionService.reviews_of(s))]
        if not SessionService._has_pmid(s) and any(not r.pmids for r in s.draft.reactions):
            merged.append(Issue(source='checks', severity='warning', code='paper_no_pmid',
                                message='the paper has no PubMed ID, so no reaction has a literature reference: add it to '
                                        'the reactions once the paper is in PubMed'))
        iss.link_to_instances(merged, emit.key_to_db_id, emit.participant_to_db_id)
        _carry_over(s.issues, merged, key)
        s.issues = iss.assign_ids(merged)
        iss.organize(s.issues, s.draft, s.proposals)

    @staticmethod
    def _has_pmid(s: Session) -> bool:
        return bool(s.pmid or any(p.pmid for p in s.papers))

    # ── proposals ──────────────────────────────────────────────────────────
    @staticmethod
    def _paper(s: Session) -> Optional[PaperText]:
        """The session's first paper."""
        return PaperText.from_dict(s.paper) if s.paper else None

    @staticmethod
    def papers_of(s: Session) -> Dict[str, PaperText]:
        """Every paper of the session by source tag, in order. A session made before several papers were supported
        has only `paper`; it is returned under its source label."""
        if s.paper_texts:
            return {src: PaperText.from_dict(d) for src, d in s.paper_texts.items()}
        if s.paper:
            return {(s.papers[0].source if s.papers else (s.source or 'paper')): PaperText.from_dict(s.paper)}
        return {}

    @staticmethod
    def pmids_of(s: Session) -> List[str]:
        return [p.pmid for p in s.papers if p.pmid] or ([s.pmid] if s.pmid else [])

    def search_papers(self, s: Session, query: str, section: Optional[str] = None, limit: int = 5,
                      source: Optional[str] = None) -> List[dict]:
        """Passages matching `query` in the session's papers (one paper if `source` is given), best first, each with the
        paper it is from."""
        hits = []
        for src, paper in self.papers_of(s).items():
            if source and src != source:
                continue
            for h in paper.search(query, section, top_k=limit):
                hits.append({'text': h.text, 'section': h.section, 'page': h.page, 'figure': h.figure,
                             'charSpan': h.char_span, 'score': h.score, 'source': src})
        hits.sort(key=lambda h: -(h['score'] or 0))
        return hits[:limit]

    def _verify_evidence(self, s: Session, drafts: List[dict]) -> List[Evidence]:
        """Quotes checked against the session's papers; a curator assertion needs no paper. A quote is found in whichever
        paper has it (`source` on the quote names one to try first). Raises on any quote not found."""
        papers, verified, failed = self.papers_of(s), [], []
        for raw in drafts:
            ev = Evidence(**raw)
            if ev.claim_origin == ClaimOrigin.CURATOR_ASSERTION:
                verified.append(ev)
            elif not papers:
                raise ProposalError('this session has no paper text to verify quotes against')
            else:
                order = ([ev.source] if ev.source in papers else []) + [k for k in papers if k != ev.source]
                found = None
                for src in order:
                    checked = papers[src].verify(ev)
                    if checked.verified != Verification.FAILED:
                        found = checked.model_copy(update={'source': src})
                        break
                (verified if found is not None else failed).append(found if found is not None else ev)
        if failed:
            raise ProposalError('these quotes were not found in the paper' + ('s' if len(papers) > 1 else '') +
                                ' (quote exactly, or use curator_assertion): ' + ' | '.join(f'"{f.quote[:100]}"' for f in failed))
        return verified

    def _build_proposal(self, s: Session, ops: List[dict], reason: str, evidence: Optional[List[dict]], actor: str,
                        curator_assertion: bool = False, skip_evidence_check: bool = False) -> Proposal:
        """Validate an edit against the session's draft and describe it. Not stored. `skip_evidence_check` is for the
        suggestions the service makes itself: the curator who accepts one is the one who decides it."""
        try:
            after = apply_patch(s.draft, ops)
        except PatchError as e:
            raise ProposalError(str(e)) from e
        verified = self._verify_evidence(s, evidence or [])
        if curator_assertion and not verified:
            verified.append(Evidence(quote=reason or 'curator assertion', claim_origin=ClaimOrigin.CURATOR_ASSERTION))
        if _needs_evidence(ops) and not verified and not skip_evidence_check:
            raise ProposalError('this edit changes what a reaction is, so it needs at least one verified '
                                'quote from the paper, or curator_assertion=true')
        after_keys = {r.key for r in after.reactions}
        p = Proposal(id=f'p-{1 + max([int(x.id.split("-")[1]) for x in s.proposals] or [0]):03d}',
                     reason=reason, ops=ops, summary=describe_changes(s.draft, after),
                     reaction_keys=[k for k in touched_reactions(s.draft, after) if k in after_keys],
                     evidence=verified, actor=actor)
        if not p.summary:
            raise ProposalError('this edit changes nothing')
        return p

    @_locked
    def propose(self, owner: str, session_id: str, ops: List[dict], reason: str = '',
                evidence: Optional[List[dict]] = None, actor: str = 'chat',
                curator_assertion: bool = False) -> Proposal:
        """Validate an edit and hold it for review. Nothing changes until it is accepted."""
        s = self._ready(owner, session_id)
        p = self._build_proposal(s, ops, reason, evidence, actor, curator_assertion)
        s.proposals.append(p)
        self.store.save(s)
        return p

    SUGGESTER = 'suggestions'

    def refresh_suggestions(self, s: Session) -> None:
        """Make the suggested fixes for the draft as it is now, as pending proposals (actor 'suggestions'). A pending one
        that no longer applies, or no longer fixes anything, is dropped; one the curator already accepted or rejected
        is not made again."""
        wanted = make_suggestions(s.draft, s.evidence, self.reviews_of(s), s.issues)
        same = lambda p, ops: p.ops == ops
        s.proposals = [p for p in s.proposals
                       if not (p.actor == self.SUGGESTER and p.status == 'pending' and not any(same(p, w.ops) for w in wanted))]
        for w in wanted:
            if any(same(p, w.ops) and p.actor == self.SUGGESTER and p.status in ('pending', 'accepted', 'rejected')
                   for p in s.proposals):
                continue
            try:
                s.proposals.append(self._build_proposal(s, w.ops, w.reason, None, self.SUGGESTER, skip_evidence_check=True))
            except ProposalError as e:
                logger.info('suggestion %s for %s not made: %s', w.code, w.reaction_key, e)
        iss.organize(s.issues, s.draft, s.proposals)

    @_locked
    def suggest_fixes(self, owner: str, session_id: str) -> List[Proposal]:
        """(Re)make the suggested fixes and return the pending ones."""
        s = self._ready(owner, session_id)
        self.refresh_suggestions(s)
        self.store.save(s)
        return [p for p in s.proposals if p.actor == self.SUGGESTER and p.status == 'pending']

    def _pending(self, owner: str, session_id: str, proposal_id: str) -> Tuple[Session, Proposal]:
        s = self.store.get(session_id, owner)
        if s is None:
            raise ProposalError('no such session')
        p = next((x for x in s.proposals if x.id == proposal_id), None)
        if p is None:
            raise ProposalError('no such proposal')
        if p.status != 'pending':
            raise ProposalError(f'proposal is already {p.status}')
        return s, p

    @_locked
    def accept(self, owner: str, session_id: str, proposal_id: str) -> Session:
        """Apply a proposal: patch the draft, register its evidence, resolve what it introduced, re-emit."""
        s, p = self._pending(owner, session_id, proposal_id)
        return self._apply(s, p, owner)

    @_locked
    def remove_reaction(self, owner: str, session_id: str, key: str, reason: str = '') -> Tuple[Session, Proposal]:
        """The curator removes a reaction directly (the reaction panel's "Remove this reaction"). It goes through the same
        path as accepting a proposal, so the change log, issues, QA, suggestions, other pending proposals and the emitted
        instances all follow. Removing is the curator's own decision, so it needs no quote."""
        s = self._ready(owner, session_id)
        r = next((x for x in s.draft.reactions if x.key == key), None)
        if r is None:
            raise LookupError(f'no reaction with key {key!r}')
        p = self._build_proposal(s, remove_reaction_ops(s.draft, key), reason or f'removed "{r.name}" ({key})', None,
                                 owner, skip_evidence_check=True)
        s.proposals.append(p)
        return self._apply(s, p, owner), p

    def _apply(self, s: Session, p: Proposal, owner: str) -> Session:
        """Accept proposal `p` on session `s` (the caller holds the session's lock) and save."""
        try:
            new = apply_patch(s.draft, p.ops)
        except PatchError as e:                       # the draft changed since the proposal was made
            p.status, p.decided_by, p.decided_at = 'stale', owner, time.time()
            self.store.save(s)
            raise ProposalError(f'proposal no longer applies to the current draft: {e}') from e
        evidence = EvidenceStore.load(s.evidence)         # already verified, against whichever paper each quote is from
        ids = [evidence.add(e)[0].id for e in p.evidence]
        keys = [r.key for r in new.reactions if r.key in p.reaction_keys]
        for r in new.reactions:
            if r.key in keys:
                r.evidence_ids = list(dict.fromkeys(r.evidence_ids + ids))
        old = s.draft
        s.draft, s.evidence = new, evidence.all()
        if self.resolver_factory:
            have = {(i.code, i.message) for i in s.issues}
            resolver = self.resolver_factory()
            # only what the edit changed is resolved again; the rest keeps what the last resolution found
            participants, reactions = changed_keys(old, new)
            if 'participants' in inspect.signature(resolver.resolve).parameters:
                notes = resolver.resolve(s.draft, participants, reactions)
            else:                                        # a resolver that always resolves everything
                notes = resolver.resolve(s.draft)
            if hasattr(resolver, 'match_existing'):      # an edited entity, or a new set, may already be in Reactome
                notes += resolver.match_existing(s.draft)
            s.issues += [i for i in iss.issues_from_notes('resolver', notes) if (i.code, i.message) not in have]
        self.refresh(s)
        self._recheck_existing(s, keys or None)
        p.status, p.decided_by, p.decided_at = 'accepted', owner, time.time()
        s.change_log.append(ChangeLogEntry(actor=owner, action=f'accepted {p.id}', detail='; '.join(p.summary)[:500]))
        # another pending edit that no longer applies (say, a chat edit of a reaction just removed) is stale now, so it
        # is not offered any more; suggestions are remade just below
        for q in s.proposals:
            if q.status == 'pending' and q is not p and q.actor != self.SUGGESTER:
                try:
                    apply_patch(s.draft, q.ops)
                except PatchError:
                    q.status, q.decided_by, q.decided_at = 'stale', owner, time.time()
        self.refresh_suggestions(s)
        self.store.save(s)
        return s

    @_locked
    def delete(self, owner: str, session_id: str) -> Session:
        """Delete a session (one annotation) for good, so the curator can start the papers again or tidy up their list.
        Returns what was deleted (the caller removes its uploaded PDFs). A session still queued or running is refused:
        its job lives on in the process and would save the session again when it finished, bringing it back."""
        s = self.store.get(session_id, owner)
        if s is None:
            raise LookupError('no such session')
        if s.status in ('queued', 'running'):
            raise ProposalError('This annotation is still running. Wait until it finishes, then delete it.')
        self.store.delete(session_id, owner)
        with _locks_guard:
            _locks.pop(session_id, None)
        return s

    @_locked
    def reject(self, owner: str, session_id: str, proposal_id: str) -> Session:
        s, p = self._pending(owner, session_id, proposal_id)
        p.status, p.decided_by, p.decided_at = 'rejected', owner, time.time()
        s.change_log.append(ChangeLogEntry(actor=owner, action=f'rejected {p.id}'))
        self.store.save(s)
        return s

    # ── checks that produce issues ─────────────────────────────────────────
    def run_qa(self, owner: str, session_id: str, reaction_key: str, model=None):
        """QA one reaction. Its previous QA issues are replaced (ids and statuses of recurring ones kept).
        The model call runs outside the session lock, so chat and the UI are not held up while it waits."""
        s = self._ready(owner, session_id)
        try:
            result = qa_reaction(s.draft, reaction_key, s.evidence, model, self.reviews_of(s))
        except KeyError:
            raise ProposalError(f'no reaction with key {reaction_key!r}')
        return self._apply_qa(owner, session_id, result, model)

    def run_qa_all(self, owner: str, session_id: str, model=None, workers: int = 8):
        """QA every reaction (the model calls run concurrently), record the findings as issues, and return the
        results most urgent first."""
        s = self._ready(owner, session_id)
        draft, evidence, reviews = s.draft, s.evidence, self.reviews_of(s)
        keys = [r.key for r in draft.reactions]
        with ThreadPoolExecutor(max_workers=max(1, min(workers, len(keys) or 1))) as pool:
            results = list(pool.map(lambda k: qa_reaction(draft, k, evidence, model, reviews), keys))
        applied = []
        for res in results:
            try:
                applied.append(self._apply_qa(owner, session_id, res, model))
            except ProposalError:                # the reaction was removed by an edit while the checks ran
                continue
        return rank_results(applied)

    @_locked
    def _apply_qa(self, owner: str, session_id: str, result, model=None):
        s = self._ready(owner, session_id)
        if not any(r.key == result.reaction_key for r in s.draft.reactions):
            raise ProposalError(f'no reaction with key {result.reaction_key!r}')
        self._merge_qa(s, result, model, actor=owner)
        self.refresh_suggestions(s)                       # a reaction found not to be one gets a suggestion to remove it
        self.store.save(s)
        return result

    @staticmethod
    def _merge_qa(s: Session, result, model=None, actor: str = 'pipeline') -> None:
        """Replace the reaction's QA issues with this result's (ids and statuses of recurring ones kept)."""
        reaction_key = result.reaction_key
        mine = lambda i: i.source == 'qa' and i.reaction_key == reaction_key
        no_pmid = not SessionService._has_pmid(s)            # then 'paper_no_pmid' says it once, not per reaction
        fresh = [Issue(source='qa', severity=f.severity, code=f.code, message=f.message, reaction_key=reaction_key,
                       instance_db_id=s.key_to_db_id.get(reaction_key), field=f.field)
                 for f in result.findings if f.code not in AUTO_RULE_CODES   # those are 'checks' issues already
                 and not (no_pmid and f.code == 'qa_no_literature_reference')]
        if result.is_reaction is False:
            fresh.insert(0, Issue(source='qa', severity='action', code='qa_not_a_reaction', reaction_key=reaction_key,
                                  instance_db_id=s.key_to_db_id.get(reaction_key),
                                  message='not a molecular reaction: ' + (result.not_reaction_reason or 'see the QA summary')))
        s.qa[reaction_key] = ReactionQA(priority=result.priority, summary=result.summary, score=result.score,
                                        is_reaction=result.is_reaction)
        _carry_over([i for i in s.issues if mine(i)], fresh, lambda i: (i.code, i.message, i.reaction_key))
        s.issues = iss.assign_ids([i for i in s.issues if not mine(i)] + fresh)
        if result.usage:
            s.usage.append(UsageEntry(step='qa', calls=1, detail=reaction_key, model=getattr(model, 'model', None),
                                      **result.usage))
        s.change_log.append(ChangeLogEntry(actor=actor, action=f'qa {reaction_key}', detail=result.verdict))

    @_locked
    def check_existing(self, owner: str, session_id: str, only: Optional[List[str]] = None) -> Session:
        """Compare the draft (or just the reactions in `only`) with Reactome's existing events and refresh
        the matching issues. Ids and statuses of issues that recur are kept."""
        s = self._ready(owner, session_id)
        self._recheck_existing(s, only)
        self.store.save(s)
        return s

    def _recheck_existing(self, s: Session, only: Optional[List[str]] = None) -> None:
        if self.events is None or s.draft is None:
            return
        matches, fresh = find_existing(s.draft, self.pmids_of(s) or None, self.events, only)
        in_scope = lambda i: only is None or i.reaction_key in only
        stale = [i for i in s.issues if i.source == 'existing' and in_scope(i)]
        _carry_over(stale, fresh, lambda i: (i.code, i.message, i.reaction_key, i.participant_key))
        iss.link_to_instances(fresh, {k: v for k, v in s.key_to_db_id.items() if v is not None})
        s.issues = iss.assign_ids([i for i in s.issues if i not in stale] + fresh)
        s.existing = [m for m in s.existing if only is not None and m.reaction_key not in only] + matches
