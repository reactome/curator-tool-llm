"""Does Reactome already have this reaction? Decided by Reactome's DEFINING attributes (services/defining_compare.py),
the rules curator-tool-ws reads from the curation schema and uses for its own duplicate check (matchInstances).

1. Candidates (recall): events that cite the paper, events catalysed by the draft catalyst's molecules (or sharing its
   participants' molecules), and events using one of the draft's existing instances as an input or output.
2. Comparison: the draft reaction as the emitter makes it (new instances included) against each candidate.
     same     every defining attribute matches all the way down: inputs, outputs and catalyst activity are the same
              instances (or instances with the same defining attributes), not a disease variant
     similar  score >= SIMILAR (0.4): each defining attribute (inputs, outputs, catalyst; one neither has is left out)
              scores per instance: 1 identical, 0.75 the same molecules placed, modified or assembled differently, up to
              0.4 for the molecules the rest share; a disease variant halves it. An event citing the paper needs 0.3
              (SIMILAR_CITED); every event citing it is listed in the paper_already_curated issue anyway.
              The reasons say what differs, attribute by attribute.
   A model organism's reaction is compared as it is (a mouse reaction with mouse events) and so is the human reaction
   inferred from it (services/orthology.py).

Without the defining attributes (curator-tool-ws not configured or not reachable) nothing is compared: an issue says so.
"""
import collections
import logging
from typing import List, Optional, Sequence, Tuple, Union

from curator_llm.models.reactome import ReactomeDraft
from curator_llm.models.session import ExistingMatch, Issue
from curator_llm.services.defining_compare import Graph, compare_reactions

logger = logging.getLogger(__name__)
SIMILAR = 0.4
SIMILAR_CITED = 0.3      # an event curated from the same paper: a somewhat lower bar
MAX_CANDIDATES = 60


def _unavailable(e: Exception, key: Optional[str] = None, what: str = 'Reactome') -> Issue:
    return Issue(source='existing', severity='warning', code='existing_check_unavailable', reaction_key=key,
                 message=f'could not check {what} for existing reactions ({type(e).__name__}: {e})'[:400])


def _candidates(g: Graph, rid: int, events, citing) -> list:
    """Events worth comparing with emitted reaction `rid`."""
    kids = lambda att: g.children(rid, att)
    cats = sorted(sum((g.core(i) for i in kids('catalystActivity')), collections.Counter()))
    parts = sorted(set(cats) | set(sum((g.core(i) for i in kids('input') + kids('output')), collections.Counter())))
    found = {e.db_id: e for e in citing}
    for e in events.candidate_events(cats, parts, limit=MAX_CANDIDATES) if (cats or parts) else []:
        found.setdefault(e.db_id, e)
    existing = sorted({i for i in kids('input') + kids('output') if i > 0})
    by_use = getattr(events, 'events_with_participants', None)
    for e in (by_use(existing, limit=MAX_CANDIDATES) if by_use and existing else []):
        found.setdefault(e.db_id, e)
    return list(found.values())


def find_existing(draft: ReactomeDraft, pmid: Union[None, str, Sequence[str]], events,
                  only: Optional[List[str]] = None) -> Tuple[List[ExistingMatch], List[Issue]]:
    """Matches (best first per reaction, at most 3 each) and the issues to show the curator. `pmid` is the paper's
    PMID, or the PMIDs of several papers. `events` is a DefiningEventLookup."""
    from curator_llm.services.emitter import emit_user_instances
    from curator_llm.services.orthology import SUFFIX
    issues: List[Issue] = []
    pmids = [pmid] if isinstance(pmid, str) else list(pmid or [])
    try:
        citing = list({e.db_id: e for p in pmids for e in events.events_citing(p)}.values())
    except Exception as e:
        logger.warning('existing-event lookup failed: %s', e)
        return [], [_unavailable(e)]
    cited_ids = {e.db_id for e in citing}
    if citing and only is None:                       # paper-level, so only a full check reports it
        names = '; '.join(f'"{e.display_name}" ({e.st_id})' for e in citing[:5])
        issues.append(Issue(source='existing', severity='info', code='paper_already_curated',
                            message=f'Reactome already has {len(citing)} event(s) citing '
                                    f'{"PMID " + pmids[0] if len(pmids) == 1 else "these papers (PMID " + ", ".join(pmids) + ")"}: {names}'))
    if not hasattr(events, 'defining'):
        return [], issues + [Issue(source='existing', severity='warning', code='existing_check_unavailable',
                                   message='Reactome\'s defining attributes are not available (curator-tool-ws is not '
                                           'configured: WS_BASE_URL, WS_USERNAME, WS_PASSWORD), so reactions were not '
                                           'compared with Reactome')]
    emitted = emit_user_instances(draft)
    g = Graph(events, emitted.user_instances['newInstances'])
    try:
        g.ref_attributes()                            # reads the defining attributes from curator-tool-ws
    except Exception as e:
        logger.warning('defining attributes unavailable: %s', e)
        return [], issues + [_unavailable(e, what='curator-tool-ws (Reactome\'s defining attributes)')]
    matches: List[ExistingMatch] = []
    for r in draft.reactions:
        if (only is not None and r.key not in only) or r.existing is not None:
            continue
        scored: List[ExistingMatch] = []
        for key, prefix in ((r.key, ''), (r.key + SUFFIX, 'the human reaction inferred from it: ')):
            rid = emitted.key_to_db_id.get(key)
            if rid is None or rid > 0:
                continue
            try:
                g.load([rid])
                cands = _candidates(g, rid, events, citing)
                g.load([e.db_id for e in cands])
            except Exception as e:
                logger.warning('candidate lookup failed for %s: %s', r.key, e)
                issues.append(_unavailable(e, r.key))
                break
            for e in cands:
                same, score, detail, reasons = compare_reactions(g, rid, e.db_id)
                cited = e.db_id in cited_ids
                if not same and score < (SIMILAR_CITED if cited else SIMILAR):
                    continue
                cat = detail.get('catalystActivity', '')
                scored.append(ExistingMatch(
                    reaction_key=r.key, db_id=e.db_id, display_name=e.display_name, st_id=e.st_id,
                    level='same' if same else 'similar', score=round(score + (0.01 if cited else 0), 3),
                    similarity=round(score, 3), overlap=round(score, 3), cites_pmid=cited,
                    catalyst_match=same or cat in ('identical', 'none on either side'),
                    reasons=[prefix + x for x in (['every defining attribute matches'] + reasons if same else reasons)]
                            + (['cites this paper'] if cited else [])))
        scored.sort(key=lambda m: (m.level != 'same', -m.score))
        matches += scored[:3]
        for m in scored[:3]:
            tag = ' (cites this paper)' if m.cites_pmid else ''
            human = m.reasons[0].startswith('the human reaction')
            subject = f'The human reaction inferred from "{r.name}"' if human else f'"{r.name}"'
            if m.level == 'same':
                issues.append(Issue(source='existing', severity='action', code='existing_reaction_match', reaction_key=r.key,
                                    message=f'{subject} is already in Reactome as "{m.display_name}" ({m.st_id}){tag}: its '
                                            f'inputs, outputs and catalyst activity are the same; reuse it instead of '
                                            f'adding a new reaction'))
            else:
                issues.append(Issue(source='existing', severity='info', code='existing_reaction_similar', reaction_key=r.key,
                                    message=f'{subject} is similar to the existing "{m.display_name}" ({m.st_id}){tag}: '
                                            + '; '.join(x.removeprefix('the human reaction inferred from it: ')
                                                        for x in m.reasons if x != 'cites this paper')))
    return matches, issues
