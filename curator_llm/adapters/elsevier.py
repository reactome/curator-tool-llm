"""Full text of an article on Elsevier's ScienceDirect (DOI 10.1016/..., Blood's 10.1182/..., see PREFIXES) through Elsevier's Article Retrieval API, as JATS XML.

The API answers with Elsevier's own XML; `to_jats` turns it into the JATS this project already reads for PubMed Central
papers (abstract, body sections by title, figure legends inside the section that first refers to them), so the paper is
extracted, quoted and checked like a PMC paper.

Needs ELSEVIER_API_KEY (dev.elsevier.com). Elsevier gives the full text only to a subscriber: from the institution's
network (on campus or its VPN), or with ELSEVIER_INSTTOKEN (an institution token Elsevier issues through the library).
Otherwise it answers with the abstract alone, which `to_jats` reports as no full text (None). The API's PDF is only the
first page, so it is not used.
"""
import os
import xml.etree.ElementTree as ET
from typing import Optional
from xml.sax.saxutils import escape

API = 'https://api.elsevier.com/content/article/doi/'


# DOI prefixes of what Elsevier's API serves: its own (10.1016, and the older 10.1053 / 10.1067 imprints) and society
# journals now on ScienceDirect: ASH (Blood, Blood Advances: 10.1182), ASBMB (JBC: 10.1074), ASPET (JPET: 10.1124)
PREFIXES = ('10.1016/', '10.1053/', '10.1067/', '10.1182/', '10.1074/', '10.1124/')


def is_elsevier(doi: str) -> bool:
    return (doi or '').lower().startswith(PREFIXES)


def configured() -> bool:
    return bool(os.getenv('ELSEVIER_API_KEY'))


def fetch_xml(doi: str, http=None) -> tuple:
    """(Elsevier full-text XML or None, why not)."""
    import requests
    http = http or requests
    key = os.getenv('ELSEVIER_API_KEY')
    if not key:
        return None, 'no ELSEVIER_API_KEY'
    headers = {'X-ELS-APIKey': key, 'Accept': 'text/xml'}
    if os.getenv('ELSEVIER_INSTTOKEN'):
        headers['X-ELS-Insttoken'] = os.getenv('ELSEVIER_INSTTOKEN')
    try:
        r = http.get(API + doi, params={'view': 'FULL'}, headers=headers, timeout=60)
    except Exception as e:
        return None, f'Elsevier API: {type(e).__name__}'
    status = getattr(r, 'status_code', 200)
    if status != 200:
        return None, f'Elsevier API: HTTP {status}'
    return r.text, ''


def _ln(tag) -> str:
    return tag.split('}')[-1] if isinstance(tag, str) else ''


def _text(e) -> str:
    return ' '.join(''.join(e.itertext()).split())


def to_jats(xml: str) -> Optional[str]:
    """Elsevier full-text XML -> minimal JATS (<article> with front/abstract and body/sec/title/p/fig), or None when it
    holds no body (not entitled: abstract only)."""
    try:
        root = ET.fromstring(xml)
    except ET.ParseError:
        return None
    article = next((e for e in root.iter() if _ln(e.tag) in ('article', 'converted-article', 'simple-article')), None)
    if article is None:
        return None
    body = next((c for c in article if _ln(c.tag) == 'body'), None)
    sections = next((c for c in body if _ln(c.tag) == 'sections'), None) if body is not None else None
    if sections is None or not any(_ln(c.tag) == 'section' for c in sections):
        return None
    head = next((c for c in article if _ln(c.tag) == 'head'), None)
    title = next((_text(e) for e in (head.iter() if head is not None else []) if _ln(e.tag) == 'title'), '')
    abstracts = [a for a in (head.iter() if head is not None else []) if _ln(a.tag) == 'abstract'
                 and (a.get('class') or 'author') not in ('graphical', 'author-highlights', 'teaser', 'editor-highlights')]
    abstract = ' '.join(_text(p) for a in abstracts for p in a.iter() if _ln(p.tag) == 'simple-para')

    figures = {}
    for f in article.iter():
        if _ln(f.tag) == 'figure' and f.get('id'):
            label = next((_text(c) for c in f if _ln(c.tag) == 'label'), '')
            caption = next((_text(c) for c in f if _ln(c.tag) == 'caption'), '')
            if caption:
                figures[f.get('id')] = (label, caption)
    placed = set()

    def fig(fid):
        label, caption = figures[fid]
        return f'<fig><label>{escape(label)}</label><caption><p>{escape(caption)}</p></caption></fig>'

    def sec(e) -> str:
        out = []
        t = next((_text(c) for c in e if _ln(c.tag) == 'section-title'), '')
        out.append(f'<sec><title>{escape(t)}</title>')
        for c in e:
            tag = _ln(c.tag)
            if tag == 'section':
                out.append(sec(c))
            elif tag in ('para', 'simple-para'):
                out.append(f'<p>{escape(_text(c))}</p>')
                for a in c.iter():
                    rid = a.get('refid') if _ln(a.tag) == 'float-anchor' else None
                    if rid in figures and rid not in placed:
                        placed.add(rid)
                        out.append(fig(rid))
        out.append('</sec>')
        return ''.join(out)

    parts = [sec(s) for s in sections if _ln(s.tag) == 'section']
    rest = [fid for fid in figures if fid not in placed]
    if rest:
        parts.append('<sec><title>Figures</title>' + ''.join(fig(fid) for fid in rest) + '</sec>')
    return ('<article><front><article-meta><title-group><article-title>' + escape(title)
            + '</article-title></title-group>' + (f'<abstract><p>{escape(abstract)}</p></abstract>' if abstract else '')
            + '</article-meta></front><body>' + ''.join(parts) + '</body></article>')
