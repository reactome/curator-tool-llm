"""Elsevier full text for a paper PMC has no text for: the API's XML turned into JATS, saved as <PMID>.xml in the PMC
folder, and read from there by PMID like PMC's own text."""
import os
import sys
import types

from curator_llm.adapters import elsevier
from curator_llm.spreadsheet import Paper, fetch_publisher_text

NS = ('xmlns="http://www.elsevier.com/xml/svapi/article/dtd" xmlns:ce="http://www.elsevier.com/xml/common/dtd" '
      'xmlns:ja="http://www.elsevier.com/xml/ja/dtd" xmlns:xocs="http://www.elsevier.com/xml/xocs/dtd"')
FULL = f'''<full-text-retrieval-response {NS}><originalText><xocs:doc><xocs:serial-item><ja:article>
<ja:head><ce:title>Venetoclax &amp; NOXA</ce:title>
 <ce:abstract class="author"><ce:abstract-sec><ce:simple-para>Azacitidine induces NOXA.</ce:simple-para></ce:abstract-sec></ce:abstract>
 <ce:abstract class="graphical"><ce:abstract-sec><ce:simple-para>A picture.</ce:simple-para></ce:abstract-sec></ce:abstract>
</ja:head>
<ja:body><ce:sections>
 <ce:section><ce:label>1</ce:label><ce:section-title>Introduction</ce:section-title><ce:para>BCL-2 matters.</ce:para></ce:section>
 <ce:section><ce:section-title>Results</ce:section-title>
  <ce:section><ce:section-title>NOXA binds MCL-1</ce:section-title>
   <ce:para>NOXA bound MCL-1 (<ce:cross-ref refid="f1">Fig. 1</ce:cross-ref>).<ce:float-anchor refid="f1"/></ce:para>
   <ce:para>{'Azacitidine raised NOXA protein in MOLM-13 cells. ' * 40}</ce:para></ce:section>
 </ce:section>
</ce:sections></ja:body>
<ce:floats><ce:figure id="f1"><ce:label>Fig. 1</ce:label><ce:caption><ce:simple-para>NOXA pulls down MCL-1.</ce:simple-para></ce:caption></ce:figure>
 <ce:figure id="f2"><ce:label>Fig. 2</ce:label><ce:caption><ce:simple-para>Not referred to.</ce:simple-para></ce:caption></ce:figure></ce:floats>
</ja:article></xocs:serial-item></xocs:doc></originalText></full-text-retrieval-response>'''
ABSTRACT_ONLY = f'''<full-text-retrieval-response {NS}><coredata/><originalText><xocs:doc><xocs:serial-item><ja:article>
<ja:head><ce:abstract class="author"><ce:abstract-sec><ce:simple-para>Only this.</ce:simple-para></ce:abstract-sec></ce:abstract></ja:head>
</ja:article></xocs:serial-item></xocs:doc></originalText></full-text-retrieval-response>'''


def test_elsevier_xml_becomes_jats_with_sections_and_figure_legends_where_cited():
    from curator_llm.services.paper_text import PaperText
    jats = elsevier.to_jats(FULL)
    pt = PaperText.from_jats('1', jats)
    assert [s for _, s in pt.section_starts] == ['Abstract', 'Introduction', 'NOXA binds MCL-1', 'Figures']   # as for PMC: a title over text
    assert 'A picture' not in pt.text and 'Azacitidine induces NOXA.' in pt.text
    assert pt.text.index('NOXA pulls down MCL-1') < pt.text.index('Not referred to')      # in its section, the rest last
    assert len(pt.figure_spans) == 2
    assert elsevier.to_jats(ABSTRACT_ONLY) is None and elsevier.to_jats('not xml') is None
    assert elsevier.is_elsevier('10.1016/j.bcp.2023.115759') and elsevier.is_elsevier('10.1182/blood.x')
    assert not elsevier.is_elsevier('10.1038/s41375-1')


class Http:
    def __init__(self, body, status=200):
        self.body, self.status, self.calls = body, status, []

    def get(self, url, params=None, headers=None, timeout=None):
        self.calls.append((url, headers))
        return types.SimpleNamespace(status_code=self.status, text=self.body)


def test_the_spreadsheet_saves_elsevier_text_by_pmid_and_reuses_it(tmp_path, monkeypatch):
    monkeypatch.setenv('ELSEVIER_API_KEY', 'k')
    monkeypatch.delenv('ELSEVIER_INSTTOKEN', raising=False)
    a = Paper(row='1', pmid='37604291', doi='10.1016/j.x.1', text='no PMCID (not in PubMed Central)')
    b = Paper(row='2', pmid='222', doi='10.1038/s41375.2', text='no PMCID (not in PubMed Central)')   # not Elsevier
    c = Paper(row='3', pmid='333', doi='10.1016/j.x.3', text='downloaded')                           # PMC has it
    http = Http(FULL)
    fetch_publisher_text([a, b, c], str(tmp_path), lambda m: None, http)
    assert [u for u, _ in http.calls] == [elsevier.API + '10.1016/j.x.1'] and http.calls[0][1]['X-ELS-APIKey'] == 'k'
    assert a.has_text and a.via == 'Elsevier XML' and not b.has_text
    assert '<body>' in open(tmp_path / '37604291.xml').read()
    again = Paper(row='1', pmid='37604291', doi='10.1016/j.x.1', text='no PMCID (not in PubMed Central)')
    fetch_publisher_text([again], str(tmp_path), lambda m: None, Http('unused'))
    assert again.has_text and 'cached' in again.text


def test_abstract_only_or_no_key_leaves_the_paper_to_fetch(tmp_path, monkeypatch):
    monkeypatch.setenv('ELSEVIER_API_KEY', 'k')
    a = Paper(row='1', pmid='37604291', doi='10.1016/j.x.1', text='no PMCID (not in PubMed Central)')
    lines = []
    fetch_publisher_text([a], str(tmp_path), lines.append, Http(ABSTRACT_ONLY))
    assert not a.has_text and 'abstract only' in a.text and not os.path.exists(tmp_path / '37604291.xml')
    assert any('VPN' in m for m in lines)
    monkeypatch.delenv('ELSEVIER_API_KEY')
    b = Paper(row='1', pmid='37604291', doi='10.1016/j.x.1', text='no PMCID')
    lines.clear()
    fetch_publisher_text([b], str(tmp_path), lines.append, Http(FULL))
    assert not b.has_text and any('ELSEVIER_API_KEY' in m for m in lines)


def test_the_extraction_reads_a_pmids_saved_text_from_the_pmc_folder(tmp_path, monkeypatch):
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), 'reactome_llm'))
    import PubMedFetcher as f
    monkeypatch.setattr(f, 'CACHE_DIR', str(tmp_path))
    monkeypatch.setattr(f, 'FULLTEXT_CACHE_DIR', str(tmp_path / 'none'))
    assert f.read_fulltext_cache('37604291') is None
    (tmp_path / '37604291.xml').write_text(elsevier.to_jats(FULL), encoding='utf-8')
    assert '<body>' in f.read_fulltext_cache('37604291')
    source, text, how = f.load_source('37604291')
    assert source == 'PMID:37604291' and 'NOXA bound MCL-1' in text and 'BCL-2 matters' not in text   # its Results


def test_wiley_pdfs_are_fetched_checked_and_saved_by_pmid(tmp_path, monkeypatch):
    from curator_llm.adapters import wiley
    from curator_llm.spreadsheet import fetch_publisher_pdfs
    from tests.test_spreadsheet import pdf_bytes
    monkeypatch.setenv('WILEY_TDM_TOKEN', 't')
    monkeypatch.setattr(wiley, 'PAUSE', 0)
    pdfs = {'10.1111/ejh.1': pdf_bytes('Venetoclax in AML', 'doi: 10.1111/ejh.1'),
            '10.1002/ajh.2': pdf_bytes('Another paper entirely', 'doi: 10.1002/ajh.999')}

    class H:
        calls = []

        def get(self, url, headers=None, timeout=None):
            import urllib.parse
            doi = urllib.parse.unquote(url.split('/articles/')[1])
            self.calls.append((doi, headers))
            return types.SimpleNamespace(status_code=200 if doi in pdfs else 403, content=pdfs.get(doi, b'denied'))

    a = Paper(row='1', pmid='32659848', doi='10.1111/ejh.1', text='no PMCID', title='Venetoclax in AML')
    b = Paper(row='2', pmid='38071734', doi='10.1002/ajh.2', text='no PMCID', title='Venetoclax in MDS')   # wrong PDF
    c = Paper(row='3', pmid='38071735', doi='10.1002/ajh.3', text='no PMCID')                             # refused
    d = Paper(row='4', pmid='38071736', doi='10.1038/s41375.4', text='no PMCID')                          # not Wiley
    h = H()
    fetch_publisher_pdfs([a, b, c, d], str(tmp_path), lambda m: None, h)
    assert [x for x, _ in h.calls] == ['10.1111/ejh.1', '10.1002/ajh.2', '10.1002/ajh.3']
    assert h.calls[0][1] == {'Wiley-TDM-Client-Token': 't'}
    assert a.pdf == str(tmp_path / '32659848.pdf') and a.pdf_note == 'downloaded from Wiley (TDM API)'
    assert b.pdf is None and 'neither its DOI nor its title' in b.text
    assert c.pdf is None and 'HTTP 403' in c.text and d.pdf is None
