"""Downloading by hand: pages opened a batch at a time, each downloaded PDF recognised and filed as <PMID>.pdf."""
import csv
import os

from curator_llm.download_helper import main
from tests.test_spreadsheet import pdf_bytes


def write_list(path, rows):
    with open(path, 'w', newline='') as f:
        w = csv.writer(f, delimiter='\t')
        w.writerow(['row', 'pmid', 'pmcid', 'save as', 'PMC page', 'DOI link', 'publisher', 'title', 'why'])
        for r in rows:
            w.writerow(r)


def test_batches_open_pages_and_file_downloads_by_paper(tmp_path):
    lst, pdf, dl = tmp_path / 'todo.tsv', tmp_path / 'pdf', tmp_path / 'Downloads'
    dl.mkdir()
    write_list(lst, [['1', '111111', '', '111111.pdf', '', 'https://doi.org/10.1158/aaa.1', 'AACR', 'Alpha paper', ''],
                     ['2', '222222', '', '222222.pdf', '', 'https://doi.org/10.1038/bbb.2', 'Springer', 'Beta paper', ''],
                     ['3', '333333', '', '333333.pdf', '', '', '', 'Gamma paper', ''],
                     ['4', '444444', '', '444444.pdf', '', 'https://doi.org/10.1080/ddd.4', 'T&F', 'Delta paper', '']])
    pdf.mkdir()
    (pdf / '444444.pdf').write_bytes(b'%PDF already here')                # skipped
    opened, lines = [], []

    def opener(url):                                                     # the "browser": downloads as it opens
        opened.append(url)
        if url.endswith('aaa.1'):
            (dl / 'aacr-download.pdf').write_bytes(pdf_bytes('Alpha paper', 'doi: 10.1158/aaa.1'))
        if url.endswith('bbb.2'):
            (dl / 'supplement.pdf').write_bytes(pdf_bytes('Supplementary tables', 'doi: 10.1038/zzz'))
    keys = iter([None, ''])                                               # wait once, then Enter (give up on the rest)
    assert main([str(lst), '--pdf-dir', str(pdf), '--downloads', str(dl), '--batch', '3'], opener=opener,
                wait_key=lambda t: next(keys, 'q'), say=lines.append) == 0
    assert opened == ['https://doi.org/10.1158/aaa.1', 'https://doi.org/10.1038/bbb.2',
                      'https://pubmed.ncbi.nlm.nih.gov/333333/']             # no DOI: its PubMed page
    assert open(pdf / '111111.pdf', 'rb').read(4) == b'%PDF' and not (dl / 'aacr-download.pdf').exists()
    assert (dl / 'supplement.pdf').exists() and not (pdf / '222222.pdf').exists()
    assert any('supplement.pdf: none of these papers' in m for m in lines)
    assert '2 paper(s) still missing: 222222, 333333' in lines[-1]
