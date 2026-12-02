"""Download by hand, a batch at a time, the papers a spreadsheet run could not fetch (its pdf_to_download.tsv).

    scripts/download_by_hand.sh tier12/pdf_to_download.tsv --pdf-dir pdf          # 10 at a time
    scripts/download_by_hand.sh tier12/pdf_to_download.tsv --pdf-dir pdf --batch 5 --downloads ~/Downloads

Opens each paper's page (its DOI link; a PubMed link when it has none) in the browser, 10 at a time. Download the PDFs
there as usual; meanwhile the Downloads folder is watched, and every new PDF whose first pages carry one of the
papers' DOI or title is moved into the PDF folder under the name the run looks for (<PMID>.pdf). Anything else (a
supplement, another paper) is left where it is. Press Enter for the next batch (or when a paper cannot be had: it stays
on the list for next time), q to stop. Papers already in the PDF folder are skipped, so it can be run again any time.
"""
import argparse
import csv
import os
import select
import shutil
import subprocess
import sys
import time
from typing import Dict, List, Optional


def read_list(path: str) -> List[Dict[str, str]]:
    with open(path, newline='') as f:
        return list(csv.DictReader(f, delimiter='\t'))


def link_of(row: Dict[str, str]) -> str:
    return row.get('DOI link') or (f"https://pubmed.ncbi.nlm.nih.gov/{row['pmid']}/" if row.get('pmid') else
                                   row.get('PMC page', ''))


def _doi(row: Dict[str, str]) -> str:
    return (row.get('DOI link') or '').replace('https://doi.org/', '')


def match(path: str, rows: List[Dict[str, str]]) -> Optional[Dict[str, str]]:
    """The row whose paper this PDF is (DOI or title on its first pages), or None."""
    from curator_llm.spreadsheet import pdf_is_paper
    try:
        body = open(path, 'rb').read()
    except OSError:
        return None
    for row in rows:
        if pdf_is_paper(body, _doi(row), row.get('title', ''))[0]:
            return row
    return None


def new_pdfs(folder: str, since: float, seen: set) -> List[str]:
    """Finished PDFs that appeared in `folder` after `since` (a browser's partial download has another extension)."""
    out = []
    for name in os.listdir(folder):
        path = os.path.join(folder, name)
        if (name.lower().endswith('.pdf') and path not in seen and os.path.isfile(path)
                and max(os.path.getmtime(path), os.stat(path).st_ctime) >= since - 2):   # ctime: when it landed here
            size = os.path.getsize(path)
            time.sleep(0.3)
            if size > 0 and size == os.path.getsize(path):          # not still being written
                out.append(path)
    return out


def main(argv: Optional[List[str]] = None, opener=None, wait_key=None, say=print) -> int:
    ap = argparse.ArgumentParser(prog='download_by_hand', description=__doc__.split('\n\n')[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__.split('\n\n', 1)[1])
    ap.add_argument('list', help="a spreadsheet run's pdf_to_download.tsv")
    ap.add_argument('--pdf-dir', required=True, help='the PDF folder the run reads (the papers are saved there)')
    ap.add_argument('--downloads', default=os.path.expanduser('~/Downloads'), help='where the browser saves (default '
                    '~/Downloads)')
    ap.add_argument('--batch', type=int, default=10, help='papers opened at a time (default 10)')
    a = ap.parse_args(argv)
    opener = opener or (lambda url: subprocess.run(['open' if sys.platform == 'darwin' else 'xdg-open', url],
                                                   check=False))
    wait_key = wait_key or _wait_key
    os.makedirs(a.pdf_dir, exist_ok=True)

    def missing() -> List[Dict[str, str]]:
        return [r for r in read_list(a.list) if r.get('save as')
                and not os.path.isfile(os.path.join(a.pdf_dir, r['save as']))]

    todo = missing()
    say(f'{len(todo)} paper(s) to download; PDFs from {a.downloads} go to {a.pdf_dir}')
    seen: set = set()
    skipped: set = set()
    while True:
        batch = [r for r in todo if r['save as'] not in skipped][:a.batch]
        if not batch:
            break
        since = time.time()
        say('')
        for i, r in enumerate(batch, 1):
            say(f"  {i:2}. PMID {r['pmid']:9} {r.get('publisher', '')[:28]:28} {r.get('title', '')[:70]}")
            opener(link_of(r))
        say('Download each PDF in the browser; they are picked up here. Enter: next batch, q: stop.')
        while True:
            for path in new_pdfs(a.downloads, since, seen):
                seen.add(path)
                row = match(path, batch) or match(path, todo)
                if row is None:
                    say(f'  ? {os.path.basename(path)}: none of these papers (left in {a.downloads})')
                    continue
                dest = os.path.join(a.pdf_dir, row['save as'])
                shutil.move(path, dest)
                say(f"  ✓ PMID {row['pmid']} -> {dest}")
                todo = [r for r in todo if r['save as'] != row['save as']]
            left = [r for r in batch if r in todo]
            if not left:
                say('  batch done')
                break
            key = wait_key(2.0)
            if key == 'q':
                say(f'{len(missing())} paper(s) still to download')
                return 0
            if key is not None:                            # Enter: the rest of this batch stays for another time
                skipped |= {r['save as'] for r in left}
                break
    left = missing()
    say(f'\nAll batches done; {len(left)} paper(s) still missing' + (f": {', '.join(r['pmid'] for r in left)}" if left else
                                                                     '. Run the spreadsheet command again.'))
    return 0


def _wait_key(timeout: float) -> Optional[str]:
    """A line typed within `timeout` seconds ('' for Enter, 'q'), else None."""
    ready, _, _ = select.select([sys.stdin], [], [], timeout)
    return sys.stdin.readline().strip().lower() if ready else None


if __name__ == '__main__':
    sys.exit(main())
