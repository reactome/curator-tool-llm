"""The PDF of a Wiley article (DOI 10.1002/..., 10.1111/..., 10.1046/..., FASEB J 10.1096/...) through Wiley's
text-and-data-mining API.

Needs WILEY_TDM_TOKEN: a personal token from Wiley Online Library (sign in, "Text and Data Mining", accept the license).
Wiley gives an article only to a subscriber, by the network the request comes from (the institution's, or its VPN);
otherwise it refuses. Wiley limits the rate (a few requests a second, and a cap per 10 minutes), so callers pause
between requests.
"""
import os
import urllib.parse

API = 'https://api.wiley.com/onlinelibrary/tdm/v1/articles/'
PREFIXES = ('10.1002/', '10.1111/', '10.1046/', '10.1096/')      # 10.1096: FASEB J, published by Wiley since 2020
PAUSE = 2.0                      # seconds between requests: well under Wiley's limits


def is_wiley(doi: str) -> bool:
    return (doi or '').lower().startswith(PREFIXES)


def configured() -> bool:
    return bool(os.getenv('WILEY_TDM_TOKEN'))


def fetch_pdf(doi: str, http=None) -> tuple:
    """(PDF bytes or None, why not)."""
    import requests
    http = http or requests
    token = os.getenv('WILEY_TDM_TOKEN')
    if not token:
        return None, 'no WILEY_TDM_TOKEN'
    try:
        r = http.get(API + urllib.parse.quote(doi, safe=''), headers={'Wiley-TDM-Client-Token': token}, timeout=120)
    except Exception as e:
        return None, f'Wiley API: {type(e).__name__}'
    status = getattr(r, 'status_code', 200)
    body = r.content if status == 200 else b''
    if not body.startswith(b'%PDF'):
        return None, (f'Wiley API: HTTP {status}' if status != 200 else 'Wiley API: not a PDF')
    return body, ''
