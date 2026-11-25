"""Check the team's PyTRIO credentials outside the evaluation container."""

import argparse
import json
import os
import sys
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, Request, build_opener


BASE_URL = 'https://pytrio.com/api/openai/v1'
MODEL = 'Qwen/Qwen3.8-27B'


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def request_json(opener, route, key, payload=None):
    headers = {'Authorization': f'Bearer {key}', 'Accept': 'application/json'}
    body = None
    if payload is not None:
        headers['Content-Type'] = 'application/json'
        body = json.dumps(payload).encode('utf-8')
    request = Request(f'{BASE_URL}/{route}', data=body, headers=headers)
    with opener.open(request, timeout=45) as response:
        return json.load(response)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--generate', action='store_true', help='Also send one billable short chat request.')
    options = parser.parse_args()
    key = os.environ.get('PYTRIO_API_KEY', '').strip()
    if not key:
        print('PYTRIO_API_KEY is unset. Set it in the current shell session.', file=sys.stderr)
        return 2

    opener = build_opener(NoRedirect())
    try:
        listing = request_json(opener, 'models', key)
        if not any(model.get('id') == MODEL for model in listing['data']):
            print(f'Model not available to this account: {MODEL}', file=sys.stderr)
            return 1
        print(f'Model available: {MODEL}')
        if options.generate:
            reply = request_json(opener, 'chat/completions', key, {
                'model': MODEL,
                'messages': [{'role': 'user', 'content': 'Reply with OK.'}],
                'max_tokens': 16,
                'temperature': 0,
                'stream': False,
            })
            if not any(choice['message'].get('content') for choice in reply['choices']):
                print('Chat response had no completion text.', file=sys.stderr)
                return 1
            print('Chat completion received.')
    except HTTPError as error:
        print(f'PyTRIO preflight failed with HTTP {error.code}.', file=sys.stderr)
        return 1
    except (URLError, TimeoutError, ValueError, TypeError, KeyError, AttributeError):
        print('PyTRIO preflight could not read a valid API response.', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
