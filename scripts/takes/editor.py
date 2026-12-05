"""Offline tab editor for home-recording takes (see gtp.takes), served on localhost.

Opens the take list; each take shows the predicted tab over its waveform for correction, and
saves the corrected tab to the take's edited.json. No network access beyond localhost.

Usage:
  uv run scripts/takes/editor.py             # then open http://127.0.0.1:8765
  uv run scripts/takes/editor.py port=8800 takes_dir=/path/to/takes

API (JSON):
  GET  /api/takes                  take summaries
  GET  /api/takes/<id>             {prediction, edited (null until saved), meta, meta_fields, max_fret}
  GET  /api/takes/<id>/audio.wav
  GET  /api/takes/<id>/tab.pdf     the saved tab drawn with its techniques; ?start=&end= in seconds
  PUT  /api/takes/<id>/edited      {notes, status, base_updated} -> saved edited.json
  PUT  /api/takes/<id>/meta        {field: value} -> saved meta.json
  POST /api/takes/<id>/techniques  {notes} -> {techniques: {note id: [marks]}}, the technique tagger on these notes
"""

import glob
import io
import json
import re
import threading
from functools import partial
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import hydra
import soundfile as sf

from gtp import REPO_ROOT, tab_pdf, takes
from gtp.stage2.tokenizer import MAX_FRET

STATIC = Path(__file__).parent / 'static'
CONTENT_TYPES = {'.html': 'text/html', '.js': 'text/javascript', '.css': 'text/css'}
TAKE_ROUTE = re.compile(r'^/api/takes/(?P<id>[^/]+)(?P<rest>/[a-z.]+)?$')


def summary(root, take_id):
    take = takes.load(root / take_id)
    prediction, edited, meta = take['prediction'], take['edited'], take['meta']
    counts = takes.counts(takes.compare(prediction, edited)) if edited else None
    return {
        'id': take_id,
        'created': prediction['created'],
        'guitar': meta.get('guitar', ''),
        'input': meta.get('mic') or meta.get('input_device', ''),
        'status': edited['status'] if edited else None,
        'updated': edited['updated'] if edited else None,
        'pred_notes': len(prediction['notes']),
        'edited_notes': len(edited['notes']) if edited else None,
        'changed': counts['changed'] if counts else 0,
    }


class Techniques:
    """The technique tagger, loaded at the first request so that the editor starts at once."""

    def __init__(self, runs, prior):
        self.runs, self.prior = runs, prior
        self.lock = threading.Lock()
        self.tagger = None

    def marks(self, d, notes):
        from gtp.stage1.tagger import TechniqueTagger

        with self.lock:
            if self.tagger is None:
                runs = sorted(glob.glob(str(REPO_ROOT / self.runs)))
                if not runs:
                    raise FileNotFoundError(f'no technique classifier runs match {self.runs}')
                self.tagger = TechniqueTagger(runs, self.prior)
            audio, sr = sf.read(d / 'audio.wav', dtype='float32', always_2d=True)
            keys = ('start', 'end', 'pitch', 'string', 'fret')
            marks = self.tagger.tab_marks(audio.mean(axis=1), sr, [{k: n[k] for k in keys} for n in notes])
        return {n['id']: m for n, m in zip(notes, marks, strict=True)}


class Handler(BaseHTTPRequestHandler):
    def __init__(self, *args, root, techniques, **kwargs):
        self.root, self.techniques = root, techniques
        super().__init__(*args, **kwargs)

    def send(self, body, content_type, status=HTTPStatus.OK):
        self.send_response(status)
        self.send_header('Content-Type', content_type)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(body)

    def send_json(self, obj, status=HTTPStatus.OK):
        self.send(json.dumps(obj).encode(), 'application/json', status)

    def error(self, status, message):
        self.send_json({'error': message}, status)

    def take(self, take_id):
        d = takes.take_dir(self.root, take_id)
        if not (d / 'prediction.json').exists():
            raise FileNotFoundError(take_id)
        return d

    def handle_errors(self, route):
        try:
            route()
        except FileNotFoundError as e:
            self.error(HTTPStatus.NOT_FOUND, f'not found: {e}')
        except takes.Conflict as e:
            self.error(HTTPStatus.CONFLICT, str(e))
        except (ValueError, KeyError, TypeError) as e:
            self.error(HTTPStatus.BAD_REQUEST, str(e))

    def do_GET(self):
        self.handle_errors(self.get)

    def do_PUT(self):
        self.handle_errors(self.put)

    def do_POST(self):
        self.handle_errors(self.post)

    def get(self):
        url = urlparse(self.path)
        path = url.path
        if path == '/api/takes':
            return self.send_json([summary(self.root, t) for t in takes.take_ids(self.root)])
        if m := TAKE_ROUTE.match(path):
            d = self.take(m['id'])
            if m['rest'] is None:
                return self.send_json({**takes.load(d), 'meta_fields': takes.META_FIELDS, 'max_fret': MAX_FRET})
            if m['rest'] == '/audio.wav':
                return self.send((d / 'audio.wav').read_bytes(), 'audio/wav')
            if m['rest'] == '/tab.pdf':
                span = {k: float(v[0]) for k, v in parse_qs(url.query).items() if k in ('start', 'end')}
                pdf = io.BytesIO()
                tab_pdf.write_take(d, pdf, **span)
                return self.send(pdf.getvalue(), 'application/pdf')
            raise FileNotFoundError(path)
        name = 'index.html' if path == '/' else path.lstrip('/')
        static = STATIC / name
        if '/' in name or not static.is_file():
            raise FileNotFoundError(path)
        self.send(static.read_bytes(), CONTENT_TYPES.get(static.suffix, 'application/octet-stream'))

    def body(self):
        m = TAKE_ROUTE.match(urlparse(self.path).path)
        if not m:
            raise FileNotFoundError(self.path)
        return m, self.take(m['id']), json.loads(self.rfile.read(int(self.headers['Content-Length'])))

    def post(self):
        m, d, body = self.body()
        if m['rest'] != '/techniques':
            raise FileNotFoundError(self.path)
        takes.validate_notes(body['notes'], takes.load(d)['prediction']['tuning'])
        self.send_json({'techniques': self.techniques.marks(d, body['notes'])})

    def put(self):
        m, d, body = self.body()
        if m['rest'] == '/edited':
            return self.send_json(takes.save_edited(d, body['notes'], body['status'], body.get('base_updated')))
        if m['rest'] == '/meta':
            return self.send_json(takes.save_meta(d, body))
        raise FileNotFoundError(self.path)


@hydra.main(version_base='1.3', config_path=str(REPO_ROOT / 'conf' / 'takes'), config_name='editor')
def main(cfg):
    root = REPO_ROOT / cfg.takes_dir
    techniques = Techniques(cfg.technique_runs, cfg.technique_prior)
    server = ThreadingHTTPServer((cfg.host, cfg.port), partial(Handler, root=root, techniques=techniques))
    print(f'{len(takes.take_ids(root))} takes in {root}')
    print(f'Editor: http://{cfg.host}:{cfg.port}/  (Ctrl+C to stop)', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == '__main__':
    main()
