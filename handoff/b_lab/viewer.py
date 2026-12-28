"""Replay the stress tests on the local loopback interface only."""
import os,re,argparse
from http.server import SimpleHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

class Web(SimpleHTTPRequestHandler):
    def do_GET(self):
        if self.translate_path(self.path) is None:
            self.send_error(404)
            return
        super().do_GET()

    def do_HEAD(self):
        self.send_error(405)
    def translate_path(self,url):
        p=urlsplit(url).path
        if p in ('/','/arena.html'):return str(Path(__file__).resolve().with_name("arena.html"))
        pat=r'/arena/([a-z_]+)/(on|off)/(summary\.json|trace\.jsonl|\d{5}\.jpg)'
        match=re.fullmatch(pat,p)
        if not match:return None
        scene,mode,file=match.groups()
        suite='contained' if scene=='water' else 'v3'
        if '_' in scene:
            suite,scene=scene.split('_',1)
            if suite not in ('ready','stress','shade','trial','night','tilt','reverse','flankbase','flanknew','distantbase','distantnew','farref','farzoom','nearref','nearzoom','midref','midzoom','mobile','oblique','align','mirror','rawfar','rawagain','angled','pilot'):return None
        dest=(root/suite/scene/mode/file).resolve()
        if root not in dest.parents or not dest.is_file():return None
        return str(dest)
    def log_message(self,*args):pass

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--port',type=int,default=8903)
    root=Path(os.environ['B_OUT']).resolve().parent/'arena'
    ThreadingHTTPServer(('127.0.0.1',p.parse_args().port),Web).serve_forever()
