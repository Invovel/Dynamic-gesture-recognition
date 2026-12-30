"""Local-only V7 monitor. No recording, remote assets or system inputs."""
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import secrets
import socket
import threading
import time
import sys
import webbrowser

import torch
from torch.nn import functional as F
import numpy as np
from pc import v6_marker, v6_train, v7_train
from pc.v6_reference import OUT, POSES
from pc.palm_v7 import Capture, Review, motion, thumbnail, combine, stop_packet
from pc.palm_trigger import pack

DEST = v7_train.DEST


def network(factory,path):
    net = factory()
    net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
    return net.eval()


def top(s):
    return [[POSES[i],round(float(s[i]),3)] for i in np.argsort(-s)[:3]]


class Live:
    def __init__(self):
        torch.set_num_threads(2)
        self.basic = network(v6_marker.model,OUT/'marker_0.pt')
        self.enhanced = network(v6_marker.model,OUT/'enhanced_0.pt')
        self.vision = network(v6_train.model,OUT/'vision_0.pt')
        self.aux = network(v7_train.model,DEST/'gate_0.pt')
        self.bank = json.loads((DEST/'stack_bank.json').read_text())
        self.reset()

    def reset(self):
        self.capture = Capture()
        self.review = Review(self.bank)
        self.prev = None
        self.i = 0

    @torch.inference_mode()
    def step(self,gray,ms,inspect=True,offline=False):
        start = time.perf_counter()
        elapsed = lambda: (time.perf_counter()-start)*1000
        i = self.i
        self.i += 1
        g = self.capture
        gap = g.time>=0 and ms-g.time>=120
        gray = np.ascontiguousarray(gray)
        x = torch.from_numpy(gray[None].copy())
        prev = v7_train.preview(x)
        basic = self.basic(prev).softmax(1)[0].numpy()
        enhanced = self.enhanced(prev).softmax(1)[0].numpy()
        op = float(.6*enhanced[1]+.4*basic[1])
        cl = float(basic[2])
        thumb = thumbnail(gray)
        delta = motion(self.prev,thumb)
        self.prev = thumb
        mode = g.push(i,ms,op,cl,delta)
        res = dict(i=i,op=op,cl=cl,motion=round(delta,2),mode=mode,armed=g.armed,locked=g.locked,
                   rise=min(3,g.rise),low=g.low if g.armed else 0,
                   wait=ms-g.start_ms if g.low else 0,slow=g.low>=6 and g.slow,
                   clock=ms, gap=gap)
        if mode in ('stop','cancel'):
            self.review.push(stop_packet(i,ms),ms)
            res['why'] = ('cancel' if mode=='cancel' else 'gap' if gap else
                          'still' if g.peak<.5 else 'rebound')
        if inspect or mode in ('wake','verify'):
            z = x[:,None].float()/255.
            bg = F.avg_pool2d(z,7,1,3,count_include_pad=False)
            data = torch.cat([(z-.5)*2,((z-bg)*5).clamp(-1,1)],1)
            raw = self.vision(data)[0]
            xy = (raw[:28].view(14,2)/4+.5).numpy()
            s = raw[28:].softmax(0).numpy()
            res.update(points=xy.round(4).tolist(),top=top(s))
            if mode in ('wake','verify'):
                if mode=='verify' and sum(s[5:7])>=.5:
                    aux = self.aux(prev).softmax(1)[0].numpy()
                    res['aux'] = top(aux)
                    s = combine(s,aux)
                p = pack(i,ms,xy,s,op,0,1 if mode=='wake' else 2)
                ans = self.review.push(p,ms if offline else ms+round(elapsed()))
                res.update(decision=self.review.trace,why=self.review.trace['reason'],
                           proposal=top(s),answer=ans)
        res['cost'] = round(elapsed(),2)
        return res


def serve(compare=False):
    app = Live()
    reference = None
    if compare:
        from pc.palm_reference import Reference
        reference = Reference()
        reference.check(np.zeros((360,640,3),np.uint8),0)
    for _ in range(3):
        app.step(np.zeros((72,88),np.uint8),app.i*33)
    app.reset()
    token = secrets.token_urlsafe(24)
    html = (Path(__file__).with_name('live_v7.html').read_text(encoding='utf-8-sig')
            .replace('__TOKEN__',token).replace('__COMPARE__','yes' if compare else 'no').encode())
    mutex = threading.Lock()
    state = dict(status='ready',last=time.monotonic(),frames=0)
    class Handler(BaseHTTPRequestHandler):
        protocol_version = 'HTTP/1.1'
        def setup(self):
            super().setup()
            self.connection.setsockopt(socket.IPPROTO_TCP,socket.TCP_NODELAY,1)
            self.connection.settimeout(10)

        def log_message(self,*args):
            pass

        def reply(self,data,mime='application/json'):
            self.send_response(200)
            self.send_header('Content-Type',mime+'; charset=utf-8')
            self.send_header('Cache-Control','no-store')
            self.send_header('Content-Length',str(len(data)))
            self.send_header('Referrer-Policy','no-referrer')
            self.send_header('X-Frame-Options','DENY')
            self.send_header('Permissions-Policy','camera=(self), microphone=()')
            self.send_header('Content-Security-Policy',"default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'; media-src 'self' blob:")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.headers.get('Host')!=host:
                return self.send_error(403)
            if self.path=='/':
                self.reply(html,'text/html')
            elif self.path=='/status':
                self.reply(json.dumps(dict(status=state['status'],frames=state['frames'],
                                           idle=round(time.monotonic()-state['last'],1))).encode())
            else:
                self.send_error(404)

        def do_POST(self):
            if (self.headers.get('Host')!=host or self.headers.get('Origin')!=url or
                self.headers.get('X-Session')!=token):
                return self.send_error(403)
            with mutex:
                state['last'] = time.monotonic()
                if self.path in ('/start','/stop','/denied','/error','/opening','/hidden'):
                    state.update(status=self.path[1:],frames=0)
                    app.reset()
                    if reference:
                        reference.turn.clear()
                    return self.reply(b'{}')
                size = 6336+(640*360*4 if reference else 0)
                if self.path!='/frame' or self.headers.get('Content-Length')!=str(size):
                    return self.send_error(400)
                ms = self.headers.get('X-Stamp','')
                if not ms.isdigit() or int(ms)>4294967295:
                    return self.send_error(400)
                buf = self.rfile.read(size)
                if len(buf)!=size:
                    return self.send_error(400)
                result = app.step(np.frombuffer(buf,np.uint8,count=6336).reshape(72,88),int(ms),
                                  self.headers.get('X-Inspect')=='1')
                if reference:
                    rgb = np.frombuffer(buf,np.uint8,offset=6336).reshape(360,640,4)[:,:,:3]
                    result['ref'] = reference.check(rgb,int(ms),result.get('points'))
                state.update(status='live',frames=app.i)
            self.reply(json.dumps(result,allow_nan=False).encode())

    server = ThreadingHTTPServer(('127.0.0.1',0),Handler)
    server.daemon_threads = True
    host = '127.0.0.1:'+str(server.server_port)
    url = 'http://'+host
    print(url+'/',flush=True)
    server.timeout = 1
    if '--no-open' not in sys.argv:
        webbrowser.open(url+'/')
    try:
        while time.monotonic()-state['last']<1800:
            server.handle_request()
    finally:
        server.server_close()
        if reference:
            reference.close()


if __name__=='__main__':
    serve('--compare' in sys.argv)
