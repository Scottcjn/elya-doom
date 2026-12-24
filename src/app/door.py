"""The door: others on this computer can give her orders, ask how it is going, and watch. Contract: src/link/DOOR.txt."""
import io
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

PORT = 7899
HOME = ("127.0.0.1", "localhost")


class Door:
    """app needs: tell(text, who) -> number or a reason why not, state() -> dict, picture() -> (size, RGB bytes)."""

    def __init__(self, app, port=PORT):
        self.app, self.log, self.seq, self.cv = app, [], 0, threading.Condition()
        door = self

        class Visitor(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a):
                pass

            def welcome(self):
                """Only this computer: no other site's page, no foreign name that points here."""
                o = self.headers.get("Origin")
                ok = urlsplit("//" + self.headers.get("Host", "")).hostname in HOME and (not o or urlsplit(o).hostname in HOME)
                if not ok:
                    self.answer({"ok": False, "why": "this door only opens from this computer"}, 403)
                return ok

            def answer(self, what, code=200, kind="application/json"):
                b = what if isinstance(what, bytes) else json.dumps(what).encode()
                self.send_response(code)
                self.send_header("Content-Type", kind)
                self.send_header("Content-Length", str(len(b)))
                self.send_header("Cache-Control", "no-store")
                if self.headers.get("Origin"):
                    self.send_header("Access-Control-Allow-Origin", self.headers["Origin"])
                    self.send_header("Access-Control-Allow-Headers", "content-type")
                self.end_headers()
                self.wfile.write(b)

            def do_OPTIONS(self):
                if self.welcome():
                    self.answer(b"", 204)

            def do_POST(self):
                if not self.welcome():
                    return
                n = int(self.headers.get("Content-Length") or 0)
                if self.path != "/order" or n > 4096 or "json" not in self.headers.get("Content-Type", ""):
                    self.close_connection = True
                    return self.answer({"ok": False, "why": "POST /order with a little JSON, please"}, 400)
                try:
                    d = json.loads(self.rfile.read(n))
                    r = door.app.tell(str(d["text"]), str(d.get("who") or "a guest"))
                except (ValueError, KeyError, TypeError):
                    return self.answer({"ok": False, "why": 'expected {"who": ..., "text": ...}'}, 400)
                self.answer({"ok": True, "id": r} if isinstance(r, int) else {"ok": False, "why": r}, 200 if isinstance(r, int) else 409)

            def do_GET(self):
                if not self.welcome():
                    return
                u = urlsplit(self.path)
                q = {k: v[0] for k, v in parse_qs(u.query).items()}
                if u.path == "/state":
                    self.answer({**door.app.state(), "seq": door.seq})
                elif u.path == "/events":
                    since = int(q["since"]) if q.get("since", "").isdigit() else door.seq
                    with door.cv:
                        door.cv.wait_for(lambda: door.seq > since, 25)
                        r = [e for e in door.log if e["seq"] > since]
                    self.answer(r)
                elif u.path == "/view.jpg":
                    self.answer(door.jpeg() or b"", kind="image/jpeg")
                elif u.path == "/view.mjpg":
                    self.film(min(30, max(1, int(q["fps"]) if q.get("fps", "").isdigit() else 15)))
                else:
                    self.answer({"ok": False, "why": "no such thing here"}, 404)

            def film(self, fps):
                self.close_connection = True
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=pic")
                self.end_headers()
                try:
                    while True:
                        t = time.time()
                        b = door.jpeg()
                        if b:
                            self.wfile.write(b"--pic\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n" % len(b) + b + b"\r\n")
                        time.sleep(max(.005, 1 / fps - (time.time() - t)))
                except OSError:
                    pass  # they have left

        class Server(ThreadingHTTPServer):
            daemon_threads, allow_reuse_address = True, True

            def handle_error(self, *a):
                pass

        self.http = Server(("127.0.0.1", port), Visitor)
        threading.Thread(target=self.http.serve_forever, daemon=True).start()

    def event(self, kind, **what):
        with self.cv:
            self.seq += 1
            self.log = self.log[-400:] + [dict(seq=self.seq, t=round(time.time(), 3), kind=kind, **what)]
            self.cv.notify_all()

    def jpeg(self):
        from PIL import Image
        p = self.app.picture()
        if not p:
            return None
        b = io.BytesIO()
        Image.frombytes("RGB", *p).save(b, "JPEG", quality=82)
        return b.getvalue()
