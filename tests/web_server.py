"""Static file server for web/ plus POST /report/<name> (test pages post their results there).
  python tests/web_server.py PORT REPORT_DIR
"""
import functools, http.server, os, sys

PORT, REPORTS = int(sys.argv[1]), sys.argv[2]
WEB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "web")


class H(http.server.SimpleHTTPRequestHandler):
    def do_POST(self):
        if self.path.startswith("/report/"):
            body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            with open(os.path.join(REPORTS, os.path.basename(self.path) + ".json"), "wb") as f:
                f.write(body)
            self.send_response(204); self.end_headers()
        else:
            self.send_response(404); self.end_headers()

    def log_message(self, *a):
        pass

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()


http.server.ThreadingHTTPServer(("127.0.0.1", PORT), functools.partial(H, directory=WEB)).serve_forever()
