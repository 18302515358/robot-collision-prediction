"""Local newline-delimited JSON RF service. Run in original PyCharm environment.
Protocol: {"op":"info"|"ping"|"predict","id":integer,...}
Predict additionally requires "features" and "values" (N x 18).
One UTF-8 JSON response per line. No remote binding, no training.
"""
import argparse
import importlib
import json
import socketserver
import time
from pathlib import Path

MAX_LINE = 8 * 1024 * 1024
MAX_ROWS = 10000

def make_server(port=50505, model_dir=None, allow_quick=False):
    bridge = importlib.import_module("05_predict_collision")
    info = bridge.get_model_info(model_dir, allow_quick)
    class Handler(socketserver.StreamRequestHandler):
        def handle(self):
            self.connection.settimeout(120)
            while True:
                try:
                    line = self.rfile.readline(MAX_LINE + 1)
                    if not line:
                        return
                    if len(line) > MAX_LINE or not line.endswith(b"\n"):
                        return
                    start = time.perf_counter()
                    request_id = None
                    try:
                        req = json.loads(line.decode("utf-8"))
                        request_id = req["id"]
                        if type(request_id) is not int:
                            raise ValueError("id must be an integer")
                        op = req["op"]
                        if op == "ping":
                            result = {"ok": True, "pong": True}
                        elif op == "info":
                            result = {"ok": True, **bridge.get_model_info(model_dir, allow_quick)}
                        elif op == "predict":
                            values = req["values"]
                            if not isinstance(values, list) or not 1 <= len(values) <= MAX_ROWS:
                                raise ValueError("Expected 1..10000 rows")
                            # A MATLAB 1x18 row serializes as a flat array.
                            if not isinstance(values[0], list):
                                values = [values]
                            result = {"ok": True, **bridge.predict_batch(
                                values, req["features"], model_dir, allow_quick=allow_quick)}
                        else:
                            raise ValueError("Unknown op")
                    except Exception as exc:
                        result = {"ok": False, "error": str(exc), "error_type": type(exc).__name__}
                    result["id"] = request_id
                    result["server_ms"] = (time.perf_counter()-start)*1000
                    self.wfile.write((json.dumps(result, allow_nan=False)+"\n").encode("utf-8"))
                    self.wfile.flush()
                except (OSError, TimeoutError):
                    return
    class Server(socketserver.ThreadingTCPServer):
        allow_reuse_address = True
        daemon_threads = True
    srv = Server(("127.0.0.1", port), Handler)
    return srv, info

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--port", type=int, default=50505)
    p.add_argument("--model-dir", type=Path)
    args = p.parse_args()
    srv, info = make_server(args.port,args.model_dir)
    print(json.dumps(info,indent=2),flush=True)
    print(f"RF server READY at 127.0.0.1:{args.port}",flush=True)
    print("Keep this Run session open during MATLAB experiments.",flush=True)
    try:
        with srv:
            srv.serve_forever()
    except KeyboardInterrupt:
        print("Server stopped.")
if __name__ == "__main__":
    main()
