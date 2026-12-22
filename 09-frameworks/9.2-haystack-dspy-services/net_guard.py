"""New in 9.2: the network guard shows where a program wants to open connections.

A proxy is a go-between: programs that respect the variables HTTPS_PROXY and HTTP_PROXY
open their connections to the outside through it. The network guard writes every wish into
the log and refuses it with 403 ("forbidden"). What ignores the variables, it does not see.

Start:  python net_guard.py --log measurements/net.log [--masked]
Then in the other terminal: HTTPS_PROXY=http://127.0.0.1:8899
HTTP_PROXY=http://127.0.0.1:8899 NO_PROXY=localhost,127.0.0.1 python <script>
"""
import argparse
import json
import socketserver
import threading
import time
from pathlib import Path
from urllib.parse import urlsplit

PORT = 8899  # not 8000, another service often uses that one


def target(line):
    """Where does the request want to go? HTTPS: "CONNECT host:443 …",
    HTTP: "GET http://host/…"."""
    parts = line.split()
    if len(parts) < 2:
        return "?"
    if parts[0].upper() == "CONNECT":
        return parts[1]
    try:
        url = urlsplit(parts[1])
        port = url.port or (443 if url.scheme == "https" else 80)
    except ValueError:  # for example "http://[x/" or a port that does not exist
        return "?"
    return f"{url.hostname}:{port}" if url.hostname else "?"


def mask(address):
    """Leave out the name, keep the port: for recordings without company names."""
    _, _, port = address.rpartition(":")
    return f"masked:{port}"


class Handler(socketserver.StreamRequestHandler):
    def handle(self):
        try:
            line = self.rfile.readline(65536).decode("latin-1").strip()
            address = target(line)
            entry = {"time": time.strftime("%H:%M:%S"),
                     "method": line.split()[0] if line else "",
                     "target": mask(address) if self.server.masked else address}
            log = self.server.log
            with self.server.lock, log.open("a", encoding="utf-8") as file:
                file.write(json.dumps(entry, ensure_ascii=False) + "\n")
            print(f"{entry['time']}  {entry['method']:8} {entry['target']}  refused",
                  flush=True)
        finally:  # always refused, even if something above goes wrong
            self.wfile.write(b"HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\n"
                             b"Connection: close\r\n\r\n")


class Server(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True


def start(port, log, masked=False):
    """Binds to 127.0.0.1 and returns the server; serve_forever starts it."""
    server = Server(("127.0.0.1", port), Handler)
    server.log = Path(log)
    server.log.parent.mkdir(parents=True, exist_ok=True)
    server.log.touch()  # empty means "no connection", missing means "wrong path"
    server.masked = masked
    server.lock = threading.Lock()  # several requests at the same time, one file
    return server


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--port", type=int, default=PORT)
    parser.add_argument("--log", default="measurements/net.log")
    parser.add_argument("--masked", action="store_true",
                        help="leave out the names of targets")
    args = parser.parse_args()
    server = start(args.port, args.log, args.masked)
    print(f"Network guard on 127.0.0.1:{args.port}, log {args.log}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
