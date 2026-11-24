"""Container network boundary and fixed loopback adapter; no model calls of its own."""
from __future__ import annotations
import http.client
import ipaddress
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

_ALLOWED = {('GET', '/props'), ('POST', '/apply-template'), ('POST', '/tokenize'),
            ('POST', '/v1/chat/completions/input_tokens'), ('POST', '/v1/chat/completions')}
_MAX_BODY = 16 * 1024 * 1024

def network_values(env):
    values = []
    for key, version in [('DSH_MODEL_IPV4', 4), ('DSH_MODEL_IPV6', 6)]:
        raw = env.get(key, '')
        if raw:
            if version == 6:
                raise ValueError('IPv6 upstream unsupported; IPv6 egress is denied')
            if '%' in raw:
                raise ValueError('scoped IP forbidden')
            ip = ipaddress.ip_address(raw)
            if ip.version != version or ip.is_loopback or ip.is_multicast or ip.is_unspecified:
                raise ValueError('invalid model IP')
            raw = str(ip)
        values.append(raw)
    port = env.get('DSH_MODEL_PORT', '')
    if not any(values) or not port.isascii() or not port.isdecimal() or not 1 <= int(port) <= 65535:
        raise ValueError('literal model address and TCP port required')
    return values[0], values[1], int(port)

def make_proxy(address, port, listen_port=18081):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = 'HTTP/1.1'
        def log_message(self, *args):
            pass
        def do_GET(self):
            self._forward()
        def do_POST(self):
            self._forward()
        def _forward(self):
            if (self.command, self.path) not in _ALLOWED or self.headers.get('Transfer-Encoding'):
                self.send_error(403); return
            try:
                raw_length = self.headers.get('Content-Length', '0')
                if not raw_length.isascii() or not raw_length.isdecimal():
                    raise ValueError('invalid length')
                length = int(raw_length)
                if length > _MAX_BODY:
                    raise ValueError('body too large')
                body = self.rfile.read(length)
                if len(body) != length:
                    raise ValueError('short body')
                conn = http.client.HTTPConnection(address, port, timeout=300)
                headers = {'Content-Type': self.headers.get('Content-Type', 'application/json'),
                           'Host': self.headers.get('Host', '127.0.0.1:18081')}
                conn.request(self.command, self.path, body=body, headers=headers)
                response = conn.getresponse()
                if 300 <= response.status < 400:
                    raise ValueError('upstream redirect forbidden')
                data = response.read(_MAX_BODY + 1)
                if len(data) > _MAX_BODY:
                    raise ValueError('response too large')
                self.send_response(response.status)
                self.send_header('Content-Type', response.getheader('Content-Type', 'application/json'))
                self.send_header('Content-Length', str(len(data)))
                self.end_headers(); self.wfile.write(data)
                conn.close()
            except (ValueError, OSError, http.client.HTTPException):
                self.send_error(502)
    return ThreadingHTTPServer(('127.0.0.1', listen_port), Handler)

def verify_unprivileged(status_path='/proc/self/status'):
    if os.geteuid() != 65532:
        raise RuntimeError('business process must run as UID 65532')
    rows = dict(line.split(':', 1) for line in open(status_path, encoding='ascii') if ':' in line)
    for field in ('CapInh', 'CapPrm', 'CapEff', 'CapBnd', 'CapAmb'):
        if int(rows[field].strip(), 16) != 0:
            raise RuntimeError('capability set is not empty: ' + field)
    if rows['NoNewPrivs'].strip() != '1':
        raise RuntimeError('no_new_privs is required')

def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] not in ('validate-network', 'run'):
        raise ValueError('expected validate-network or run')
    v4, v6, port = network_values(os.environ)
    if argv[0] == 'validate-network':
        print("VALID_IPV4='%s'\nVALID_IPV6='%s'\nVALID_PORT='%d'" % (v4, v6, port))
        return 0
    verify_unprivileged()
    for key in ('HTTP_PROXY', 'HTTPS_PROXY', 'ALL_PROXY', 'http_proxy', 'https_proxy', 'all_proxy'):
        os.environ.pop(key, None)
    proxy = make_proxy(v4 or v6, port)
    thread = threading.Thread(target=proxy.serve_forever, daemon=True)
    thread.start()
    try:
        from trainer_harness.integration import u3_v2
        return u3_v2.main(argv[1:])
    finally:
        proxy.shutdown(); proxy.server_close(); thread.join()

if __name__ == '__main__':
    raise SystemExit(main())
