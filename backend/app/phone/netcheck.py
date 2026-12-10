"""Can this computer run the phone bridge? Checks the network paths it needs.

Standard library only, so the file can be copied alone to another computer and run with any
Python 3.9+:

    python netcheck.py
    python -m app.phone.netcheck          (from backend/)

It sends no password. The SIP checks send an OPTIONS and an unauthenticated REGISTER: the
provider answers the REGISTER with "401 Unauthorized", and any answer at all proves the path
works. What it cannot check is the call audio (RTP) coming in; that shows only on a real call.
"""

from __future__ import annotations

import socket
import ssl
import sys
import time
import urllib.request
import uuid

SIP_HOST = "sip.verimor.com.tr"
SIP_PORT = 5060
HTTPS_URLS = [
    ("OpenRouter (the models; needed on every turn)", "https://openrouter.ai/api/v1/models"),
    ("Hugging Face (first-time download of the voice models)", "https://huggingface.co/api/models?limit=1"),
    ("PyPI (pip install)", "https://pypi.org/simple/pip/"),
]
TIMEOUT = 4.0

results: list[tuple[str, bool, str]] = []


def report(name: str, ok: bool, detail: str) -> None:
    results.append((name, ok, detail))
    print(f"[{'OK ' if ok else 'FAIL'}] {name}: {detail}", flush=True)


def local_ip_towards(ip: str) -> str:
    probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        probe.connect((ip, SIP_PORT))  # no packet is sent
        return probe.getsockname()[0]
    finally:
        probe.close()


def sip_request(method: str, ip: str, local: tuple[str, int], transport: str) -> bytes:
    user = "netcheck"
    branch = "z9hG4bK" + uuid.uuid4().hex[:16]
    lines = [
        f"{method} sip:{SIP_HOST} SIP/2.0",
        f"Via: SIP/2.0/{transport} {local[0]}:{local[1]};branch={branch};rport",
        "Max-Forwards: 70",
        f"From: <sip:{user}@{SIP_HOST}>;tag={uuid.uuid4().hex[:8]}",
        f"To: <sip:{user}@{SIP_HOST}>",
        f"Call-ID: {uuid.uuid4().hex}@{local[0]}",
        f"CSeq: 1 {method}",
        f"Contact: <sip:{user}@{local[0]}:{local[1]};transport={transport.lower()}>",
        "Expires: 0" if method == "REGISTER" else "Accept: application/sdp",
        "User-Agent: agent-studio-netcheck",
        "Content-Length: 0",
        "", "",
    ]
    return "\r\n".join(lines).encode()


def status_line(data: bytes) -> str:
    return data.split(b"\r\n", 1)[0].decode(errors="replace")


def check_dns() -> str | None:
    try:
        ip = socket.gethostbyname(SIP_HOST)
    except OSError as exc:
        report(f"DNS {SIP_HOST}", False, str(exc))
        return None
    report(f"DNS {SIP_HOST}", True, ip)
    return ip


def check_udp(ip: str) -> None:
    for method in ("OPTIONS", "REGISTER"):
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.settimeout(TIMEOUT)
        try:
            sock.bind((local_ip_towards(ip), 0))
            sock.sendto(sip_request(method, ip, sock.getsockname(), "UDP"), (ip, SIP_PORT))
            started = time.perf_counter()
            data, _ = sock.recvfrom(65535)
            ms = round((time.perf_counter() - started) * 1000)
            report(f"SIP over UDP {SIP_PORT} ({method})", True, f"answered '{status_line(data)}' in {ms} ms")
            return  # one answer is enough
        except socket.timeout:
            report(f"SIP over UDP {SIP_PORT} ({method})", False, f"no answer in {TIMEOUT:.0f} s")
        except OSError as exc:
            report(f"SIP over UDP {SIP_PORT} ({method})", False, str(exc))
        finally:
            sock.close()


def check_tcp(ip: str) -> None:
    try:
        sock = socket.create_connection((ip, SIP_PORT), timeout=TIMEOUT)
    except OSError as exc:
        report(f"SIP over TCP {SIP_PORT}", False, f"cannot connect: {exc}")
        return
    try:
        sock.settimeout(TIMEOUT)
        sock.sendall(sip_request("REGISTER", ip, sock.getsockname(), "TCP"))
        data = sock.recv(65535)
        report(f"SIP over TCP {SIP_PORT}", True, f"answered '{status_line(data)}'" if data else "connected, no answer")
    except socket.timeout:
        report(f"SIP over TCP {SIP_PORT}", True, "connected, but no SIP answer (the provider may not speak TCP)")
    except OSError as exc:
        report(f"SIP over TCP {SIP_PORT}", False, str(exc))
    finally:
        sock.close()


def check_https() -> None:
    proxies = urllib.request.getproxies()
    if proxies.get("https"):
        print(f"       (using the system proxy {proxies['https']})")
    for name, url in HTTPS_URLS:
        started = time.perf_counter()
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "agent-studio-netcheck"})
            with urllib.request.urlopen(req, timeout=TIMEOUT * 2) as resp:
                ms = round((time.perf_counter() - started) * 1000)
                report(name, True, f"HTTP {resp.status} in {ms} ms")
        except urllib.error.HTTPError as exc:  # the site answered; the path works
            report(name, True, f"HTTP {exc.code} (reachable)")
        except ssl.SSLError as exc:
            report(name, False, f"TLS error (a company proxy that inspects HTTPS?): {exc}")
        except Exception as exc:
            report(name, False, str(getattr(exc, "reason", exc)))


def main() -> int:
    print(f"Python {sys.version.split()[0]} on {socket.gethostname()}\n")
    ip = check_dns()
    if ip:
        check_udp(ip)
        check_tcp(ip)
    check_https()

    by = {name.split(" (")[0]: ok for name, ok, _ in results}
    udp_ok = any(ok for name, ok, _ in results if name.startswith("SIP over UDP"))
    tcp_ok = any(ok and "answered" in d for name, ok, d in results if name.startswith("SIP over TCP"))
    print("\nVerdict")
    if udp_ok:
        print("- Phone: the line can register here. Incoming audio shows only on a real call.")
    elif tcp_ok:
        print("- Phone: UDP is blocked but TCP works. The bridge speaks UDP only today; TCP would need adding.")
    else:
        print("- Phone: SIP cannot reach Verimor from this network; the number will not ring here.")
    print("- Agent replies: " + ("OK" if by.get("OpenRouter") else "BLOCKED; the call would connect but the agent cannot answer."))
    print("- Voice model download: " + ("OK" if by.get("Hugging Face") else "blocked; copy the downloaded models from another computer."))
    return 0 if udp_ok and by.get("OpenRouter") else 1


if __name__ == "__main__":
    sys.exit(main())
