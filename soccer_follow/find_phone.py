#!/usr/bin/env python3
"""Find WildBridge on this subnet when UDP discovery comes up empty.

Discovery uses a broadcast to 255.255.255.255:30000. Plenty of home routers
drop client-to-client broadcast, and plenty of phones put it to sleep, so a
silent discovery says nothing about whether the phone is reachable. This
walks the subnet and asks every address directly.

    python3 find_phone.py                # scan this Mac's /24
    python3 find_phone.py --net 192.168.0
    python3 find_phone.py --write        # also update config.BRIDGE["host"]

It looks for GET /config answering on port 8080 -- WildBridge's own endpoint,
so a hit is the phone and not some other device with a web server.
"""
import argparse, json, re, os, socket, sys, urllib.request
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import config


def lan_ip():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 80))
        return s.getsockname()[0]
    except Exception:
        return None
    finally:
        s.close()


def http_get(ip, port, path, timeout=2.0):
    try:
        req = urllib.request.Request(f"http://{ip}:{port}{path}",
                                     headers={"Connection": "close"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.read().decode("utf-8", "replace")
    except Exception as e:
        return "!" + type(e).__name__


def probe(ip, port, timeout):
    """Return (ip, verdict, detail) or None if nothing is listening.

    Two fingerprints, because /config alone is not enough: WildBridge answers
    ANY other GET with a fixed sentence about POSTing commands, so even a
    version whose /config misbehaves is still identifiable. And the body is
    always reported -- an earlier version threw it away and printed 'not
    WildBridge' for two devices without ever saying what they actually said,
    which is not a finding, it is a shrug.
    """
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.settimeout(timeout)
    try:
        if s.connect_ex((ip, port)) != 0:
            return None
    finally:
        s.close()

    body = http_get(ip, port, "/config")
    if body.startswith("!"):                 # retry once: the bridge's HTTP
        body = http_get(ip, port, "/config") # server is single-threaded
    try:
        cfg = json.loads(body)
        if isinstance(cfg, dict) and "droneName" in cfg:
            return ip, "wildbridge", cfg
    except Exception:
        pass

    root = http_get(ip, port, "/")
    if "Telemetry available on port" in root or "Use POST for commands" in root:
        return ip, "wildbridge-ish", {"root": root[:120], "config": body[:120]}

    return ip, "other", {"config": body[:100], "root": root[:100]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--net", default=None, help="first three octets, e.g. 192.168.0")
    ap.add_argument("--port", type=int, default=config.BRIDGE["cmd_port"])
    ap.add_argument("--timeout", type=float, default=0.35)
    ap.add_argument("--write", action="store_true",
                    help="write the address found into config.py")
    a = ap.parse_args()

    me = lan_ip()
    net = a.net or (".".join(me.split(".")[:3]) if me else None)
    if not net:
        raise SystemExit("could not work out this machine's subnet; pass --net")
    print(f"this Mac is {me}")
    print(f"scanning {net}.1-254 for something answering on :{a.port} ...\n")

    hits, opens = [], []
    with ThreadPoolExecutor(max_workers=64) as ex:
        for res in ex.map(lambda h: probe(f"{net}.{h}", a.port, a.timeout),
                          range(1, 255)):
            if res is None:
                continue
            ip, verdict, detail = res
            if verdict == "wildbridge":
                hits.append((ip, detail))
                print(f"  FOUND  {ip}   {json.dumps(detail)}")
            elif verdict == "wildbridge-ish":
                hits.append((ip, detail))
                print(f"  LIKELY {ip}   answers like WildBridge but /config did "
                      f"not parse:\n         root:   {detail['root']!r}\n"
                      f"         config: {detail['config']!r}")
            else:
                opens.append(ip)
                print(f"  other  {ip}   config: {detail['config']!r}")
                print(f"                root:   {detail['root']!r}")

    if not hits:
        print("\nNothing on this subnet is running WildBridge.")
        print("  * is the phone on THIS network? Settings > About phone > Status > IP")
        print(f"    it must start with {net}.")
        print("  * is WildBridge actually on screen -- not just installed?")
        print("  * if the phone's IP is on a different subnet, pass --net <its first three octets>")
        if opens:
            print(f"  ({len(opens)} device(s) answered on {a.port} but are not the bridge)")
        return 1

    ip, cfg = hits[0]
    print(f"\nWildBridge is at {ip}  (droneName={cfg.get('droneName', '?')})")
    if a.write:
        p = os.path.join(HERE, "config.py")
        s = open(p).read()
        s2 = re.sub(r'(host\s*=\s*)"[^"]*"', r'\1"%s"' % ip, s, count=1)
        if s2 != s:
            open(p, "w").write(s2)
            print(f"wrote host = \"{ip}\" into config.py")
        else:
            print("could not find the host line in config.py; set it by hand")
    else:
        print("next:")
        print(f"    ./run.sh check_link.py --host {ip}")
        print("  (or re-run this with --write to put it in config.py)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
