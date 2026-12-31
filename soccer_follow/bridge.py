"""Thin client for the WildBridge app running on the phone.

HTTP on :8080 for commands, TCP on :8081 for telemetry.
Everything here fails soft - a dead bridge must never raise into the
control loop, it must just report not-connected so the loop sends zeros.
"""
import json, socket, threading, time
import urllib.request
import config

DISCOVERY_PORT = 30000
DISCOVERY_MSG = b"DISCOVER_WILDBRIDGE"
DISCOVERY_PREFIX = "WILDBRIDGE_HERE:"


def discover(timeout=5.0):
    """Ask the network where the phone is. Returns an IP, or None.

    WildBridge answers a UDP broadcast, so you don't have to go digging in
    Android settings for the phone's address every time it changes.
    """
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
    s.settimeout(timeout)
    try:
        s.sendto(DISCOVERY_MSG, ("<broadcast>", DISCOVERY_PORT))
        t0 = time.time()
        while time.time() - t0 < timeout:
            try:
                data, _addr = s.recvfrom(1024)
            except socket.timeout:
                break
            msg = data.decode("utf-8", "replace")
            if msg.startswith(DISCOVERY_PREFIX):
                return msg.split(":")[1].strip()
    except Exception:
        pass
    finally:
        s.close()
    return None


def locate(host=None, timeout=0.35):
    """The phone's address, whatever it is today.

    Tries the configured host, then UDP discovery, then a scan of this
    machine's subnet. DHCP moves the phone between sessions -- it went
    one address to another in the middle of one afternoon -- and every tool that
    hardcodes an address turns that into fifteen minutes of debugging the
    wrong thing.
    """
    import find_phone

    def answers(ip):
        if not ip:
            return False
        try:
            with urllib.request.urlopen(f"http://{ip}:{config.BRIDGE['cmd_port']}/config",
                                        timeout=1.0) as r:
                return "droneName" in r.read().decode()
        except Exception:
            return False

    for cand in (host, config.BRIDGE["host"]):
        if answers(cand):
            return cand

    found = discover(timeout=2.0)
    if answers(found):
        return found

    me = find_phone.lan_ip()
    if me:
        net = ".".join(me.split(".")[:3])
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=64) as ex:
            for res in ex.map(lambda h: find_phone.probe(f"{net}.{h}",
                                                         config.BRIDGE["cmd_port"],
                                                         timeout),
                              range(1, 255)):
                if res and res[1] == "wildbridge":
                    return res[0]
    return host or config.BRIDGE["host"]


class Bridge:
    def __init__(self, host=None, cmd_port=None, tele_port=None, dry_run=True):
        b = config.BRIDGE
        self.host = host or b["host"]
        self.cmd_port = cmd_port or b["cmd_port"]
        self.tele_port = tele_port or b["tele_port"]
        self.dry_run = dry_run
        self.last_error = None
        self.n_sent = 0
        self.telemetry = {}
        self._stop = threading.Event()
        self._t = None
        # async stick sender -- see start_sender()
        self._cmd = (0.0, 0.0, 0.0, 0.0)
        self._cmd_lock = threading.Lock()
        self._sender = None
        self.tx_ok = 0
        self.tx_bad = 0
        self.tele_t = 0.0

    # ---------------------------------------------------------- commands
    def _post(self, path, body=""):
        if self.dry_run:
            self.n_sent += 1
            return True
        url = f"http://{self.host}:{self.cmd_port}{path}"
        try:
            req = urllib.request.Request(url, data=body.encode(), method="POST")
            with urllib.request.urlopen(req, timeout=config.CMD_TIMEOUT_S) as r:
                r.read()
            self.n_sent += 1
            self.last_error = None
            return True
        except Exception as e:
            self.last_error = f"{type(e).__name__}: {e}"
            return False

    def get_config(self):
        """GET /config -> {"droneName", "ipAddress", "httpPort", "telemetryPort",
        "videoMode"}. Always a real request, even in dry run: it reads, it does
        not command, and the droneName it returns is what the RTSP path is
        named after. Returns None if the phone does not answer."""
        url = f"http://{self.host}:{self.cmd_port}/config"
        try:
            with urllib.request.urlopen(url, timeout=1.0) as r:
                return json.loads(r.read().decode())
        except Exception as e:
            self.last_error = f"{type(e).__name__}: {e}"
            return None

    def sticks(self, left_x, left_y, right_x, right_y):
        """Each in [-1,1]. leftX=yaw leftY=throttle rightX=roll rightY=pitch."""
        s = config.STICK_SCALE
        v = [max(-s, min(s, float(x))) for x in (left_x, left_y, right_x, right_y)]
        return self._post("/send/stick", ",".join(f"{x:.4f}" for x in v))

    def zero(self):          return self.sticks(0, 0, 0, 0)

    # ------------------------------------------------- async stick sender
    # MEASURED 2026-09-06, flight 153457: 162 of ~1000 stick POSTs failed, and
    # every failure sat on urlopen's 250 ms timeout INSIDE the 20 Hz control
    # loop, whose whole period is 50 ms. One failed command therefore cost
    # five control ticks and shoved the video age up with it -- frame_age p90
    # 288 ms, p95 409 ms, against a 95 ms median. The loop was not slow; it
    # was being held underwater by HTTP.
    #
    # So the control loop no longer waits for the network. It drops the newest
    # command in a slot; this thread posts whatever is in the slot at a fixed
    # rate. A slow or failed POST now costs one command, not five ticks, and
    # the command it costs is immediately superseded by a fresher one anyway.
    def start_sender(self, hz=None):
        if self._sender is not None:
            return
        self._hz = float(hz or config.CONTROL_HZ)
        self._sender = threading.Thread(target=self._send_loop, daemon=True)
        self._sender.start()

    def set_sticks(self, left_x, left_y, right_x, right_y):
        """Hand the sender the latest command. Never blocks."""
        with self._cmd_lock:
            self._cmd = (float(left_x), float(left_y),
                         float(right_x), float(right_y))

    def _send_loop(self):
        period = 1.0 / self._hz
        nxt = time.monotonic()
        while not self._stop.is_set():
            now = time.monotonic()
            if now < nxt:
                time.sleep(min(nxt - now, 0.002)); continue
            nxt += period
            if now - nxt > 0.5:          # fell behind; resync rather than burst
                nxt = now + period
            with self._cmd_lock:
                c = self._cmd
            if self.sticks(*c):
                self.tx_ok += 1
            else:
                self.tx_bad += 1
    def enable_vs(self):     return self._post("/send/enableVirtualStick")
    def takeoff(self):       return self._post("/send/takeoff")
    def land(self):          return self._post("/send/land")
    def rth(self):           return self._post("/send/RTH")

    # ------------------------------------------------------------- gimbal
    # All four take "roll,pitch,yaw" as three comma-separated degrees; each
    # endpoint enables only its own axis. Verified against WildBridge's
    # WildBridgeDefaultLayoutActivity.kt, not guessed.
    #
    # On the Mini 3 only PITCH does anything. The gimbal is two-axis
    # (pitch + roll stabilisation); there is no commandable pan. The yaw
    # endpoints below will be accepted by the bridge and move nothing, so
    # horizontal centring has to come from yawing the whole aircraft.
    def gimbal_pitch(self, deg):
        """Absolute pitch. Negative looks down; -90 is straight down."""
        return self._post("/send/gimbal/pitch", f"0,{float(deg):.1f},0")

    def gimbal_rel_pitch(self, deg):
        """Relative pitch. Prefer the absolute form in a control loop: a lost
        relative command leaves a permanent offset that nothing corrects."""
        return self._post("/send/gimbal/rel_pitch", f"0,{float(deg):.1f},0")

    def gimbal_yaw(self, deg):
        """Absolute pan. NOT available on the Mini 3 -- here for other airframes."""
        return self._post("/send/gimbal/yaw", f"0,0,{float(deg):.1f}")

    def gimbal_rel_yaw(self, deg):
        """Relative pan. NOT available on the Mini 3."""
        return self._post("/send/gimbal/rel_yaw", f"0,0,{float(deg):.1f}")

    # ---------------------------------------------------------- telemetry
    def tele_age(self):
        """Seconds since the last telemetry line. Large = stale, not absent."""
        return 1e9 if not self.tele_t else time.monotonic() - self.tele_t

    def start_telemetry(self):
        self._t = threading.Thread(target=self._tele_loop, daemon=True)
        self._t.start()

    def _tele_loop(self):
        while not self._stop.is_set():
            try:
                with socket.create_connection((self.host, self.tele_port), 2.0) as s:
                    s.settimeout(2.0)
                    buf = b""
                    while not self._stop.is_set():
                        chunk = s.recv(4096)
                        if not chunk:
                            break
                        buf += chunk
                        while b"\n" in buf:
                            line, buf = buf.split(b"\n", 1)
                            try:
                                self.telemetry = json.loads(line.decode())
                                self.tele_t = time.monotonic()
                            except Exception:
                                pass
            except Exception:
                # Do NOT erase it. A reconnect takes a fraction of a second,
                # and blanking the blob for that long made the mission state
                # machine see "no GPS, no heading" and stop dead -- flight
                # 170342 sat BLOCKED for 80 s over a blink. Keep the last
                # good values and let readers judge them by age.
                pass
                time.sleep(1.0)

    def close(self):
        self._stop.set()
