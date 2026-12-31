# Bridge setup — Mac to Mini 3 through the phone

```
MacBook  <--wifi-->  Galaxy A16  <--usb-c-->  RC-N1  <--ocusync-->  Mini 3
```

The phone runs **WildBridge**, an MIT-licensed DJI Mobile SDK app that takes
your velocity commands over HTTP and pushes them to the aircraft as virtual
stick input. You don't have to write it. You do have to build it.

Verified against the repo: **the DJI app you register must use the package
name `com.dji.sampleV5.aircraft`.** If it doesn't match, the SDK refuses to
activate and nothing works.

---

## Step 1 — DJI app key (do this first, it can take a while)

1. Sign up at **developer.dji.com** and verify your email.
2. Developer Center → **Apps** → *Create App*
3. Fill in:
   - **App Type:** Mobile SDK
   - **App Name:** anything
   - **Package Name:** `com.dji.sampleV5.aircraft`   ← exactly this
   - **Category / Description:** anything
4. Copy the **App Key** it gives you.

## Step 2 — Android Studio

Download and install **Android Studio**. On first run let it fetch the SDK.
Then Tools → SDK Manager and make sure you have:

- **SDK Platform 35** (the project compiles against 35)
- **SDK Tools → NDK, version 21.4.7075529** — tick *Show Package Details* to
  find that exact old version. The build will fail without it.

Gradle 8.13 comes down automatically via the wrapper. Java ships with Studio.

## Step 3 — Build the APK

```bash
cd ~/Projects
git clone https://github.com/WildDrone/WildBridge
cd WildBridge/WildBridgeApp/android-sdk-v5-as
echo 'AIRCRAFT_API_KEY=PASTE_YOUR_APP_KEY_HERE' >> local.properties
./gradlew :sample:assembleDebug
```

Ignore the Google Maps key — the map view will be broken, nothing else will.

First build pulls a lot and takes a while. The APK lands at:

```
WildBridgeApp/android-sdk-v5-sample/build/outputs/apk/debug/sample-debug.apk
```

## Step 4 — Put it on the A16

On the phone:
1. Settings → About phone → tap **Build number** seven times
2. Settings → Developer options → enable **USB debugging**

On the Mac:
```bash
brew install android-platform-tools
adb devices                       # accept the prompt on the phone
adb install -r ~/Projects/WildBridge/WildBridgeApp/android-sdk-v5-sample/build/outputs/apk/debug/sample-debug.apk
```

## Step 5 — Network

The phone's USB-C port is taken by the controller, so the Mac reaches it over
Wi-Fi. Simplest: turn on the phone's **hotspot** and join it from the Mac.

You don't need to hunt for the IP — WildBridge answers a UDP broadcast:

```bash
python live.py --discover ...
```

> OcuSync uses 2.4 and 5.8 GHz. A hotspot inches from the controller can
> degrade the video downlink you're reading. If the feed worsens the moment the
> hotspot comes up, that's the cause. Check the downlink with it off and on.

## Step 6 — Video

WildBridge publishes WebRTC into MediaMTX. Run MediaMTX on the Mac and read its
RTSP output, which OpenCV handles natively:

```bash
brew install mediamtx
mediamtx
```

Point WildBridge's publish URL at your Mac, then set in `config.py`:

```python
video_url = "rtsp://<your-mac-ip>:8554/mini3"
```

---

## Step 7 — First connection, props OFF

Aircraft powered, props removed, controller on, phone plugged in, WildBridge
running, both on the same Wi-Fi.

```bash
python live.py --discover --method color --live
```

You should get a window with live drone video, `DISARMED` in the corner, and a
sane `video ... ms old` number. **Write that number down — it's your real
latency**, and `T_DEAD_S` in `config.py` should be set near it.

Press SPACE. Watch the telemetry confirm virtual stick engaged. Have your
friend touch the sticks and confirm it hands back instantly. Press **q**.

## Step 8 — Calibrate the sticks. Do not skip this.

`STICK_MS_PER_UNIT` in `config.py` converts m/s into stick deflection. The
numbers in there now are **guesses**. Until you measure them, every gain you
tuned offline is scaled wrong.

Props on, open space, friend on the controller, in a hover:

1. Command a known constant — say forward stick `0.10`.
2. Read achieved ground speed from telemetry.
3. `m/s per unit = achieved / 0.10`. Write it into `config.py`.

Repeat per axis. Ten minutes, and the offline tuning becomes real.

---

## Order of first flights

1. **Props off.** Virtual stick engages, pilot override works.
2. **Low hover, no ball.** Arm, watch it hold, disarm.
3. **Stationary ball**, 8 m out, 6 m up.
4. **Walking**, then jogging, then dribbling.

Your friend holds the controller every time.

## What the Mini 3 does not have

Downward vision only. No forward, backward or lateral obstacle sensing. It will
not stop for a person in its path. `LIMITS["min_range_m"]` and your friend's
thumbs are the entire safety system.
