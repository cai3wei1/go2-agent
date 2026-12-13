"""
go2_core.py -- Unitree Go2 WebRTC control core.

Talks to the robot over WebRTC (unitree_webrtc_connect, the tfoldi/go2-webrtc
line of work) instead of Unitree's DDS SDK. Nothing here needs a DDS network
interface, a CycloneDDS config or a second NIC -- a plain IP route to the dog
is enough, which is exactly what WSL2 in mirrored networking mode gives us.

Two modes matter for us:

  AP   (LocalAP)   the PC joins the dog's own Wi-Fi hotspot.
                   Robot is always 192.168.12.1. No config, no App needed.
  STA  (LocalSTA)  the dog and the PC are both clients of the same router.
                   Needs the dog's IP or serial number.

Command semantics worth remembering, because they drive the whole design:

  * one-shot commands (StandUp / StandDown / Hello / StopMove / Damp ...)
    are REQUEST messages: send once, get a response.
  * Move(x, y, z) is NOT one-shot. It sets a velocity target that the dog
    keeps executing, so it has to be re-sent continuously (we use 10 Hz)
    and explicitly cancelled with StopMove().

This module is deliberately Agent-agnostic: it exposes plain async methods so
a natural-language layer can be dropped on top later.
"""

from __future__ import annotations

import asyncio
import contextlib
import math
import json
import logging
import random
import time
from dataclasses import dataclass
from typing import Any, Callable, Optional

from .logging_setup import configure_logging

# Importing the WebRTC stack is what installs a root logging handler -- and so
# what makes a later basicConfig() silently do nothing -- therefore configure
# our own logging first, then import it.
log = configure_logging(name="go2.core")

from unitree_webrtc_connect import (  # noqa: E402
    UnitreeWebRTCConnection,
    WebRTCConnectionMethod,
)
from unitree_webrtc_connect.constants import (  # noqa: E402
    DATA_CHANNEL_TYPE,
    RTC_TOPIC,
    SPORT_CMD,
    SPORT_CMD_MCF,
)


# --------------------------------------------------------------------------
# video hook
# --------------------------------------------------------------------------
#
# Receiving video needs a patch, not a subscription, and the reason is a race:
#
#   * `webrtc_driver.init_webrtc` registers its `on_track` handler and then
#     calls `setRemoteDescription` *inside* `connect()`, so the video track is
#     handed over while `connect()` is still running;
#   * that handler does `await track.recv()` and then immediately calls
#     `self.video.track_handler(track)`, which dispatches to
#     `channel.track_callbacks` -- an empty list, because the caller has had no
#     chance to register anything yet.
#
# Registering a callback after `connect()` returns is therefore always too
# late, and the frames are dropped silently. Replacing `video.track_handler`
# afterwards is too late for the same reason.
#
# So the class method is patched once at import time: it consults a registry of
# controllers and, when one has a video consumer, hands the track over instead
# of dropping it. Patching at class level (not on the instance) means it is in
# place before any handshake can start.

# id(controller) -> (controller, callback). Keeping the controller alive here
# for the duration of a session is intentional: the entry is removed on
# disconnect, and without a strong reference it could be collected mid-session.
_VIDEO_CONSUMERS: dict[int, tuple[Any, Callable[[Any], None]]] = {}


def _resolve_video_consumer(channel: Any) -> Optional[Callable[[Any], None]]:
    """Find a registered consumer for the connection owning `channel`."""
    for controller, callback in list(_VIDEO_CONSUMERS.values()):
        if getattr(controller, "_video_channel_ref", None) is channel:
            return callback
    return None


def _install_video_hook() -> None:
    """Patch WebRTCVideoChannel.track_handler so video frames are not dropped."""
    with contextlib.suppress(Exception):
        from unitree_webrtc_connect.webrtc_video import WebRTCVideoChannel

        if getattr(WebRTCVideoChannel, "_go2_video_hooked", False):
            return

        original = WebRTCVideoChannel.track_handler

        async def track_handler(self: Any, track: Any) -> None:
            consumer = _resolve_video_consumer(self)
            if consumer is not None:
                # Hand the track to our consumer, which owns the recv() loop.
                # Deliberately does not chain to the library's handler: that one
                # only dispatches an empty callback list and would drop frames.
                consumer(track)
                return
            await original(self, track)

        WebRTCVideoChannel.track_handler = track_handler
        WebRTCVideoChannel._go2_video_hooked = True


_install_video_hook()

# --------------------------------------------------------------------------
# constants
# --------------------------------------------------------------------------

AP_ROBOT_IP = "192.168.12.1"
SIGNALING_PORT = 9991

# Re-send rate for the continuous velocity command. Measured on real hardware:
# at 10 Hz the dog does not walk at all (vx mean -0.002 m/s), at 25 Hz it walks
# steadily (vx mean +0.265 m/s). See try_walk.py for the experiment.
MOVE_HZ = 25.0

# Hard safety ceiling: never publish a velocity command for longer than this
# in one call, whatever the caller asks for.
MAX_MOVE_SECONDS = 20.0

# If the sport-state stream goes quiet for this long, treat the session as dead.
# The dog pushes state at 20-30 Hz, so a multi-second gap is unambiguous --
# and far shorter than any network hiccup worth waiting out.
STATE_TIMEOUT_S = 3.0

# How long to wait for the first telemetry frame after the channel opens.
TELEMETRY_WAIT_S = 3.0

# Retry pacing for the signalling handshake. These are long on purpose: the
# robot's own signalling service rate-limits `con_notify`, and hammering it
# earns an HTTP 429 ("Too Many Requests") which then blocks the retry as well.
# Measured: three attempts three seconds apart produced 429 on attempts 2 and 3.
HANDSHAKE_ATTEMPTS = 4
HANDSHAKE_BASE_DELAY_S = 8.0
HANDSHAKE_MAX_DELAY_S = 30.0


def _is_rate_limited(exc: BaseException) -> bool:
    """True when the robot answered 429 / Too Many Requests."""
    text = str(exc).lower()
    return "429" in text or "too many requests" in text

# Allowed travel rates, matching the Go2 sport-mode comfort envelope.
MAX_VX = 1.0    # m/s   forward/back
MAX_VY = 0.5    # m/s   lateral
MAX_VYAW = 1.5  # rad/s yaw


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _generate_request_id() -> int:
    """Same id scheme the library uses for requests.

    Kept identical to `WebRTCDataChannelPubSub.publish_request_new` so the
    robot sees a well-formed request no matter which path sent it.
    """
    return int(time.time() * 1000) % 2147483648 + random.randint(0, 1000)


class RobotLinkLost(RuntimeError):
    """The WebRTC session is no longer usable.

    Raised instead of silently dropping commands, so a dropped link surfaces as
    an error the caller can act on (reconnect, retry the action) rather than as
    a robot that mysteriously stopped responding.
    """


# --------------------------------------------------------------------------
# connection options
# --------------------------------------------------------------------------


@dataclass
class Go2Target:
    """Where the robot is and how to reach it."""

    mode: str = "ap"           # "ap" | "sta" | "remote"
    ip: Optional[str] = None   # required for "sta" (unless serial given)
    serial: Optional[str] = None
    aes_key: Optional[str] = None   # needed only on newer firmware LAN handshakes

    def to_connection(self) -> UnitreeWebRTCConnection:
        if self.mode == "ap":
            return UnitreeWebRTCConnection(WebRTCConnectionMethod.LocalAP)
        if self.mode == "sta":
            return UnitreeWebRTCConnection(
                WebRTCConnectionMethod.LocalSTA,
                ip=self.ip,
                serialNumber=self.serial,
                aes_128_key=self.aes_key,
            )
        if self.mode == "remote":
            raise NotImplementedError(
                "Remote (cloud TURN) mode is not wired up in this first cut; "
                "local AP is the supported path."
            )
        raise ValueError(f"unknown mode {self.mode!r} (use 'ap' or 'sta')")


# --------------------------------------------------------------------------
# controller
# --------------------------------------------------------------------------

CommandHook = Callable[[str, dict], None]


class Go2Controller:
    """Thin, async, Agent-agnostic wrapper around the WebRTC connection.

    Every method is safe to call in sequence; motion is always bracketed by
    StopMove() so a failure can never leave the dog walking away.
    """

    def __init__(
        self,
        target: Optional[Go2Target] = None,
        on_command: Optional[CommandHook] = None,
        log: Optional[logging.Logger] = None,
    ) -> None:
        self.target = target or Go2Target(mode="ap")
        self.on_command = on_command
        self.log = log or logging.getLogger("go2")
        self.conn: Optional[UnitreeWebRTCConnection] = None
        self._move_task: Optional[asyncio.Task] = None
        self._motion_mode: Optional[str] = None
        self._telemetry: dict[str, Any] = {}
        # Telemetry arrival is our liveness signal: the dog pushes sport-state
        # frames continuously, so a gap means the session is gone.
        self._last_state_at: float = 0.0
        # Derived from rt/lf/lowstate. See _on_lowstate for why only the
        # extracted fields are kept and not the whole message.
        self._lowstate: dict[str, Any] = {}
        self._lowstate_at: float = 0.0
        # Seconds between lowstate parses. Exposed so the UI can explain an age
        # that looks large rather than implying a fault.
        self._lowstate_period: float = 5.0
        # Set via on_video_track(); consulted by the class-level video hook.
        self._video_track_callback: Optional[Callable[[Any], None]] = None
        self._video_channel_ref: Any = None

    # -- plumbing ---------------------------------------------------------

    def _emit(self, name: str, params: Optional[dict] = None) -> None:
        if self.on_command:
            with contextlib.suppress(Exception):
                self.on_command(name, params or {})

    @property
    def telemetry(self) -> dict[str, Any]:
        """Last known robot state (battery, position, ...), possibly empty."""
        return dict(self._telemetry)

    def on_video_track(self, callback: Callable[[Any], None]) -> None:
        """Register a callback that receives the robot's video track.

        Must be called BEFORE `connect()`. The library registers its `on_track`
        handler before creating the SDP offer, so the video track arrives as
        soon as the peer connection negotiates -- and the library's default
        handler consumes the track and drops the frames. Registering here
        replaces that default, which is the only way to actually receive video
        rather than have it silently discarded.

        The callback is synchronous and receives the aiortc VideoStreamTrack.
        Whoever takes it owns the `await track.recv()` loop; nothing else will
        read from that track afterwards.
        """
        self._video_track_callback = callback

    @property
    def has_video_consumer(self) -> bool:
        """True once a video callback has been registered."""
        return self._video_track_callback is not None

    # -- liveness ---------------------------------------------------------

    @property
    def lowstate(self) -> dict[str, Any]:
        """Battery and motor readings, with an age in seconds.

        Carries `age_s` rather than pretending the numbers are live: lowstate is
        periodic, and a value from a minute ago is not the same as a current one.
        `None` age means nothing has arrived yet.
        """
        if not self._lowstate:
            return {"available": False, "age_s": None}
        age = time.monotonic() - self._lowstate_at if self._lowstate_at else None
        return {"available": True, "age_s": round(age, 2) if age is not None else None,
                **self._lowstate}

    @property
    def channel_open(self) -> bool:
        """Is the WebRTC data channel actually usable right now?

        `publish_without_callback` in the library silently does nothing when
        the channel is not open (it builds an Exception and forgets to raise
        it), so a dead session looks exactly like a healthy one: no error, no
        motion. Everything that sends commands must check this first.
        """
        if self.target.mode == "dry":
            return True
        conn = self.conn
        if conn is None:
            return False
        channel = getattr(getattr(conn, "datachannel", None), "channel", None)
        if channel is None:
            return False
        return getattr(channel, "readyState", None) == "open"

    @property
    def seconds_since_state(self) -> Optional[float]:
        """How long since the last sport-state frame, or None if never seen."""
        if not self._last_state_at:
            return None
        return time.monotonic() - self._last_state_at

    @property
    def is_alive(self) -> bool:
        """Channel open AND the dog still streaming state."""
        if self.target.mode == "dry":
            return True
        if not self.channel_open:
            return False
        gap = self.seconds_since_state
        return gap is None or gap < STATE_TIMEOUT_S

    def check_alive(self, raise_on_dead: bool = True) -> bool:
        """Raise a clear error instead of silently dropping commands."""
        if self.is_alive:
            return True
        reason = []
        if not self.channel_open:
            state = "?"
            with contextlib.suppress(Exception):
                state = self.conn.datachannel.channel.readyState
            reason.append(f"data channel is {state!r}")
        gap = self.seconds_since_state
        if gap is not None and gap >= STATE_TIMEOUT_S:
            reason.append(f"no telemetry for {gap:.1f}s")
        message = "robot link is down: " + "; ".join(reason or ["unknown"])
        if raise_on_dead:
            raise RobotLinkLost(message)
        return False

    async def connect(self, timeout: float = 25.0,
                      attempts: int = HANDSHAKE_ATTEMPTS,
                      delay: float = HANDSHAKE_BASE_DELAY_S) -> None:
        """Open the WebRTC session. Idempotent, with paced retry.

        `mode="dry"` short-circuits into a no-op so the whole call chain can be
        exercised (and the Agent layer developed) with no robot on the desk.

        Retrying is not optional here. The robot intermittently refuses the
        handshake -- measured on real hardware, one attempt died with
        "RemoteDisconnected('Remote end closed connection without response')"
        while ping, TCP 9991 and TCP 80 were all healthy, and the very next
        attempt 30 s later connected immediately.

        The pacing matters as much as the retrying. The robot's signalling
        service rate-limits `/con_notify` and answers HTTP 429 when pushed:
        three attempts three seconds apart got 429 on the second and third.
        So each retry waits longer than the last, and a 429 doubles the wait
        instead of being treated like any other failure.
        """
        if self.conn is not None:
            return
        if self.target.mode == "dry":
            self.log.info("dry-run: pretending to connect (no radio, no robot)")
            return

        attempts = max(1, attempts)
        wait = max(0.0, delay)
        last_error: Optional[BaseException] = None

        for attempt in range(1, attempts + 1):
            try:
                await self._connect_once(timeout)
                if attempt > 1:
                    self.log.info("connected on attempt %d/%d", attempt, attempts)
                return
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                # Clean up whatever half-built state the failed attempt left,
                # so the robot sees the session released before we return.
                with contextlib.suppress(Exception):
                    if self.conn is not None:
                        await self.conn.disconnect()
                self.conn = None

                if attempt >= attempts:
                    break
                paused = _is_rate_limited(exc)
                if paused:
                    wait = min(HANDSHAKE_MAX_DELAY_S, max(wait, HANDSHAKE_BASE_DELAY_S) * 2)
                    self.log.warning(
                        "robot signalling is rate-limiting us (HTTP 429) -- "
                        "waiting %.0fs before attempt %d/%d",
                        wait, attempt + 1, attempts,
                    )
                else:
                    self.log.warning(
                        "handshake refused (%s: %s) -- waiting %.0fs before "
                        "attempt %d/%d. The dog refuses the handshake briefly "
                        "after boot or after a session is released.",
                        type(exc).__name__, exc, wait, attempt + 1, attempts,
                    )
                await asyncio.sleep(wait)
                wait = min(HANDSHAKE_MAX_DELAY_S, wait * 1.5)

        raise RobotLinkLost(
            f"could not open a WebRTC session after {attempts} attempts; "
            f"last error: {type(last_error).__name__}: {last_error}. "
            f"If this mentions 429 / Too Many Requests, the dog is rate-limiting "
            f"connections: wait ~30 s and try again. Otherwise check that the dog "
            f"is powered on, that the PC is still joined to its hotspot, and that "
            f"the Unitree phone app is not holding the session."
        ) from last_error

    async def _connect_once(self, timeout: float) -> None:
        """One handshake attempt, no retry logic."""
        self.log.info("connecting: mode=%s ip=%s", self.target.mode, self.target.ip or "-")
        conn = self.target.to_connection()
        await asyncio.wait_for(conn.connect(), timeout=timeout)
        self.conn = conn

        # Register the video channel with the class-level hook so incoming
        # frames are routed to our consumer instead of being discarded. This
        # runs after connect(), but that is fine: the hook is already installed
        # and looks the consumer up when the track arrives, which happens as
        # soon as the first frame is decodable.
        if self._video_track_callback is not None:
            self._video_channel_ref = getattr(conn, "video", None)
            if self._video_channel_ref is not None:
                _VIDEO_CONSUMERS[id(self)] = (self, self._video_track_callback)
                self.log.info("video consumer registered (channel hooked)")

        # Subscribe to the low-frequency sport state: it doubles as proof the
        # session really carries traffic, and gives the Agent something to
        # reason about (battery, body height, velocity).
        def _on_state(message: dict) -> None:
            data = message.get("data")
            if isinstance(data, dict):
                self._telemetry = data
                self._last_state_at = time.monotonic()

        with contextlib.suppress(Exception):
            conn.datachannel.pub_sub.subscribe(RTC_TOPIC["LF_SPORT_MOD_STATE"], _on_state)

        # Battery, power voltage and motor temperatures live in the LOW state
        # message, not the sport state one. Measured on hardware:
        #
        #     bms_state.soc        = 61        (percent)
        #     power_v              = 29.694    (volts)
        #     motor_state[i].temperature = 33..58 (degC, 12 motors)
        #
        # Only the derived values are cached: lowstate is high rate, and retaining
        # the whole frame to read two numbers from it would mean constantly
        # replacing a large object.
        # How often the lowstate frame is actually broken down. The topic runs at
        # roughly 500 Hz; rebuilding the cache on every frame cost ~6000
        # operations per second on the event loop that also publishes motion
        # commands at 25 Hz. 5 s is the user's stated need for the battery, and
        # motor temperature does not move fast enough to need better.
        lowstate_period = 5.0
        last_parsed = 0.0

        def _on_lowstate(message: dict) -> None:
            nonlocal last_parsed
            # Cheap time check first: at 500 Hz this callback is mostly a clock
            # comparison, which is the point.
            now = time.monotonic()
            if now - last_parsed < lowstate_period:
                return
            last_parsed = now

            data = message.get("data")
            if not isinstance(data, dict):
                return
            bms = data.get("bms_state")
            bms = bms if isinstance(bms, dict) else {}
            motors = data.get("motor_state")
            temps = []
            if isinstance(motors, list):
                for m in motors:
                    if isinstance(m, dict):
                        t = m.get("temperature")
                        if isinstance(t, (int, float)) and t > 0:
                            temps.append(float(t))
            self._lowstate = {
                "battery": bms.get("soc"),
                "battery_current": bms.get("current"),
                "battery_cycle": bms.get("cycle"),
                "power_v": data.get("power_v"),
                "temperature_ntc1": data.get("temperature_ntc1"),
                "motor_temperature": temps or None,
                "motor_temperature_max": (max(temps) if temps else None),
            }
            self._lowstate_at = time.monotonic()

        with contextlib.suppress(Exception):
            conn.datachannel.pub_sub.subscribe(RTC_TOPIC["LOW_STATE"], _on_lowstate)

        # A built channel is not proof of a working session: the dog can accept
        # the data channel and then go quiet. Require at least one state frame
        # before declaring success, so a dead session fails inside connect()
        # (and therefore gets retried) instead of surfacing later as a robot
        # that ignores commands.
        deadline = time.monotonic() + TELEMETRY_WAIT_S
        while time.monotonic() < deadline:
            if self._last_state_at:
                break
            await asyncio.sleep(0.1)
        else:
            self.log.warning("data channel opened but no telemetry within %.1fs",
                             TELEMETRY_WAIT_S)
        self.log.info("connected")

    async def disconnect(self) -> None:
        await self.stop_move(quiet=True)
        # Drop the video registration so the hook stops looking at this
        # controller (and does not keep it alive).
        _VIDEO_CONSUMERS.pop(id(self), None)
        self._video_channel_ref = None
        if self.conn is not None:
            with contextlib.suppress(Exception):
                await self.conn.disconnect()
            self.conn = None
            self.log.info("disconnected")

    async def reconnect(self, timeout: float = 25.0, attempts: int = 3,
                        delay: float = 3.0) -> bool:
        """Tear down and rebuild the session. Returns True when it is usable.

        Reconnecting is the only recovery available once a peer connection is
        closed: the library has no resume path, so a fresh ICE + data-channel
        handshake is the whole strategy. `connect()` already retries the
        transient handshake refusals this robot is prone to, so one call to it
        is enough here.
        """
        self.log.warning("reconnect: dropping the old session and rebuilding")
        with contextlib.suppress(Exception):
            await self.disconnect()
        self._telemetry = {}
        self._last_state_at = 0.0

        try:
            await self.connect(timeout=timeout, attempts=attempts, delay=delay)
        except Exception as exc:  # noqa: BLE001
            self.log.error("reconnect failed: %s: %s", type(exc).__name__, exc)
            return False

        # connect() already waited for telemetry; confirm it is still flowing.
        if self.channel_open and self._last_state_at:
            self.log.info("reconnected: telemetry flowing again")
            return True
        self.log.error("reconnect: channel is up but no telemetry is arriving")
        return False

    async def _request(
        self,
        api_id: int,
        parameter: Any = None,
        topic: str = "SPORT_MOD",
        timeout: float = 4.0,
        name: str = "",
    ) -> dict:
        if self.target.mode == "dry":
            # stop_move() emits StopMove itself; don't double-log it here.
            if name != "StopMove":
                self._emit(name or str(api_id), {"api_id": api_id, "parameter": parameter})
            await asyncio.sleep(0.01)
            return {}
        if self.conn is None:
            raise RuntimeError("not connected -- call connect() first")

        options: dict[str, Any] = {"api_id": api_id}
        if parameter is not None:
            options["parameter"] = parameter
        self._emit(name or str(api_id), options)

        # The dog does not answer every sport command. Timing out is normal
        # for one-shot motion commands, so don't turn it into a failure.
        try:
            response = await asyncio.wait_for(
                self.conn.datachannel.pub_sub.publish_request_new(
                    RTC_TOPIC[topic], options
                ),
                timeout=timeout,
            )
        except asyncio.TimeoutError:
            self.log.debug(
                "no response for %s (api_id=%s) -- normal for some commands",
                name or topic, api_id,
            )
            # A timeout is usually benign, but if the channel also died we must
            # not report success: distinguishing the two is the whole point.
            if not self.is_alive:
                raise RobotLinkLost(
                    f"no response to {name or topic} and the link is down"
                ) from None
            return {}
        return response or {}

    def _publish_nowait(
        self,
        api_id: int,
        parameter: Any = None,
        topic: str = "SPORT_MOD",
        name: str = "",
    ) -> None:
        """Fire a request without waiting for the reply.

        Needed for the continuous velocity command. `_request` waits for the
        robot's response (about 100 ms round trip), which caps the achievable
        publish rate at ~10 Hz -- and measurements on real hardware show that
        10 Hz is too sparse: the dog essentially does not walk, while 25 Hz
        produces a steady 0.27 m/s. So the velocity loop must not block on the
        reply.

        The wire format must still be exactly what the library builds in
        `publish_request_new`, with a generated id inside
        `header.identity` and the parameter JSON-encoded as a *string*, sent as
        a REQUEST (`"req"`). Getting this wrong is not a silent degradation:
        the dog answers `{"type":"err","info":"Failed to parse json."}` and
        ignores the command entirely -- which is precisely what happened when
        this method first shipped a flat `{"api_id": ..., "parameter": {...}}`
        payload, and why the robot refused to walk.
        """
        if self.target.mode == "dry":
            if name != "StopMove":
                self._emit(name or str(api_id), {"api_id": api_id, "parameter": parameter})
            return
        if self.conn is None:
            raise RobotLinkLost("not connected -- call connect() first")

        # A closed channel used to mean "silently do nothing" (see the library
        # note in `channel_open`). Fail loudly instead: the velocity loop must
        # never look healthy while the dog is actually unreachable.
        self.check_alive()

        self._emit(name or str(api_id), {"api_id": api_id, "parameter": parameter})

        request_payload: dict[str, Any] = {
            "header": {
                "identity": {
                    "id": _generate_request_id(),
                    "api_id": api_id,
                }
            },
            "parameter": "",
        }
        if parameter is not None:
            request_payload["parameter"] = (
                parameter if isinstance(parameter, str) else json.dumps(parameter)
            )

        self.conn.datachannel.pub_sub.publish_without_callback(
            RTC_TOPIC[topic], request_payload, DATA_CHANNEL_TYPE["REQUEST"]
        )

    # -- one-shot sport commands -----------------------------------------

    async def damp(self) -> None:
        await self._request(SPORT_CMD["Damp"], name="Damp")

    async def balance_stand(self) -> None:
        await self._request(SPORT_CMD["BalanceStand"], name="BalanceStand")

    async def stand_up(self) -> None:
        await self._request(SPORT_CMD["StandUp"], name="StandUp")

    async def stand_down(self) -> None:
        await self._request(SPORT_CMD["StandDown"], name="StandDown")

    async def recovery_stand(self) -> None:
        await self._request(SPORT_CMD["RecoveryStand"], name="RecoveryStand")

    async def set_avoidance(self, enable: bool) -> dict:
        """Turn the robot's built-in obstacle avoidance on or off.

        This is a different service from the sport commands -- its own topic and its
        own api_id space -- but the same request/reply mechanism, so it goes through
        `_request` with the topic switched.
        """
        from unitree_webrtc_connect.constants import OBSTACLES_AVOID_API
        return await self._request(
            OBSTACLES_AVOID_API["SWITCH_SET"],
            parameter={"enable": bool(enable)},
            topic="OBSTACLES_AVOID",
            name=f"SetAvoid({enable})",
        )

    async def get_avoidance(self) -> dict:
        """Read whether built-in avoidance is currently enabled."""
        from unitree_webrtc_connect.constants import OBSTACLES_AVOID_API
        return await self._request(
            OBSTACLES_AVOID_API["SWITCH_GET"],
            topic="OBSTACLES_AVOID",
            name="GetAvoid",
        )

    async def sit(self) -> None:
        """Sit down: front legs straight, haunches folded.

        Distinct from StandDown (which lies the dog flat). Note the api_id is
        1009 in BOTH SPORT_CMD and SPORT_CMD_MCF, so unlike the flips this needs
        no space selection -- see the note in tricks.py `mcf()` for why that
        matters on this robot.
        """
        await self._request(SPORT_CMD["Sit"], name="Sit")

    async def rise_sit(self) -> None:
        """Get up out of the sitting pose, back to standing."""
        await self._request(SPORT_CMD["RiseSit"], name="RiseSit")

    async def hello(self) -> None:
        await self._request(SPORT_CMD["Hello"], parameter={"data": True}, name="Hello")

    async def stop_move(self, quiet: bool = False) -> None:
        """Cancel motion. Always call this -- it is the emergency brake.

        Emits before the early returns so the command hook (and the Agent log
        that will sit on top of it) never misses a stop, even when it is a
        redundant one or we are in dry mode.
        """
        if not quiet:
            self._emit("StopMove")
        if self._move_task is not None:
            self._move_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._move_task
            self._move_task = None
        if self.conn is None:
            return
        with contextlib.suppress(Exception):
            await self._request(SPORT_CMD["StopMove"], name="StopMove", timeout=3.0)

    # -- motion mode ------------------------------------------------------

    @staticmethod
    def parse_mode_name(response: dict) -> Optional[str]:
        """Pull the mode name out of a motion-switcher reply.

        The robot answers with the payload as a JSON *string* nested under
        response["data"]["data"]:

            {"header": {...}, "data": "{\\"form\\":\\"0\\",\\"name\\":\\"mcf\\"}"}

        so both the str-decode and the already-decoded-dict cases are handled.
        """
        try:
            payload = response["data"]["data"]
        except (KeyError, TypeError):
            return None
        if isinstance(payload, str):
            with contextlib.suppress(json.JSONDecodeError):
                payload = json.loads(payload)
        if isinstance(payload, dict):
            name = payload.get("name")
            return str(name) if name is not None else None
        return None

    async def get_motion_mode(self) -> tuple[Optional[str], dict]:
        """Query the current motion mode. Returns (name, raw_reply)."""
        raw = await self._request(
            1001, topic="MOTION_SWITCHER", name="QueryMotionMode", timeout=4.0
        )
        name = self.parse_mode_name(raw)
        self._motion_mode = name
        return name, raw

    async def set_motion_mode(self, name: str, wait: float = 6.0) -> bool:
        """Request a motion-mode change and confirm it took effect.

        Switching is not instantaneous: the dog has to sit down and get up
        again, which takes several seconds. Confirming is the only way to know
        whether the command actually landed.
        """
        await self._request(
            1002,
            parameter={"name": name},
            topic="MOTION_SWITCHER",
            name=f"SwitchMotionMode:{name}",
            timeout=6.0,
        )
        for elapsed in (wait, wait / 2, wait):
            await asyncio.sleep(elapsed)
            current, _ = await self.get_motion_mode()
            self.log.info("motion mode after ~%.0fs: %s", elapsed, current)
            if current == name:
                return True
        return False

    async def ensure_normal_mode(self, wait: float = 6.0) -> str:
        """Best-effort: make sure the dog is in 'normal' motion mode.

        The Go2 can sit in 'mcf' or 'ai' mode, where the same topic carries a
        different api_id space. We try to switch, but a failure is not fatal --
        in practice the classic sport ids (StandUp 1004, Move 1008) still work
        in mcf mode -- so this reports what happened rather than raising.
        """
        current, raw = await self.get_motion_mode()
        if current is None:
            self.log.warning("could not read motion mode (raw reply: %s)", raw)
            return "unknown"
        if current == "normal":
            self.log.info("motion mode: normal")
            return "normal"

        self.log.warning("motion mode is %r, requesting switch to 'normal'", current)
        if await self.set_motion_mode("normal", wait=wait):
            self.log.info("motion mode is now normal")
            return "normal"
        self.log.warning("still %r after the switch attempt; carrying on with "
                         "classic sport api_ids", self._motion_mode)
        return self._motion_mode or "unknown"

    # -- continuous motion ------------------------------------------------

    async def _move_publisher(self, vx: float, vy: float, vyaw: float) -> None:
        """Re-publish the velocity target at a fixed rate, without blocking.

        The sleep is measured against the loop's own start time so the rate does
        not drift with how long each send takes.
        """
        period = 1.0 / MOVE_HZ
        next_at = time.monotonic()
        while True:
            self._publish_nowait(
                SPORT_CMD["Move"],
                parameter={"x": vx, "y": vy, "z": vyaw},
                name="Move",
            )
            next_at += period
            delay = next_at - time.monotonic()
            await asyncio.sleep(delay if delay > 0 else 0.0)

    def _pose_xy_yaw(self) -> Optional[tuple[float, float, float]]:
        """Odometry pose (x, y, yaw) from telemetry, or None if not available yet.

        Uses the public `telemetry` property rather than the raw `_telemetry` dict: the
        simulator overrides that property and computes odometry from its own pose, so
        the private field is empty there.
        """
        try:
            t = self.telemetry or {}
        except Exception:  # noqa: BLE001
            t = {}
        try:
            pos = t.get("position")
            rpy = t.get("rpy")
            if pos is None or rpy is None:
                return None
            return (float(pos[0]), float(pos[1]), float(rpy[2]))
        except (TypeError, IndexError, ValueError):
            return None

    def _observe_motion(self, pose0, vx: float, vy: float, vyaw: float,
                        seconds: float) -> None:
        """Feed one commanded/measured motion pair to the auto-calibrator.

        Called from move_for, which is the only place velocity commands are issued,
        so every walk, strafe and turn is measured exactly once.
        """
        pose1 = self._pose_xy_yaw()
        if pose0 is None or pose1 is None:
            return
        from . import autocal
        cal_obj = autocal.get()
        dx = pose1[0] - pose0[0]
        dy = pose1[1] - pose0[1]
        dyaw = pose1[2] - pose0[2]
        while dyaw > math.pi:
            dyaw -= 2.0 * math.pi
        while dyaw < -math.pi:
            dyaw += 2.0 * math.pi
        # Reference frame: the heading the motion was COMMANDED at. Using the average
        # of start and end heading rotates the frame with the drift and cancels most of
        # the arc -- measured 0.2% that way against a true 4.7%.
        c, s = math.cos(pose0[2]), math.sin(pose0[2])
        body_dx = dx * c + dy * s
        body_dy = -dx * s + dy * c

        # A closed-loop controller issues many 0.2 s ticks; those are gated out by
        # autocal itself (MIN_ANGLE_OBS_S), because the startup ramp makes their measured
        # angle much smaller than commanded and would inflate the factor.
        if abs(vyaw) * seconds >= math.radians(5.0):
            # What the body could actually perform in that time: the first
            # TURN_STARTUP_S is lost to the ramp. Feeding the raw commanded angle made
            # the estimator learn the deadband as a gain and pushed ANGLE_FACTOR to 1.34.
            from . import calibration as _cal
            effective_s = max(0.0, seconds - _cal.TURN_STARTUP_S)
            cal_obj.observe_rotation(math.degrees(vyaw * effective_s),
                                     math.degrees(dyaw), seconds=seconds)

        speed = math.hypot(vx, vy)
        if speed * seconds >= 0.20:
            ux, uy = vx / speed, vy / speed
            along = body_dx * ux + body_dy * uy
            across = -body_dx * uy + body_dy * ux
            cal_obj.observe_translation(speed * seconds, along, across)
            cal_obj.save()

    async def move_for(
        self, vx: float = 0.0, vy: float = 0.0, vyaw: float = 0.0, seconds: float = 1.0
    ) -> None:
        """Walk at a constant body velocity for `seconds`, then stop.

        vx: forward (+) / backward (-), m/s
        vy: left (+) / right (-),        m/s
        vyaw: counter-clockwise (+),     rad/s
        """
        vx = clamp(float(vx), -MAX_VX, MAX_VX)
        vy = clamp(float(vy), -MAX_VY, MAX_VY)
        vyaw = clamp(float(vyaw), -MAX_VYAW, MAX_VYAW)
        seconds = clamp(float(seconds), 0.0, MAX_MOVE_SECONDS)
        self._emit("Move", {"x": vx, "y": vy, "z": vyaw, "seconds": seconds})

        if self._move_task is not None:
            self._move_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._move_task

        pose_before = self._pose_xy_yaw()
        self._move_task = asyncio.create_task(self._move_publisher(vx, vy, vyaw))
        try:
            await asyncio.sleep(seconds)
        finally:
            await self.stop_move()
        # Let odometry settle before reading the "after" pose, otherwise the reading
        # is from before the last command took effect and the ratio looks wrong.
        await asyncio.sleep(0.20)
        with contextlib.suppress(Exception):
            self._observe_motion(pose_before, vx, vy, vyaw, seconds)

    async def forward(self, speed: float = 0.3, seconds: float = 1.5) -> None:
        await self.move_for(vx=speed, seconds=seconds)

    async def backward(self, speed: float = 0.3, seconds: float = 1.5) -> None:
        await self.move_for(vx=-speed, seconds=seconds)

    async def strafe_left(self, speed: float = 0.25, seconds: float = 1.5) -> None:
        await self.move_for(vy=speed, seconds=seconds)

    async def strafe_right(self, speed: float = 0.25, seconds: float = 1.5) -> None:
        await self.move_for(vy=-speed, seconds=seconds)

    async def turn_left(self, rate: float = 0.5, seconds: float = 3.0) -> None:
        await self.move_for(vyaw=rate, seconds=seconds)

    async def turn_right(self, rate: float = 0.5, seconds: float = 3.0) -> None:
        await self.move_for(vyaw=-rate, seconds=seconds)

    # -- diagnostics ------------------------------------------------------

    async def battery(self) -> Optional[int]:
        """Battery percentage, or None if the robot never reported it."""
        value = self._telemetry.get("battery")
        if value is None:
            value = self._telemetry.get("power_v")  # some firmwares only send voltage
        with contextlib.suppress(TypeError, ValueError):
            return int(value)
        return None
