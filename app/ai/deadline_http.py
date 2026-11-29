"""An HTTP client whose calls never wait on a DNS lookup once their host is known, and never run
past their deadline: the spoken summary's (app/ai/voice_summary.py).

Live, 2026-11-30: twice in 12 voice turns a summary call given 2.8 s ended after about 25 s with
a connection error. The cause was a stalled DNS lookup: on this machine 60 lookups of the Azure
host took 11 ms at the median and one took 5.02 s, the resolver's retry interval. httpx's
timeouts (connect, read, write, pool) do not cover the lookup, which runs before the connect
(socket.getaddrinfo, which nothing can interrupt), and its read timeout is for each read, so a
body trickled a byte at a time never times out either. Each such call held its thread for the
rest of the stall, and a short stall during a few turns at once filled every thread the summary
calls run on (review of 2026-11-30).

Both are handled where the connection pool connects and reads (httpcore's network backend):
- Addresses: a host's addresses come from a cache (Addresses). Lookups run on threads of their
  own (LOOKUP_WORKERS), so a stalled lookup holds one of those and never a call's. A call uses a
  known address at once; once it is ADDRESS_REFRESH_S old a new lookup starts behind it, and the
  old address is used until one has an answer. Only a host with no address yet makes a call
  wait, trying again each LOOKUP_RETRY_S, and no longer than its connect may take (then
  LookupStalled, a connect error).
- deadline(seconds): each connect, TLS handshake, read and write a call makes inside it gets at
  most the time left; once that is gone, the next fails as that stage's timeout. A call made
  under a deadline gives its thread back by then, however the network or the server stalls (a
  TLS handshake is one wait, so it can run one stage timeout over).
The client keeps an idle connection to its host for `keep_warm_s` (client()), so a call that
follows soon after another makes no lookup and no connect at all.

It reaches its host directly, never through a proxy (the app's network has none).
"""
from __future__ import annotations

import ipaddress
import socket
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from typing import Any, Iterator, Optional

import httpcore
import httpx

# How old a host's addresses may be before the next call that uses them starts a new lookup
# (and still uses them meanwhile). A minute follows a host that moves (Azure's DNS records for
# its endpoints live for minutes) at a cost of one lookup a minute, off every call's path.
ADDRESS_REFRESH_S = 60.0
# A lookup still running after this has most likely lost a query (60 lookups of the Azure host on
# 2026-11-30: median 11 ms; a lost query costs the resolver's 5 s retry), so another starts, which
# may go through (later ones later still: Addresses._due); and a host whose lookup failed is not
# looked up again sooner.
LOOKUP_RETRY_S = 1.0
# Threads for lookups, so how many may stall at once. A stalled lookup held its thread for 25 s
# live; with each retry due twice as late as the one before while they all still run
# (Addresses._due: 0, 1, 3, 7 s), four last through 7 s of a stall and still answer a turn after
# it. With all taken no lookup starts (none queues behind a stalled one): a call uses the
# addresses it has, or waits.
LOOKUP_WORKERS = 4

_local = threading.local()

# The clock, as a name the tests can replace.
_clock = time.monotonic


class LookupStalled(httpcore.ConnectError):
    """A host with no address yet still had none by the time its connect could take: its lookup is
    still running (on its own thread, which goes on)."""


@contextmanager
def deadline(seconds: float) -> Iterator[None]:
    """Every call this thread makes inside the block ends within `seconds` from now (one TLS
    handshake aside): each stage gets at most the time left, and the stage after that fails as a
    timeout."""
    previous = getattr(_local, "at", None)
    _local.at = _clock() + seconds
    try:
        yield
    finally:
        _local.at = previous


def _time_for(timeout: Optional[float], timed_out: type[Exception]) -> Optional[float]:
    """The time a stage may take: its own `timeout`, cut to what is left of this thread's
    deadline; `timed_out` is raised when nothing is left. No deadline: `timeout` as it is."""
    at = getattr(_local, "at", None)
    if at is None:
        return timeout
    left = at - _clock()
    if left <= 0:
        raise timed_out("the call's deadline has passed")
    return left if timeout is None else min(timeout, left)


class Addresses:
    """Each host's addresses for a TCP connect (socket.getaddrinfo's), with when they were found.

    get() gives known addresses at once; once they are ADDRESS_REFRESH_S old it starts a lookup
    behind them, and a lookup that fails or stalls leaves them in use. A host with none waits for
    one, `timeout` at most (then LookupStalled), and starts another when the next is due (_due)
    while none answers; the newest one's failure is raised as a connect error. Lookups run on
    threads of their own (LOOKUP_WORKERS); with all of them taken none starts."""

    def __init__(self) -> None:
        self._changed = threading.Condition()
        self._known: dict[tuple[str, int], tuple[float, list[Any]]] = {}
        self._started: dict[tuple[str, int], float] = {}     # when the host's newest lookup started
        self._failed: dict[tuple[str, int], Exception] = {}  # how the host's newest lookup failed
        self._pending: dict[tuple[str, int], int] = {}       # the host's lookups still running
        self._running = 0
        self._lookups = ThreadPoolExecutor(max_workers=LOOKUP_WORKERS, thread_name_prefix="deadline-http-lookup")

    def get(self, host: str, port: int, timeout: Optional[float]) -> list[Any]:
        key = (host, port)
        ends = None if timeout is None else _clock() + timeout
        with self._changed:
            while True:
                now = _clock()
                known = self._known.get(key)
                if known is None or now - known[0] >= ADDRESS_REFRESH_S:
                    self._start(key, now)
                if known is not None:
                    return known[1]
                if key in self._failed:
                    raise httpcore.ConnectError("the host's lookup failed") from self._failed[key]
                if ends is not None and now >= ends:
                    raise LookupStalled(f"no address for the host within {timeout} s")
                # Until a lookup answers, the next one is due, or the time is up. With every lookup
                # thread taken, the next is due only once one ends (and says so).
                pause = self._due(key) - now if self._running < LOOKUP_WORKERS else None
                if ends is not None:
                    pause = ends - now if pause is None else min(pause, ends - now)
                self._changed.wait(pause)

    def _due(self, key: tuple[str, int]) -> float:
        """Under the lock: when the host's next lookup may start. LOOKUP_RETRY_S after its newest,
        and twice as long for each more of its lookups still running, so a resolver that does not
        answer is asked ever less often and some lookup threads stay free for later turns (a
        stall of 3.5 s that took all four at 0, 1, 2 and 3 s left none for 20 s: review of
        2026-11-30)."""
        started = self._started.get(key)
        if started is None:
            return float("-inf")
        return started + LOOKUP_RETRY_S * 2 ** max(self._pending.get(key, 0) - 1, 0)

    def _start(self, key: tuple[str, int], now: float) -> None:
        """Under the lock: a lookup of `key`, once it is due and a lookup thread is free."""
        if now < self._due(key) or self._running >= LOOKUP_WORKERS:
            return
        self._running += 1
        self._pending[key] = self._pending.get(key, 0) + 1
        self._started[key] = now
        self._failed.pop(key, None)
        self._lookups.submit(self._look_up, key, now)

    def _look_up(self, key: tuple[str, int], started: float) -> None:
        found: Optional[list[Any]] = None
        failure: Optional[Exception] = None
        try:
            found = socket.getaddrinfo(*key, type=socket.SOCK_STREAM)
        except Exception as e:                  # the resolver's gaierror, or a name it cannot encode
            failure = e
        with self._changed:
            self._running -= 1
            self._pending[key] -= 1
            if found is not None:
                self._known[key] = (_clock(), found)
                self._failed.pop(key, None)
            elif self._started.get(key) == started:
                self._failed[key] = failure
            self._changed.notify_all()


_ADDRESSES = Addresses()


class _Stream(httpcore.NetworkStream):
    """A connection whose every wait is cut to the calling thread's deadline (_time_for)."""

    def __init__(self, inner: httpcore.NetworkStream) -> None:
        self._inner = inner

    def read(self, max_bytes: int, timeout: Optional[float] = None) -> bytes:
        return self._inner.read(max_bytes, _time_for(timeout, httpcore.ReadTimeout))

    def write(self, buffer: bytes, timeout: Optional[float] = None) -> None:
        self._inner.write(buffer, _time_for(timeout, httpcore.WriteTimeout))

    def close(self) -> None:
        self._inner.close()

    def start_tls(self, ssl_context: Any, server_hostname: Optional[str] = None,
                  timeout: Optional[float] = None) -> httpcore.NetworkStream:
        return _Stream(self._inner.start_tls(ssl_context, server_hostname,
                                             _time_for(timeout, httpcore.ConnectTimeout)))

    def get_extra_info(self, info: str) -> Any:
        return self._inner.get_extra_info(info)


class _Backend(httpcore.SyncBackend):
    """Connects to a host's cached addresses (_ADDRESSES), each in turn as socket.create_connection
    does, within the deadline; the TLS handshake still names the host."""

    def connect_tcp(self, host: str, port: int, timeout: Optional[float] = None,
                    local_address: Optional[str] = None,
                    socket_options: Any = None) -> httpcore.NetworkStream:
        if _is_address(host):
            addresses = [host]
        else:
            found = _ADDRESSES.get(host, port, _time_for(timeout, httpcore.ConnectTimeout))
            addresses = [sockaddr[0] for *_, sockaddr in found]
        error: Optional[Exception] = None
        for address in addresses:
            try:
                return _Stream(super().connect_tcp(address, port, _time_for(timeout, httpcore.ConnectTimeout),
                                                   local_address, socket_options))
            except httpcore.ConnectError as e:
                error = e
        raise error or httpcore.ConnectError("the host has no address")


def _is_address(host: str) -> bool:
    try:
        ipaddress.ip_address(host)
        return True
    except ValueError:
        return False


class _Transport(httpx.HTTPTransport):
    """httpx's own transport over a connection pool that connects through _Backend. httpx 0.28
    takes no network backend, so its pool is built again as HTTPTransport builds it (no proxy),
    with this one."""

    def __init__(self, limits: httpx.Limits) -> None:
        super().__init__(limits=limits)
        self._pool = httpcore.ConnectionPool(
            ssl_context=httpx.create_ssl_context(),
            max_connections=limits.max_connections,
            max_keepalive_connections=limits.max_keepalive_connections,
            keepalive_expiry=limits.keepalive_expiry,
            network_backend=_Backend())


def client(max_connections: int, keep_warm_s: float) -> httpx.Client:
    """A client of at most `max_connections` connections, each kept open `keep_warm_s` once idle.
    No redirects: Azure never sends one, and a key must not follow it anywhere else."""
    limits = httpx.Limits(max_connections=max_connections, max_keepalive_connections=max_connections,
                          keepalive_expiry=keep_warm_s)
    return httpx.Client(transport=_Transport(limits), follow_redirects=False)
