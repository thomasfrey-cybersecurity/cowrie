# SPDX-FileCopyrightText: 2026 Michel Oosterhof <michel@oosterhof.net>
#
# SPDX-License-Identifier: BSD-3-Clause

# ABOUTME: Tests for cowrie/commands/curl.py, focused on artifact lifecycle.
# ABOUTME: Verifies that a failed download leaves no orphaned temp file behind.

from __future__ import annotations

import os
import tempfile
import unittest
from typing import Any
from unittest import mock

from twisted.internet import defer, error
from twisted.python.failure import Failure
from twisted.web.client import URI, ResponseNeverReceived
from twisted.web.http_headers import Headers

from cowrie.commands.curl import Command_curl, curl_rate_limiter
from cowrie.core.artifact import Artifact
from cowrie.core.config import CowrieConfig
from cowrie.shell.command import HoneyPotCommand
from cowrie.shell.protocol import HoneyPotInteractiveProtocol
from cowrie.test.eventcapture import capture_events
from cowrie.test.fake_server import FakeAvatar, FakeServer
from cowrie.test.fake_transport import FakeTransport

os.environ["COWRIE_HONEYPOT_DATA_PATH"] = "data"
os.environ["COWRIE_SHELL_FILESYSTEM"] = "src/cowrie/data/fs.pickle"


class CurlArtifactCleanupTests(unittest.TestCase):
    """A failed curl download must not leave an orphaned temp file behind."""

    def setUp(self) -> None:
        self.proto = HoneyPotInteractiveProtocol(FakeAvatar(FakeServer()))
        self.tr = FakeTransport("", "31337")
        self.proto.makeConnection(self.tr)
        self.tr.clear()
        self.events = capture_events(self.proto)

        self.tmpdir = tempfile.mkdtemp()
        self._orig_artifact_dir = Artifact.artifactDir
        Artifact.artifactDir = self.tmpdir

    def tearDown(self) -> None:
        Artifact.artifactDir = self._orig_artifact_dir
        self.proto.connectionLost()
        for name in os.listdir(self.tmpdir):
            os.remove(os.path.join(self.tmpdir, name))
        os.rmdir(self.tmpdir)

    def test_malformed_port_does_not_hang(self) -> None:
        # Seen in production: a dropper built HOST=1.2.3.4:3001 and PORT=80
        # separately, producing a host part with a non-numeric port. urlparse's
        # .port raises ValueError rather than returning None.
        self.proto.lineReceived(b"curl -s 'http://1.2.3.4:3001:80/x'; echo rc=$?")
        self.assertIn(
            b"rc=",
            self.tr.value(),
            "shell never resumed: the command hung instead of exiting",
        )

    def test_out_of_range_port_does_not_hang(self) -> None:
        self.proto.lineReceived(b"curl -s 'http://1.2.3.4:99999/x'; echo rc=$?")
        self.assertIn(b"rc=", self.tr.value())

    def test_invalid_ipv6_brackets_do_not_hang(self) -> None:
        # urlparse() itself raises ValueError here, before .port is reached.
        self.proto.lineReceived(b"curl -s 'http://[::1/x'; echo rc=$?")
        self.assertIn(b"rc=", self.tr.value())

    def test_failed_download_removes_temp_artifact(self) -> None:
        # Bypass HoneyPotCommand.__init__: its stdout/stderr wiring needs a
        # running process protocol (self.protocol.pp), which is irrelevant to
        # the artifact lifecycle under test here.
        cmd = Command_curl.__new__(Command_curl)
        cmd.protocol = self.proto
        cmd.errorWritefn = lambda _data: None
        cmd.exit = lambda code=None: None  # type: ignore[method-assign]  # process teardown is unrelated here
        cmd.url = b"http://no.such.host/file"
        cmd.host = "no.such.host"
        cmd.port = 80
        cmd.artifact = Artifact("curl-download")
        temp_filename = cmd.artifact.tempFilename
        self.assertTrue(os.path.exists(temp_filename))

        cmd.error(Failure(error.DNSLookupError()))

        self.assertFalse(
            os.path.exists(temp_filename),
            "failed download left an orphaned temp file behind",
        )
        self.assertEqual(os.listdir(self.tmpdir), [])

    def test_tcp_timeout_reports_connection_timed_out(self) -> None:
        # A TCP connect that times out yields TCPTimedOutError, built by the
        # reactor (so its Failure has no traceback frames). error() must report
        # a curl-style timeout message and exit cleanly, not fall through to the
        # CRITICAL "Unhandled curl error" branch that writes a bare newline
        # (issue #40335).
        cmd = Command_curl.__new__(Command_curl)
        cmd.protocol = self.proto
        writes: list[bytes] = []
        cmd.writefn = lambda data: writes.append(data)
        cmd.errorWritefn = lambda data: writes.append(data)
        cmd.exit = lambda code=None: None  # type: ignore[method-assign]
        cmd.url = b"http://192.0.2.1/file"
        cmd.host = "192.0.2.1"
        cmd.port = 80
        cmd.artifact = Artifact("curl-download")

        cmd.error(Failure(error.TCPTimedOutError()))

        self.assertIn(b"Connection timed out", b"".join(writes))

    def test_missing_host_reports_error_without_crashing(self) -> None:
        # A URL with no host must report an error and stop, not fall through
        # to the download path and crash on the unset self.host.
        self.proto.lineReceived(b"curl http://; echo rc=$?")
        out = self.tr.value()
        self.assertIn(b"curl: (3)", out)
        self.assertIn(b"rc=3", out)

    def test_exit_removes_empty_artifact(self) -> None:
        # An aborted download (CTRL-C, HEAD request, size limit) reaches exit()
        # with an empty artifact; exit() must remove its temp file (#40216).
        cmd = Command_curl.__new__(Command_curl)
        cmd.protocol = self.proto
        cmd.exit_code = 0
        cmd.artifact = Artifact("curl-download")
        temp_filename = cmd.artifact.tempFilename
        self.assertTrue(os.path.exists(temp_filename))
        with mock.patch.object(HoneyPotCommand, "exit"):
            cmd.exit()
        self.assertFalse(
            os.path.exists(temp_filename),
            "early exit left an orphaned temp file behind",
        )

    def test_artifact_close_is_idempotent(self) -> None:
        # The normal path closes the artifact and exit() closes it again.
        artifact = Artifact("curl-download")
        artifact.close()
        artifact.close()  # must not raise on the already-closed file

    def test_embedded_ipv6_url_does_not_hang(self) -> None:
        # An IPv4-embedded IPv6 URL literal such as [::ffff:8.8.8.8] passes the
        # network guard (globally routable), so the download reaches the
        # outbound path. That path is IPv4-only, and the command must report the
        # network failure and exit rather than being orphaned on the cmdstack (a
        # session hang / DoS) until the session times out.
        self.proto.lineReceived(b"curl 'http://[::ffff:8.8.8.8]/'; echo rc=$?")
        out = self.tr.value()
        self.assertIn(
            b"rc=",
            out,
            "shell never resumed: the command hung instead of exiting",
        )
        self.assertIn(b"Network is unreachable", out)

    def test_ipv6_url_reports_network_unreachable(self) -> None:
        # Every IPv6 destination takes the same route as the embedded-IPv4 one
        # above: reported as unreachable, never as an unhandled error.
        self.proto.lineReceived(b"curl 'http://[2606:4700:4700::1111]/x'; echo rc=$?")
        out = self.tr.value()
        self.assertIn(b"curl: (7) Failed to connect to", out)
        self.assertIn(b"Network is unreachable", out)

    def test_late_download_callbacks_after_exit_are_inert(self) -> None:
        # The command can exit while treq is still delivering the body (size
        # limit in collect(), CTRL-C). The late callbacks must not write to the
        # closed artifact, dispatch file_download events for a dead command, or
        # exit again.
        cmd = Command_curl.__new__(Command_curl)
        cmd.protocol = self.proto
        cmd.writefn = lambda _data: None
        cmd.errorWritefn = lambda _data: None
        cmd.exit_code = 0
        cmd.url = b"http://198.51.100.1/binary"
        cmd.host = "198.51.100.1"
        cmd.port = 80
        cmd.artifact = Artifact("curl-download")
        self.proto.cmdstack.append(cmd)

        cmd.artifact.write(b"partial data")
        cmd.exit(130)  # CTRL-C while the transfer is still in flight

        cmd.collect(b"late chunk")
        cmd.collectioncomplete(None)
        cmd.error(Failure(error.ConnectionDone()))

        self.assertEqual(
            [
                ev
                for ev in self.events
                if str(ev.get("eventid", "")).startswith("cowrie.session.file_download")
            ],
            [],
            "late download callbacks reported events for an exited command",
        )


class CurlOutboundBindTests(unittest.TestCase):
    """Downloads must bind to the configured out_addr so they do not leak the
    honeypot's real interface IP (issue #752)."""

    def tearDown(self) -> None:
        CowrieConfig.remove_option("honeypot", "out_addr")

    def _capture_bind_address(self, head_request: bool, verb: str) -> Any:
        """Return the source address the connection curl builds would bind to."""
        cmd = Command_curl.__new__(Command_curl)
        cmd.head_request = head_request

        captured: dict[str, Any] = {}

        def fake_verb(url: str, agent: Any = None, **kwargs: Any) -> Any:
            captured["agent"] = agent
            return defer.succeed(mock.Mock(code=200, headers=Headers()))

        with (
            mock.patch(f"cowrie.core.download.treq.{verb}", fake_verb),
            mock.patch(
                "cowrie.core.download.resolve_allowed",
                lambda _host: defer.succeed("198.51.100.1"),
            ),
        ):
            cmd.treqDownload("http://198.51.100.1/x")

        endpoint = captured["agent"]._endpointFactory.endpointForURI(
            URI.fromBytes(b"http://198.51.100.1/x")
        )
        return endpoint._bindAddress

    def test_get_binds_agent_to_out_addr(self) -> None:
        CowrieConfig.set("honeypot", "out_addr", "127.0.0.1")
        self.assertEqual(
            self._capture_bind_address(head_request=False, verb="get"),
            ("127.0.0.1", 0),
        )

    def test_head_binds_agent_to_out_addr(self) -> None:
        CowrieConfig.set("honeypot", "out_addr", "127.0.0.1")
        self.assertEqual(
            self._capture_bind_address(head_request=True, verb="head"),
            ("127.0.0.1", 0),
        )

    def test_default_bind_is_wildcard(self) -> None:
        self.assertEqual(
            self._capture_bind_address(head_request=False, verb="get"), ("0.0.0.0", 0)
        )


class CurlStdoutOutputTests(unittest.TestCase):
    """curl -o - must stream the fetched body to stdout, like real curl."""

    PROMPT = b"root@unitTest:~# "
    BODY = b"fetched-body-bytes\n"

    def setUp(self) -> None:
        self.proto = HoneyPotInteractiveProtocol(FakeAvatar(FakeServer()))
        self.tr = FakeTransport("", "31337")
        self.proto.makeConnection(self.tr)
        self.tr.clear()
        self.events = capture_events(self.proto)

        self.tmpdir = tempfile.mkdtemp()
        self._orig_artifact_dir = Artifact.artifactDir
        Artifact.artifactDir = self.tmpdir

    def tearDown(self) -> None:
        Artifact.artifactDir = self._orig_artifact_dir
        self.proto.connectionLost()
        for name in os.listdir(self.tmpdir):
            os.remove(os.path.join(self.tmpdir, name))
        os.rmdir(self.tmpdir)

    def _serve(self, line: bytes) -> None:
        """Run a curl line with treq stubbed to deliver BODY for any URL."""
        headers = Headers({b"content-type": [b"text/html"]})
        response = mock.Mock(length=len(self.BODY), code=200, phrase=b"OK")
        response.headers = headers

        def fake_get(url: str, agent: Any = None, **kwargs: Any) -> Any:
            return defer.succeed(response)

        def fake_collect(resp: Any, collector: Any) -> Any:
            collector(self.BODY)
            return defer.succeed(None)

        with (
            mock.patch("cowrie.core.download.treq.get", fake_get),
            mock.patch("cowrie.commands.curl.collect_body", fake_collect),
        ):
            self.proto.lineReceived(line)

    def test_dash_output_streams_body_to_stdout(self) -> None:
        self._serve(b"curl -s -o - http://8.8.8.8/page\n")
        self.assertEqual(self.tr.value(), self.BODY + self.PROMPT)

    def test_dash_output_creates_no_honeyfs_file(self) -> None:
        self._serve(b"curl -s -o - http://8.8.8.8/page\n")
        self.assertFalse(self.proto.fs.exists("/root/-"))

    def test_substitution_captures_dash_output_body(self) -> None:
        self._serve(b"echo got:$(curl -s -o - http://8.8.8.8/page)\n")
        self.assertEqual(self.tr.value(), b"got:fetched-body-bytes\n" + self.PROMPT)


class CurlOptionTests(unittest.TestCase):
    """-m and --connect-timeout take a value; -f, -S and -k are known."""

    PROMPT = b"root@unitTest:~# "
    BODY = b"fetched-body-bytes\n"

    def setUp(self) -> None:
        self.proto = HoneyPotInteractiveProtocol(FakeAvatar(FakeServer()))
        self.tr = FakeTransport("", "31337")
        self.proto.makeConnection(self.tr)
        self.tr.clear()

        self.tmpdir = tempfile.mkdtemp()
        self._orig_artifact_dir = Artifact.artifactDir
        Artifact.artifactDir = self.tmpdir

    def tearDown(self) -> None:
        Artifact.artifactDir = self._orig_artifact_dir
        self.proto.connectionLost()
        for name in os.listdir(self.tmpdir):
            os.remove(os.path.join(self.tmpdir, name))
        os.rmdir(self.tmpdir)

    def _fetched(self, line: bytes, code: int = 200) -> list[str]:
        """Run a curl line with treq stubbed; return the URLs it asked for.
        The time each request waits for its reply goes to self.timeouts."""
        urls: list[str] = []
        self.timeouts: list[float] = []
        headers = Headers({b"content-type": [b"text/html"]})
        response = mock.Mock(length=len(self.BODY), code=code, phrase=b"")
        response.headers = headers

        def fake_get(url: str, agent: Any = None, **kwargs: Any) -> Any:
            urls.append(url)
            self.timeouts.append(kwargs["timeout"])
            return defer.succeed(response)

        def fake_collect(resp: Any, collector: Any) -> Any:
            collector(self.BODY)
            return defer.succeed(None)

        with (
            mock.patch("cowrie.core.download.treq.get", fake_get),
            mock.patch("cowrie.commands.curl.collect_body", fake_collect),
            mock.patch.object(curl_rate_limiter, "check", return_value=True),
            mock.patch("cowrie.commands.curl.abort_body", lambda response: None),
        ):
            self.proto.lineReceived(line)
        return urls

    def test_max_time_value_is_not_the_url(self) -> None:
        urls = self._fetched(b"curl -s -m 20 -o /tmp/.wi http://8.8.8.8/bin/wi.sh\n")
        self.assertEqual(urls, ["http://8.8.8.8/bin/wi.sh"])
        self.assertEqual(self.tr.value(), self.PROMPT)
        self.assertTrue(self.proto.fs.exists("/tmp/.wi"))

    def test_max_time_sets_the_wait_for_the_reply(self) -> None:
        self._fetched(b"curl -s -m 20 -o /tmp/.wi http://8.8.8.8/bin/wi.sh\n")
        self.assertEqual(self.timeouts, [20])
        self._fetched(b"curl -s --max-time 600 http://8.8.8.8/page\n")
        self.assertEqual(self.timeouts, [60])
        self._fetched(b"curl -s --connect-timeout 5 http://8.8.8.8/page\n")
        self.assertEqual(self.timeouts, [10])

    def test_long_timeouts_take_a_value(self) -> None:
        urls = self._fetched(
            b"curl -s --max-time 20 --connect-timeout 5 http://8.8.8.8/page\n"
        )
        self.assertEqual(urls, ["http://8.8.8.8/page"])
        self.assertEqual(self.tr.value(), self.BODY + self.PROMPT)

    def test_max_time_without_a_value(self) -> None:
        urls = self._fetched(b"curl -m; echo rc=$?\n")
        self.assertEqual(urls, [])
        self.assertEqual(
            self.tr.value(),
            b"curl: option -m: requires parameter\n"
            b"curl: try 'curl --help' or 'curl --manual' for more information\n"
            b"rc=2\n" + self.PROMPT,
        )

    def test_fail_silent_show_error_location(self) -> None:
        urls = self._fetched(b"curl -fsSL http://8.8.8.8/page\n")
        self.assertEqual(urls, ["http://8.8.8.8/page"])
        self.assertEqual(self.tr.value(), self.BODY + self.PROMPT)

    def test_insecure_is_accepted(self) -> None:
        self._fetched(b"curl -sk http://8.8.8.8/page\n")
        self.assertEqual(self.tr.value(), self.BODY + self.PROMPT)

    def test_fail_on_http_error_reports_and_writes_no_body(self) -> None:
        self._fetched(b"curl -fsSL http://8.8.8.8/missing; echo rc=$?\n", code=404)
        self.assertEqual(
            self.tr.value(),
            b"curl: (22) The requested URL returned error: 404\nrc=22\n" + self.PROMPT,
        )

    def test_fail_on_http_error_is_silent_with_s(self) -> None:
        self._fetched(b"curl -fs http://8.8.8.8/missing; echo rc=$?\n", code=404)
        self.assertEqual(self.tr.value(), b"rc=22\n" + self.PROMPT)

    def test_fail_on_http_error_creates_no_file(self) -> None:
        self._fetched(b"curl -fsSL -o /tmp/f http://8.8.8.8/missing\n", code=404)
        self.assertFalse(self.proto.fs.exists("/tmp/f"))

    def test_http_error_without_fail_writes_the_body(self) -> None:
        self._fetched(b"curl -s http://8.8.8.8/missing; echo rc=$?\n", code=404)
        self.assertEqual(self.tr.value(), self.BODY + b"rc=0\n" + self.PROMPT)


class CurlEmptyReplyTests(unittest.TestCase):
    """A server that closes the connection without a reply: curl error 52."""

    def setUp(self) -> None:
        self.proto = HoneyPotInteractiveProtocol(FakeAvatar(FakeServer()))
        self.tr = FakeTransport("", "31337")
        self.proto.makeConnection(self.tr)
        self.tr.clear()

    def tearDown(self) -> None:
        self.proto.connectionLost()

    def _run(self, line: bytes) -> bytes:
        def fake_get(url: str, agent: Any = None, **kwargs: Any) -> Any:
            return defer.fail(ResponseNeverReceived([Failure(error.ConnectionDone())]))

        with (
            mock.patch("cowrie.core.download.treq.get", fake_get),
            mock.patch.object(curl_rate_limiter, "check", return_value=True),
        ):
            self.proto.lineReceived(line)
        value: bytes = self.tr.value()
        return value

    def test_empty_reply_is_reported(self) -> None:
        self.assertEqual(
            self._run(b"curl -o /tmp/e http://8.8.8.8/x; echo rc=$?\n"),
            b"curl: (52) Empty reply from server\nrc=52\nroot@unitTest:~# ",
        )
        self.assertFalse(self.proto.fs.exists("/tmp/e"))

    def test_empty_reply_is_silent_with_s(self) -> None:
        self.assertEqual(
            self._run(b"curl -s -o /tmp/e http://8.8.8.8/x; echo rc=$?\n"),
            b"rc=52\nroot@unitTest:~# ",
        )

    def test_empty_reply_is_shown_with_s_and_show_error(self) -> None:
        self.assertEqual(
            self._run(b"curl -sS -o /tmp/e http://8.8.8.8/x; echo rc=$?\n"),
            b"curl: (52) Empty reply from server\nrc=52\nroot@unitTest:~# ",
        )
