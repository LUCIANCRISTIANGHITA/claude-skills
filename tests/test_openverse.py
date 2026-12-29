import contextlib
import email.message
import io
import json
import os
import socket
import sys
import tempfile
import unittest
import urllib.error
import urllib.request
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "plugins", "openverse-audio", "skills",
                                "openverse-audio", "scripts"))
import openverse as ov  # noqa: E402

ID = "0f0f0f0f-1111-2222-3333-444444444444"
MP3 = b"ID3\x04\x00\x00" + b"\x00" * 500
INFO = {"id": ID, "title": "Door slam", "creator": "someone", "license": "by",
        "license_version": "4.0",
        "license_url": "https://creativecommons.org/licenses/by/4.0/",
        "foreign_landing_url": "https://example.org/1", "source": "freesound",
        "attribution": "\"Door slam\" by someone is licensed under CC BY 4.0.",
        "url": "https://cdn.example.org/a.mp3"}


def addresses(*ips):
    return lambda host, port, **kw: [(2, 1, 6, "", (ip, port)) for ip in ips]


class Response(io.BytesIO):
    def __init__(self, body, headers=None):
        super().__init__(body)
        self.headers = headers or {}


class Opener:
    """Stands in for the network: maps URL to bytes, a Response or an exception."""

    def __init__(self, routes):
        self.routes, self.requests = routes, []

    def open(self, request, timeout=None):
        self.requests.append(request)
        answer = self.routes[request.full_url]
        if isinstance(answer, BaseException):
            raise answer
        return answer if isinstance(answer, Response) else Response(answer)


def http_error(code, headers=()):
    message = email.message.Message()
    for key, value in headers:
        message[key] = value
    return urllib.error.HTTPError("https://x", code, "no", message, io.BytesIO())


class Base(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.dir = folder.name
        patcher = mock.patch.object(socket, "getaddrinfo", addresses("93.184.216.34"))
        patcher.start()
        self.addCleanup(patcher.stop)

    def opener(self, info=None, audio=MP3):
        info = info or INFO
        return Opener({ov.API + ID + "/": json.dumps(info).encode(), info["url"]: audio})

    def run_cli(self, *argv, opener=None):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = ov.main(list(argv), opener)
        return code, out.getvalue(), err.getvalue()


class SafetyTests(Base):
    def test_only_https_public_hosts(self):
        ov.check_url("https://example.org/a")
        for url in ("http://example.org/a", "file:///etc/passwd", "ftp://example.org",
                    "https://user:pw@example.org/", "https://", "https://h:99999/"):
            with self.assertRaises(ov.Refused):
                ov.check_url(url)

    def test_private_and_loopback_refused(self):
        for ip in ("127.0.0.1", "10.0.0.5", "192.168.1.1", "169.254.169.254", "0.0.0.0",
                   "100.64.0.1", "224.0.0.1", "::1", "fe80::1", "fd00::1",
                   "::ffff:127.0.0.1"):
            with mock.patch.object(socket, "getaddrinfo", addresses(ip)):
                with self.assertRaises(ov.Refused, msg=ip):
                    ov.check_url("https://example.org/")
        with mock.patch.object(socket, "getaddrinfo",
                               addresses("93.184.216.34", "127.0.0.1")):
            with self.assertRaises(ov.Refused):
                ov.check_url("https://example.org/")

    def test_redirects_are_checked(self):
        handler = ov.CheckedRedirect()
        request = urllib.request.Request("https://example.org/a")
        ok = handler.redirect_request(request, None, 302, "", {}, "https://example.org/b")
        self.assertEqual(ok.full_url, "https://example.org/b")
        with self.assertRaises(ov.Refused):
            handler.redirect_request(request, None, 302, "", {}, "http://example.org/b")
        with mock.patch.object(socket, "getaddrinfo", addresses("127.0.0.1")):
            with self.assertRaises(ov.Refused):
                handler.redirect_request(request, None, 302, "", {}, "https://evil/b")

    def test_connected_address_is_checked(self):
        connection = ov.CheckedConnection("example.org")

        def fake_connect(self):
            self.sock = mock.Mock()
            self.sock.getpeername.return_value = ("127.0.0.1", 443)

        with mock.patch("http.client.HTTPSConnection.connect", fake_connect):
            with self.assertRaises(ov.Refused):
                connection.connect()

    def test_safe_names(self):
        for title in ("../../etc/passwd", "a\\b:c*?", "CON", "con.txt", "", None,
                      "x" * 500, "\u00e9" * 300, "nul .wav", "a\x00b"):
            name = ov.safe_name(title, ID, ".mp3")
            self.assertNotRegex(name, r'[/\\:*?"<>|\x00]')
            self.assertLess(len(name.encode("utf-8")), 200)
            self.assertNotIn(name.split(".")[0].lower(), ov.RESERVED)
            self.assertFalse(name.startswith("."))

    def test_magic_bytes(self):
        good = {MP3: ".mp3", b"RIFF\0\0\0\0WAVEfmt ": ".wav", b"OggS\0\0": ".ogg",
                b"fLaC\0\0": ".flac", b"\xff\xfb\x90\x00": ".mp3",
                b"\xff\xf1\x50\x80": ".aac", b"\0\0\0\x20ftypM4A ": ".m4a"}
        for head, extension in good.items():
            self.assertEqual(ov.audio_type(head), extension)
        for head in (b"<!DOCTYPE html>", b'{"detail":1}', b"RIFF\0\0\0\0AVI ",
                     b"\xff\xfe<\x00", b"\xff\xd8\xff\xe0", b""):
            self.assertIsNone(ov.audio_type(head), head)
        self.assertIsNone(ov.audio_type(MP3, "text/html; charset=utf-8"))


class DownloadTests(Base):
    def test_get_writes_audio_and_record(self):
        code, out, _ = self.run_cli("get", ID, "--out", self.dir, opener=self.opener())
        self.assertEqual(code, 0, out)
        audio = "Door_slam-0f0f0f0f.mp3"
        self.assertEqual(sorted(os.listdir(self.dir)), [audio, audio + ov.SUFFIX])
        with open(os.path.join(self.dir, audio + ov.SUFFIX), encoding="utf-8") as handle:
            record = json.load(handle)
        for key in ov.RECORD_FIELDS + ["sha256", "downloaded"]:
            self.assertTrue(record[key], key)
        self.assertEqual(record["sha256"],
                         ov.sha256_file(os.path.join(self.dir, audio)))

    def test_user_agent(self):
        opener = self.opener()
        self.run_cli("get", ID, "--out", self.dir, opener=opener)
        for request in opener.requests:
            self.assertEqual(request.get_header("User-agent"), ov.AGENT)

    def test_never_overwrites(self):
        for existing in ("Door_slam-0f0f0f0f.mp3", "Door_slam-0f0f0f0f.mp3" + ov.SUFFIX):
            with tempfile.TemporaryDirectory() as out:
                with open(os.path.join(out, existing), "w") as handle:
                    handle.write("mine")
                code, _, err = self.run_cli("get", ID, "--out", out, opener=self.opener())
                self.assertEqual(code, 2)
                self.assertIn("overwrite", err)
                self.assertEqual(os.listdir(out), [existing])
                with open(os.path.join(out, existing)) as handle:
                    self.assertEqual(handle.read(), "mine")

    def fails(self, expected, opener, *extra):
        code, _, err = self.run_cli("get", ID, "--out", self.dir, *extra, opener=opener)
        self.assertEqual(code, 2)
        self.assertIn(expected, err)
        self.assertEqual(os.listdir(self.dir), [])

    def test_rejects_bad_content(self):
        self.fails("not audio", self.opener(audio=b"<html>error</html>"))
        self.fails("cut short",
                   self.opener(audio=Response(MP3, {"Content-Length": "9999"})))
        self.fails("limit", self.opener(audio=MP3 * 3000), "--max-mb", "1")
        self.fails("limit",
                   self.opener(audio=Response(MP3, {"Content-Length": "999999999"})))

    def test_no_licence_or_unsafe_url(self):
        self.fails("no licence", self.opener(dict(INFO, license=None)))
        self.fails("not an https", self.opener(dict(INFO, url="http://example.org/a")))

    def test_bad_id(self):
        code, _, err = self.run_cli("get", "../x", "--out", self.dir, opener=Opener({}))
        self.assertEqual(code, 2)
        self.assertIn("UUID", err)

    def test_refusals(self):
        for status in (401, 403, 429):
            opener = Opener({ov.API + ID + "/": http_error(status,
                                                           [("Retry-After", "3600")])})
            self.fails(str(status), opener)
            self.assertEqual(len(opener.requests), 1)
        code, _, err = self.run_cli(
            "search", "x", opener=Opener({ov.API + "?q=x&page_size=10":
                                          http_error(429, [("Retry-After", "60")])}))
        self.assertIn("Retry-After: 60", err)


class SearchAndCreditsTests(Base):
    def test_search_parameters_and_output(self):
        args = ov.build_parser().parse_args(
            ["search", "door slam", "--commercial", "--modify", "--license", "cc0,by",
             "--length", "short", "--source", "freesound", "--limit", "50"])
        url = ov.search_url(args)
        for part in ("q=door+slam", "license_type=commercial%2Cmodification",
                     "license=cc0%2Cby", "length=short", "source=freesound",
                     "page_size=20"):
            self.assertIn(part, url)
        plain = ov.search_url(ov.build_parser().parse_args(["search", "a"]))
        self.assertNotIn("license", plain)
        item = dict(INFO, license="by-nc-nd", duration=1500, title="Bad\x1b[31m\nname")
        text = ov.format_results({"result_count": 1, "results": [item]})
        self.assertIn("CC BY-NC-ND 4.0", text)
        self.assertIn("NC: not for commercial", text)
        self.assertNotIn("\x1b", text)

    def test_unknown_licence_code(self):
        code, _, _ = self.run_cli("search", "x", "--license", "gpl", opener=Opener({}))
        self.assertEqual(code, 2)

    def add(self, name, licence, body=MP3, record_sha=True, attribution="by X"):
        path = os.path.join(self.dir, name)
        with open(path, "wb") as handle:
            handle.write(body)
        if licence:
            record = dict(INFO, license=licence, attribution=f"{name} {attribution}",
                          sha256=ov.sha256_file(path) if record_sha else "0")
            with open(path + ov.SUFFIX, "w", encoding="utf-8") as handle:
                json.dump(record, handle)

    def test_credits_groups_and_warnings(self):
        for name, licence in (("a.mp3", "by"), ("b.mp3", "by-nc-sa"), ("c.mp3", "cc0"),
                              ("d.mp3", "pdm"), ("e.mp3", "by-nd")):
            self.add(name, licence)
        code, out, _ = self.run_cli("credits", self.dir)
        self.assertEqual(code, 0)
        required, rest = out.split("No credit required:")
        for name in ("a.mp3", "b.mp3", "e.mp3"):
            self.assertIn(name, required)
        self.assertIn("c.mp3", rest)
        self.assertIn("d.mp3: Public Domain Mark", rest)
        for part in ("b.mp3: NC", "b.mp3: SA", "e.mp3: ND"):
            self.assertIn(part, out)

    def test_credits_flags_loose_and_changed_files(self):
        self.add("loose.wav", None)
        self.add("noext", None)
        self.add("edited.mp3", "by", record_sha=False)
        self.add("notes.txt", None, body=b"hello")
        code, out, _ = self.run_cli("credits", self.dir)
        self.assertEqual(code, 1)
        self.assertIn("- loose.wav", out)
        self.assertIn("- noext", out)
        self.assertIn("differs from the downloaded", out)
        self.assertNotIn("notes.txt", out)

    def test_credits_missing_folder(self):
        self.assertEqual(self.run_cli("credits", self.dir + "x")[0], 2)


if __name__ == "__main__":
    unittest.main()
