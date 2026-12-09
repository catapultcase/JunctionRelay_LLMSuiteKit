import os
import shutil
import ssl
import subprocess
import tempfile
import unittest
from unittest import mock

import jrsuite


def fake_expanduser_for(tmp):
    def _expand(path):
        if path.startswith("~"):
            return os.path.join(tmp, path[1:].lstrip("/"))
        return path
    return _expand


def write_bundle(path):
    with open(path, "w") as f:
        f.write("not-a-real-bundle")


def cert_env_without_defaults():
    env = dict(os.environ)
    env.pop("SSL_CERT_FILE", None)
    env.pop("SSL_CERT_DIR", None)
    return mock.patch.dict(os.environ, env, clear=True)


def first_certificate_pem():
    paths = ssl.get_default_verify_paths()
    if paths.openssl_cafile and os.path.isfile(paths.openssl_cafile):
        with open(paths.openssl_cafile) as f:
            text = f.read()
        start = text.find("-----BEGIN CERTIFICATE-----")
        if start != -1:
            end = text.find("-----END CERTIFICATE-----", start)
            if end != -1:
                return text[start:end + len("-----END CERTIFICATE-----")] + "\n"
    with cert_env_without_defaults():
        certs = ssl.create_default_context().get_ca_certs(binary_form=True)
    return ssl.DER_cert_to_PEM_cert(certs[0])


class TestJrSslContext(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.house = os.path.join(self.tmp, ".config", "house-certs.pem")
        self.general = os.path.join(self.tmp, "general.pem")
        os.makedirs(os.path.dirname(self.house))

    def house_present(self):
        write_bundle(self.house)

    def general_present(self):
        write_bundle(self.general)

    def test_house_bundle_loaded_even_when_ssl_cert_file_set(self):
        self.house_present()
        self.general_present()
        with mock.patch.dict(os.environ, {"SSL_CERT_FILE": self.general}), \
             mock.patch("os.path.expanduser", fake_expanduser_for(self.tmp)), \
             mock.patch.object(ssl.SSLContext, "load_verify_locations") as record:
            ctx = jrsuite.jr_ssl_context()
        paths = [call.args[0] for call in record.call_args_list]
        self.assertIsInstance(ctx, ssl.SSLContext)
        self.assertIn(self.house, paths)
        self.assertIn(self.general, paths)

    def test_system_roots_kept_and_ssl_cert_file_is_additive(self):
        self.house_present()
        self.general_present()
        with mock.patch.dict(os.environ, {"SSL_CERT_FILE": self.general}), \
             mock.patch("os.path.expanduser", fake_expanduser_for(self.tmp)), \
             mock.patch("ssl.create_default_context") as create:
            ctx = jrsuite.jr_ssl_context()
        self.assertTrue(create.called)
        self.assertIs(ctx, create.return_value)
        paths = [call.args[0] for call in ctx.load_verify_locations.call_args_list]
        self.assertIn(self.house, paths)
        self.assertIn(self.general, paths)

    def test_bundle_set_after_import_is_honoured(self):
        self.general_present()
        self.house_present()
        with mock.patch.dict(os.environ, {"SSL_CERT_FILE": self.general}), \
             mock.patch("os.path.expanduser", fake_expanduser_for(self.tmp)), \
             mock.patch.object(ssl.SSLContext, "load_verify_locations") as record:
            ctx = jrsuite.jr_ssl_context()
        self.assertIsInstance(ctx, ssl.SSLContext)
        paths = [call.args[0] for call in record.call_args_list]
        self.assertIn(self.general, paths)

    def test_missing_bundle_path_is_skipped(self):
        with mock.patch.dict(os.environ, {"SSL_CERT_FILE": os.path.join(self.tmp, "nope.pem")}), \
             mock.patch("os.path.expanduser", fake_expanduser_for(self.tmp)):
            ctx = jrsuite.jr_ssl_context()
        self.assertIsInstance(ctx, ssl.SSLContext)

    def baseline_system_roots(self):
        with cert_env_without_defaults():
            base = ssl.create_default_context().cert_store_stats()["x509_ca"]
        if base < 2:
            self.fail(f"test needs a machine with system roots (found {base})")
        return base

    def write_cert_bundle(self, path, pem):
        with open(path, "w") as f:
            f.write(pem)

    def test_system_roots_survive_ssl_cert_file_real_store(self):
        base = self.baseline_system_roots()
        self.write_cert_bundle(self.general, first_certificate_pem())
        with mock.patch.dict(os.environ, {"SSL_CERT_FILE": self.general}), \
             mock.patch("os.path.expanduser", fake_expanduser_for(self.tmp)):
            ctx = jrsuite.jr_ssl_context()
        self.assertGreaterEqual(ctx.cert_store_stats()["x509_ca"], base)

    def test_house_and_ssl_cert_file_add_to_system_roots(self):
        base = self.baseline_system_roots()
        self.write_cert_bundle(self.general, first_certificate_pem())
        if not shutil.which("openssl"):
            self.fail("test needs openssl")
        key = os.path.join(self.tmp, "house-key.pem")
        subprocess.run(
            ["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes",
             "-subj", "/CN=jrsuite-test-house", "-days", "1",
             "-keyout", key, "-out", self.house],
            check=True, capture_output=True)
        with mock.patch.dict(os.environ, {"SSL_CERT_FILE": self.general}), \
             mock.patch("os.path.expanduser", fake_expanduser_for(self.tmp)):
            ctx = jrsuite.jr_ssl_context()
        self.assertGreaterEqual(ctx.cert_store_stats()["x509_ca"], base + 1)


if __name__ == "__main__":
    unittest.main()
