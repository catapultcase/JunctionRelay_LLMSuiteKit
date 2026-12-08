import os
import ssl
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


if __name__ == "__main__":
    unittest.main()
