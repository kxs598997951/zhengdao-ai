import re
import unittest

from zhengdao import __version__


class VersionTests(unittest.TestCase):
    def test_version_format(self):
        self.assertIsNotNone(re.fullmatch(r"\d+\.\d+\.\d+(?:-dev\.\d+)?", __version__))
