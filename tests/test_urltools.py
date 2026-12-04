import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from urltools import canonical_host, has_path, registered_domain  # noqa: E402


def test_canonical():
    assert canonical_host("https://www.Uni-Mainz.de/") == "uni-mainz.de"
    assert canonical_host("http://login.paypal.com.evil.ru/a?b=1") == "login.paypal.com.evil.ru"


def test_registered_domain():
    assert registered_domain("https://www.voicefmradio.co.uk") == "voicefmradio.co.uk"
    assert registered_domain("https://service-mitld.firebaseapp.com/") == "firebaseapp.com"


def test_has_path():
    assert not has_path("https://www.example.com")
    assert not has_path("https://www.example.com/")
    assert has_path("https://www.example.com/about-us")


if __name__ == "__main__":
    test_canonical(); test_registered_domain(); test_has_path()
    print("all url tests passed")
