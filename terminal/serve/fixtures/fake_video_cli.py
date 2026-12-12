"""A stand-in sd-cli for serve.test_videos: writes a tiny video at -o and exits."""
import pathlib
import sys

a = sys.argv[1:]
out = pathlib.Path(a[a.index("-o") + 1])
out.write_bytes(b"WEBMDATA")
sys.exit(0)
