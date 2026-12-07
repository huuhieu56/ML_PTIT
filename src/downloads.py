"""Download and cache datasets used by experiments."""
from pathlib import Path
from shutil import copyfileobj
import tempfile
from urllib.request import urlopen


def download_cached(url, path):
    """Publish a downloaded asset only after it has fully transferred."""
    if path.is_file():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            with urlopen(url, timeout=60) as response:
                copyfileobj(response, stream)
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
    return path
