"""Resolution and (optional) download of the InstantSurfer model/atlas data.

The runtime needs the ~1.7 GB ``data_v1.0`` directory (model weights, fsaverage,
atlases, and lookup tables). Because this is far too large to ship inside a wheel,
it is located at run time via the following resolution order:

    1. an explicit ``--data-dir`` passed on the command line,
    2. the ``INSTANTSURFER_DATA_DIR`` environment variable,
    3. a per-user cache directory (``~/.cache/instantsurfer/<DATA_VERSION>``),
       downloading and extracting the archive from ``DATA_URL`` on first use.
"""

import hashlib
import os
import tarfile
import tempfile
import urllib.request

# Name of the data directory / cache subdirectory.
DATA_VERSION = "data_v1.0"

# URL of a single .tar.gz archive whose top-level directory is ``data_v1.0``,
# and the SHA256 of that exact archive. Used for download-on-first-use into the
# cache dir. If DATA_URL is emptied, the package still works when pointed at a
# local copy via --data-dir or the INSTANTSURFER_DATA_DIR environment variable.
DATA_URL = "https://huggingface.co/oulapu/InstantSurfer/resolve/v1.0/data_v1.0.tar.gz"
DATA_SHA256 = "da62b6e21b5e795f14148dbb1de21c7dda6f00d945017f751eaa3fb5e55a1ebc"

# Subdirectories we expect to find inside a valid data directory.
_EXPECTED_SUBDIRS = ("fsaverage", "models", "np", "misc")


def _cache_dir():
    """Return the default per-user cache directory for the data."""
    base = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
    return os.path.join(base, "instantsurfer", DATA_VERSION)


def _is_valid_data_dir(path):
    return all(os.path.isdir(os.path.join(path, sub)) for sub in _EXPECTED_SUBDIRS)


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _download_and_extract(dest_dir):
    """Download the data archive from ``DATA_URL`` and extract it into ``dest_dir``."""
    if not DATA_URL:
        raise RuntimeError(
            "InstantSurfer data was not found and no download URL is configured.\n"
            "Point the tool at a local copy of the data with --data-dir /path/to/"
            + DATA_VERSION
            + " or by setting the INSTANTSURFER_DATA_DIR environment variable."
        )

    parent = os.path.dirname(os.path.abspath(dest_dir))
    os.makedirs(parent, exist_ok=True)

    print("Downloading InstantSurfer data from " + DATA_URL + " (this is large; one-time only)")
    fd, archive_path = tempfile.mkstemp(suffix=".tar.gz", dir=parent)
    os.close(fd)
    try:
        urllib.request.urlretrieve(DATA_URL, archive_path)

        if DATA_SHA256:
            actual = _sha256(archive_path)
            if actual != DATA_SHA256:
                raise RuntimeError(
                    "Downloaded data archive failed checksum verification "
                    "(expected " + DATA_SHA256 + ", got " + actual + ")."
                )

        print("Extracting data archive to " + parent)
        with tarfile.open(archive_path, "r:gz") as tar:
            # filter='data' hardens extraction against path traversal (Python 3.12+);
            # it is not accepted on 3.9-3.11, where we fall back to a plain extract.
            try:
                tar.extractall(parent, filter='data')
            except TypeError:
                tar.extractall(parent)
    finally:
        if os.path.isfile(archive_path):
            os.remove(archive_path)

    if not _is_valid_data_dir(dest_dir):
        raise RuntimeError(
            "Data archive was downloaded and extracted but " + dest_dir
            + " is missing expected subdirectories " + str(_EXPECTED_SUBDIRS) + "."
        )


def get_data_dir(cli_data_dir=None):
    """Resolve the InstantSurfer data directory, downloading it on first use if needed.

    Parameters
    ----------
    cli_data_dir : str or None
        Value of the ``--data-dir`` command line flag, if provided.

    Returns
    -------
    str
        Absolute path to a validated ``data_v1.0`` directory.
    """
    # 1. explicit --data-dir
    if cli_data_dir:
        path = os.path.abspath(os.path.expanduser(cli_data_dir))
        if not _is_valid_data_dir(path):
            raise RuntimeError(
                "--data-dir " + path + " does not look like a valid InstantSurfer data "
                "directory (expected subdirectories " + str(_EXPECTED_SUBDIRS) + ")."
            )
        return path

    # 2. environment variable
    env_dir = os.environ.get("INSTANTSURFER_DATA_DIR")
    if env_dir:
        path = os.path.abspath(os.path.expanduser(env_dir))
        if not _is_valid_data_dir(path):
            raise RuntimeError(
                "INSTANTSURFER_DATA_DIR=" + path + " does not look like a valid InstantSurfer "
                "data directory (expected subdirectories " + str(_EXPECTED_SUBDIRS) + ")."
            )
        return path

    # 3. cache directory, downloading if necessary
    cache = _cache_dir()
    if not _is_valid_data_dir(cache):
        _download_and_extract(cache)
    return cache
