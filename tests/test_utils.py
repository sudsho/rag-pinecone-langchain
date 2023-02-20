"""tests for utils.load_config and load_env."""
import os
import textwrap

from src.utils import load_config, load_env


def test_load_config_reads_yaml(tmp_path):
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(textwrap.dedent("""
        pinecone:
          index_name: t
          dimension: 8
        chunking:
          chunk_size: 100
          chunk_overlap: 10
    """).strip())
    cfg = load_config(str(cfg_path))
    assert cfg["pinecone"]["index_name"] == "t"
    assert cfg["chunking"]["chunk_size"] == 100


def test_load_env_sets_vars(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text("FOO=bar\n# a comment\nBAZ=qux\n")
    monkeypatch.delenv("FOO", raising=False)
    monkeypatch.delenv("BAZ", raising=False)
    load_env(str(env))
    assert os.environ.get("FOO") == "bar"
    assert os.environ.get("BAZ") == "qux"


def test_load_env_missing_file_is_silent(tmp_path):
    # should not raise even if the file doesn't exist
    load_env(str(tmp_path / "nope.env"))
