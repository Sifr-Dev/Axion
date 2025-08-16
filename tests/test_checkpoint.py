import json
import struct
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_axn1_container_and_tensors():
    path = ROOT / "models" / "tiny_copy.axn"
    assert path.exists(), "committed checkpoint is missing"
    blob = path.read_bytes()
    assert blob[:4] == b"AXN1"
    version, hlen = struct.unpack_from("<II", blob, 4)
    assert version == 1
    header = json.loads(blob[12 : 12 + hlen])
    data_off = struct.unpack_from("<Q", blob, 12 + hlen)[0]
    assert 0 < data_off <= len(blob)

    cfg = header["config"]
    assert cfg == {
        "vocab": 34,
        "d_model": 96,
        "n_layers": 3,
        "n_heads": 4,
        "d_ff": 256,
        "max_seq": 32,
        "rms_eps": 1e-05,
    }
    assert header["format"] == "AXN1"
    assert header["meta"]["acc_fp32"] == 1.0
    assert header["meta"]["acc_int8_sim"] == 1.0

    tensors = {t["name"]: t for t in header["tensors"]}
    assert len(tensors) == 41
    assert "tok_emb" in tensors and "head.weight" in tensors
    assert "head.weight.i8" in tensors and "blk.2.down.weight.i8" in tensors

    for name, t in tensors.items():
        end = data_off + t["offset"] + t["nbytes"]
        assert end <= len(blob), f"{name} runs past EOF"
        n = 1
        for d in t["shape"]:
            n *= d
        if t["dtype"] == "f32":
            assert t["nbytes"] == n * 4
        elif t["dtype"] == "i8":
            assert t["nbytes"] == n
            assert t["scales_nbytes"] == t["shape"][0] * 4
            assert t["zeros_nbytes"] == t["shape"][0] * 4
        else:  # pragma: no cover - format guard
            raise AssertionError(f"unknown dtype {t['dtype']}")


def test_eval_set_is_next_token_shifted():
    data = json.loads((ROOT / "models" / "eval_set.json").read_text())
    assert data["count"] == 1024
    assert len(data["sequences"]) == 1024
    for seq in data["sequences"]:
        tok, lab = seq["tokens"], seq["labels"]
        assert len(tok) == len(lab) == 32
        sep = tok.index(30)
        n = sep - 1
        prefix = tok[1 : 1 + n]
        # SEP row predicts prefix[0]; the next n-1 rows predict the rest.
        assert lab[sep : sep + n] == prefix
        assert lab[sep + n] == 32  # EOS after the copy
        assert all(x == -100 for x in lab[:sep])
        assert all(x == -100 for x in lab[sep + n + 1 :])


def test_training_smoke(tmp_path):
    """The training script must run and emit a loadable AXN1 file."""
    out = tmp_path / "smoke.axn"
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "models" / "train_copy.py"),
            "--steps",
            "5",
            "--batch",
            "8",
            "--d",
            "32",
            "--layers",
            "1",
            "--heads",
            "2",
            "--dff",
            "64",
            "--out",
            str(out),
        ],
        check=True,
        cwd=ROOT,
    )
    blob = out.read_bytes()
    assert blob[:4] == b"AXN1"
    assert out.stat().st_size > 1000
