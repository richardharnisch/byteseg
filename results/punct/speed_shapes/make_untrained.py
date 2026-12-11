"""Untrained hash-student checkpoints for a speed check of the D45 lead 5
shape (depth with the hashed table). Speed does not depend on the weights;
nothing here is trained or evaluated for accuracy."""
import sys
from pathlib import Path

sys.path.insert(0, "/home/richard/sat-cascade/src")
from microsplit import byte_student as bs  # noqa: E402

OUT = Path(sys.argv[1])
SHAPES = {
    "speed-hash-7x96": (96, [1, 2, 4, 8, 16, 32, 64]),
    "speed-hash-11x76": (76, [1, 2, 4, 8, 16, 32, 64, 1, 2, 4, 8]),
    "speed-hash-11x80": (80, [1, 2, 4, 8, 16, 32, 64, 1, 2, 4, 8]),
}
for name, (w, dil) in SHAPES.items():
    cfg = bs.ByteStudentConfig.from_dict({
        "name": name, "dim": 16, "width": w, "dilations": dil,
        "variant": "hash", "hash_orders": [3, 4, 6, 8],
        "hash_buckets": 1048576, "hash_dim": 16, "threshold": 0.5})
    model = bs.build_model(cfg, seed=0)
    macs = 3 * w * w * len(dil) + 2 * 16 * w + w
    d = OUT / name
    d.mkdir(parents=True, exist_ok=True)
    bs.save_checkpoint(model, cfg, d / "best.pt", threshold=0.5)
    print(name, "width", w, "blocks", len(dil), "MACs/byte", macs,
          "receptive field", model.receptive_field())
