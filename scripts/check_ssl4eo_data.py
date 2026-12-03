import torch
from src.data import get_dataset, load_eurosat

default = get_dataset("train", "all", 10, 1)
zscore = get_dataset("train", "all", 10, 1, preset="ssl4eo_zscore")
div10k = get_dataset("train", "all", 10, 1, preset="ssl4eo_div10k")

d, label_d = default[0]
z, label_z = zscore[0]
v, label_v = div10k[0]

assert label_d == label_z == label_v              # same image, same label
assert z.shape == v.shape == (13, 64, 64)

# B8A moves from position 12 to 8; B09 from 8 to 9; B01-B08 stay put
assert torch.equal(z[8], d[12])
assert torch.equal(z[9], d[8])
assert torch.equal(z[:8], d[:8])

# div10k: B8A at position 8 equals raw B8A / 10000
raw_index = default.dataset.indices[0]
raw = load_eurosat("train")[raw_index]["image"].float()
assert torch.allclose(v[8], raw[12] / 10000)

print("ssl4eo presets: PASSED")