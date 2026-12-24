"""reflex.npz -> a small safetensors file the engine can load on its own (for trying a net before it goes into the model)."""
import sys
import numpy as np
from safetensors.numpy import save_file
z = np.load(sys.argv[1])
save_file({f"reflex.{a}{i}": z[f"pi{k}.{n}"].astype(np.float32).copy() for i, k in enumerate((0, 2, 4)) for a, n in (("w", "weight"), ("b", "bias"))}, sys.argv[2])
