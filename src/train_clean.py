
import runpy
import sys
import types

sys.modules["tensorboard.compat.notf"] = types.ModuleType("tensorboard.compat.notf")

script, checkpoint = sys.argv[1:3]
sys.argv = [script, *sys.argv[3:]]
result = runpy.run_path(script, run_name="__main__")

steps = result["global_step"]
if steps != 500_224:
    raise RuntimeError(f"Expected 500224 training steps, got {steps}.")

import torch

torch.save(result["agent"].state_dict(), checkpoint)
print(f"Training steps: {steps}")
print(f"Checkpoint saved: {checkpoint}")
