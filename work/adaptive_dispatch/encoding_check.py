"""Check public reparameterization against the unmodified V8 Gaussian privacy function."""
import json
import math
from pathlib import Path

import torch
import yaml

from run import HERE, SRC, D, per_release_rho_from_window_epsilon
from icra_privacy.model import HierarchicalActorCritic


def main():
    torch.set_num_threads(1)
    torch.manual_seed(66013)
    cfg = yaml.safe_load((SRC.parent / "configs/base.yaml").read_text())
    model = HierarchicalActorCritic({"global":8,"zone":12,"individual":8},5,cfg).double().eval()
    # Randomized algebra check uses clipped vectors, independent of how a policy produced them.
    count = 1024
    fields = model.layer_names
    dims = (count,4,32)
    x = model.clipped_messages({l:torch.randn(dims,dtype=torch.float64) for l in fields})
    z = {l:torch.randn_like(x[l]) for l in fields}
    f = .01 + torch.rand(count,3,dtype=torch.float64)
    f = f / f.sum(-1,keepdim=True)
    max_error = 0.
    for epsilon in D["epsilon_values"]:
        for W in D["calibration_release_counts"]:
            rho = per_release_rho_from_window_epsilon(epsilon,D["delta"],W)
            y = model.privatize_messages(x,z,f,rho,True)
            encoded = []
            for i,layer in enumerate(fields):
                scale = torch.sqrt(f[:,i,None,None]) / model.clip_norms[layer]
                normalized = scale * x[layer]
                encoded.append(normalized)
                released = normalized + math.sqrt(2/rho)*z[layer]
                decode = released / scale
                torch.testing.assert_close(decode,y[layer],rtol=1e-12,atol=1e-11)
                max_error = max(max_error,float((decode-y[layer]).abs().max()))
            norm = torch.cat(encoded,-1).norm(dim=-1)
            assert float(norm.max()) <= 1.+1e-12
    receipt = dict(allocations=count, budgets=D["epsilon_values"], calibrations=D["calibration_release_counts"],
                   method="same noise on each coordinate; float64 V8 privatize_messages vs joint isotropic mechanism",
                   maximum_absolute_numeric_difference=max_error,
                   scalar_comparisons=count*4*3*32*len(D["epsilon_values"])*len(D["calibration_release_counts"]))
    (HERE/"encoding_receipt.json").write_text(json.dumps(receipt,indent=2))
    print(receipt)


if __name__ == "__main__":
    main()
