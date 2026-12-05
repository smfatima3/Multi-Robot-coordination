"""Verify the warehouse radio on real inputs plus a synthetic admitted-message control."""
import json
from pathlib import Path
from unittest.mock import patch

import gymnasium as gym
import numpy as np
import rware
import torch
from rware.warehouse import ObservationType, RewardType

from native_radio import LAYER_NAMES, NativeRadio, extract_contexts, l2_clip


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    env = gym.make("rware-small-4ag-v2", observation_type=ObservationType.DICT,
                   reward_type=RewardType.GLOBAL, sensor_range=2, request_queue_size=4,
                   normalised_coordinates=False, msg_bits=0, disable_env_checker=True)
    checkpoints = []
    try:
        obs, _ = env.reset(seed=804709)
        shape = env.unwrapped.grid_size
        racks = {(int(x),int(y)) for y,x in np.argwhere(~env.unwrapped.highways.astype(bool))}
        for seed in range(6201,6209):
            radio = NativeRadio(seed, 7180021+seed)
            contexts = extract_contexts(obs, 0, shape)
            inputs = {k:torch.from_numpy(v)[None] for k,v in contexts.items()}
            noise = {k:radio.noise[0,i][None] for i,k in enumerate(LAYER_NAMES)}
            reference = radio.model(inputs, radio.weights, radio.rho, True, radio.weights, noise_eps=noise)
            outputs, edges = radio.step(obs, 0, shape, racks)
            assert edges == reference["group_mask"].sum().item()//2 == 0
            assert outputs == [set() for _ in range(4)]
            checkpoints.append(radio.checkpoint_sha256)
        # Exercise the positive branch using a constructed released vector.
        # The forced signal is solely a software test, separate from private rollouts.
        x,y = min(racks)
        height,width = shape
        state = torch.tensor([x/(width-1), y/(height-1), 0, 1, 0, 0, 0, 0],dtype=torch.float32)[None,:]
        embedding = l2_clip(radio.model.encoders["individual"](state), 1)
        hypothetical = {k:torch.ones(1,4,32) for k in LAYER_NAMES}
        hypothetical["individual"] = embedding.expand(1,4,32)
        with patch.object(radio.model,"privatize_messages",return_value=hypothetical):
            outputs, edges = radio.step(obs, 1/500, shape, racks)
        assert edges == 6 and outputs == [{(x,y)} for _ in range(4)]
    finally:
        env.close()
    result = {"checkpoint_sha256":checkpoints,"real_observation_parity_cases":len(checkpoints),
              "all_eight_native_model_masks_empty":True,"synthetic_decoder_test_edges":edges,
              "synthetic_decoder_expected_public_rack":[x,y],"synthetic_decoder_matched_four_receivers":True,
              "grid_shape_height_width":list(shape),"episode_sender_epsilon":20,"episode_sender_delta":1e-5,
              "release_count":500,"rho_per_sender_release":radio.rho,
              "frozen_interface":"Closest public self-state template to admitted native individual aggregate; absent report for no admission."}
    dest = Path(__file__).with_name("native_radio_check.json")
    dest.write_text(json.dumps(result,indent=2),encoding="utf8")
    print(dest)


if __name__ == "__main__":
    main()
