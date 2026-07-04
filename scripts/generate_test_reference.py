# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Generate JAX fp32 reference data for MLX bit-level parity tests.

Runs the JAX depthformer model with compute_dtype=float32, captures
intermediate values (temporal_inputs, temporal_outputs, depth_logits,
depth_samples for all 16 RVQ iterations), and saves them as .npy files
in tests/testdata/.

The MLX test (test_bitlevel_parity.py) uses these golden references to
verify that the MLX implementation produces matching results. For the
depth decoder, the test uses "teacher forcing" — feeding JAX's sampled
tokens back as input at each RVQ step — so that logits can be compared
deterministically across all 16 iterations.

Usage:
  python scripts/generate_test_reference.py
  python scripts/generate_test_reference.py --model=mrt2_small
  python scripts/generate_test_reference.py --model=mrt2_base

Prerequisites:
  - JAX and sequence-layers (JAX backend) must be installed
  - The checkpoint file must exist at the expected path
"""

import argparse
import jax
from jax import numpy as jnp, random
import safetensors.flax as safetensors_flax
import flax.traverse_util as flaxtu
import numpy as np
import magenta_rt  # noqa: F401 — activates vendored sequence_layers
import sequence_layers.jax as sl

from pathlib import Path
from magenta_rt.jax import model, system, spectrostream
from magenta_rt import paths

REPO_ROOT = Path(__file__).resolve().parent.parent

# ---------------------------------------------------------------------------
# Constants — must match test_bitlevel_parity.py
# ---------------------------------------------------------------------------
_MUSICCOCA = [660, 1016, 295, 206, 857, 841, 391, 857, 619, 70, 401, 22]
_NOTES = [0] * 127 + [1]
_DRUMS = [-1]
_CFG_CONDITIONING = [4, 4, 4]
NUM_RESERVED_TOKENS = 7  # system.NUM_RESERVED_TOKENS(6) + 1 dropout


class TinyV1v5(model.MagentaRT2ModelBase):
  """Miniature V1v5 matching the MLX test's TinyV1v5.

  Must stay in sync with tests/test_bitlevel_parity.py::TinyV1v5.
  """
  encoder_size = model.ModelSpec(
      num_layers=2, model_dims=128, hidden_dims=512,
      num_heads=2, dim_per_head=64, ffn_use_gated_activation=False,
  )
  decoder_temporal_size = model.ModelSpec(
      num_layers=2, model_dims=128, hidden_dims=512,
      num_heads=2, dim_per_head=64, ffn_use_gated_activation=False,
  )
  decoder_depth_size = model.ModelSpec(
      num_layers=2, model_dims=64, hidden_dims=256,
      num_heads=2, dim_per_head=32, ffn_use_gated_activation=False,
  )


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Generate JAX reference data for MLX parity testing.")
    parser.add_argument(
        "--model", default="mrt2_small", choices=["mrt2_small", "mrt2_base"],
        help="Model variant to generate full references for (default: mrt2_small)."
    )
    parser.add_argument("--mock", action="store_true", help="Generate reference data using the lightweight mock TinyV1v5 model instead of production checkpoints.")
    parser.add_argument("--spectrostream", action="store_true", help="Generate SpectroStream JAX references too.")
    args = parser.parse_args()
    args.full = not args.mock

    print("GPUs Available:", jax.devices())
    outdir = REPO_ROOT / 'tests' / 'testdata'
    outdir.mkdir(exist_ok=True)

    if args.full:
        print(f"Generating FULL model references ({args.model}) using production checkpoint...")
        checkpoint_name = f"{args.model}.safetensors"
        checkpoint_path = paths.resolve_checkpoint(checkpoint_name)
        if not checkpoint_path.exists():
            raise FileNotFoundError(
                f"Production checkpoint not found at {checkpoint_path}. "
                f"Please run 'mrt checkpoints download' for {args.model} first."
            )
        model_cls = model.get_model_class(args.model)
        exp = model_cls()
        exp.compute_dtype = jnp.float32
    else:
        print("Generating in-memory MOCK model references...")
        exp = TinyV1v5()
        exp.compute_dtype = jnp.float32


    depthformer_config = exp.depthformer_config()
    rvq_truncation = exp.spectrostream.rvq_truncation_level
    spectrostream_config = (
        spectrostream.stft_spectrostream_40ms_generic_48khz_stereo_config(
            rvq_truncation_level=rvq_truncation, use_unique_codes=False,
        )
    )
    mrt_system = system.MagentaRT2Sampler.Config(
        depthformer=depthformer_config, spectrostream=spectrostream_config,
    ).make()


    rngs = {"params": random.PRNGKey(42), "random": random.PRNGKey(0)}
    input_channel_spec = jax.ShapeDtypeStruct(
        [len(_MUSICCOCA) + len(_NOTES) + len(_DRUMS) + len(_CFG_CONDITIONING)],
        jnp.int32,
    )

    cond_tokens = (
        np.concatenate(
            [_MUSICCOCA, _NOTES, _DRUMS, _CFG_CONDITIONING], axis=0
        )
        + NUM_RESERVED_TOKENS
    )
    block = sl.Sequence.from_values(
        cond_tokens.reshape(1, 1, -1).astype(np.int32)
    )
    constants = {
        "temperature": jnp.array([1.3]),
        "top_k": jnp.array([40]),
    }

    if args.full:
        print(f"Loading production weights from: {checkpoint_path}")
        flat_params = safetensors_flax.load_file(str(checkpoint_path))
        unflattened = flaxtu.unflatten_dict({tuple(k.split('/')): v for k, v in flat_params.items()})
        all_params = unflattened['params']
    else:
        # Initialize with random weights.
        all_params = mrt_system.init(
            rngs, 1, input_channel_spec, block, training=False, constants=constants,
            method=mrt_system.init_sampler
        )['params']
        print(f"Initialized model with random params (seed=42)")

        from flax.core.meta import unbox
        flat_params = {'params/' + '/'.join(k): unbox(v) for k, v in flaxtu.flatten_dict(all_params).items()}
        safetensors_flax.save_file(flat_params, str(outdir / 'random_checkpoint.safetensors'))
        print(f"Saved random checkpoint to {outdir / 'random_checkpoint.safetensors'}")

    def _init_state(params, constants):
        return mrt_system.apply(
            {'params': params}, 1, input_channel_spec,
            constants=constants, training=False, rngs=rngs,
            method=mrt_system.get_initial_state,
        )

    def _streaming_step(params, x, constants, state):
        return mrt_system.apply(
            {'params': params}, x=x, state=state,
            constants=constants, training=False, rngs=rngs,
            method=mrt_system.step_with_emits,
            capture_intermediates=True,
        )

    # Run one step.
    state = _init_state(all_params, constants)
    (y, state, _), intermediates = _streaming_step(
        all_params, block, constants, state
    )

    decoder_intermediates = intermediates['intermediates']['depthformer']['decoder']

    # Temporal intermediates.
    temporal_inputs = jax.device_get(decoder_intermediates['temporal_inputs'][0])
    temporal_outputs = jax.device_get(decoder_intermediates['temporal_outputs'][0])
    
    suffix = "_full" if (args.full and args.model == "mrt2_base") else ""
    
    np.save(outdir / f'jax_fp32{suffix}_step1_temporal_inputs.npy', temporal_inputs)
    np.save(outdir / f'jax_fp32{suffix}_step1_temporal_outputs.npy', temporal_outputs)
    print(f"temporal_inputs:  shape={temporal_inputs.shape}, dtype={temporal_inputs.dtype}")
    print(f"temporal_outputs: shape={temporal_outputs.shape}, dtype={temporal_outputs.dtype}")

    # Depth logits & samples (one per RVQ index, for teacher forcing).
    depth_logits_list = decoder_intermediates['depth_logits']
    depth_samples_list = decoder_intermediates['depth_samples']
    depth_logits_all = np.stack(
        [jax.device_get(dl) for dl in depth_logits_list], axis=0
    )
    depth_samples_all = np.stack(
        [jax.device_get(ds) for ds in depth_samples_list], axis=0
    )
    np.save(outdir / f'jax_fp32{suffix}_step1_depth_logits.npy', depth_logits_all)
    np.save(outdir / f'jax_fp32{suffix}_step1_depth_samples.npy', depth_samples_all)
    print(f"depth_logits:  shape={depth_logits_all.shape}, dtype={depth_logits_all.dtype}")
    print(f"depth_samples: shape={depth_samples_all.shape}, dtype={depth_samples_all.dtype}")

    # Sanity print first 3 RVQ levels.
    for rvq_idx in range(min(3, len(depth_logits_list))):
        logits = depth_logits_all[rvq_idx]
        sample = depth_samples_all[rvq_idx]
        print(f"  rvq={rvq_idx}: logits[0,0,:5]={logits[0, 0, :5]}, sample[0,0]={sample[0, 0]}")

    if args.spectrostream:
        # 2. Run SpectroStream parity reference.
        print("\nRunning SpectroStream reference with real weights...")
        import sys
        sys.stdout.flush()

        # Load real weights.
        ss_dec_weights = safetensors_flax.load_file(str(paths.resolve_decoder_weights()))
        ss_dec_nested = flaxtu.unflatten_dict({tuple(k.split('/')): v for k, v in ss_dec_weights.items()})

        ss_enc_weights = safetensors_flax.load_file(str(paths.resolve_encoder_weights()))
        ss_enc_nested = flaxtu.unflatten_dict({tuple(k.split('/')): v for k, v in ss_enc_weights.items()})

        ss_params = {
            'decoder': ss_dec_nested['params']['decoder'],
            'quantizer': ss_dec_nested['params']['quantizer'],
            'encoder': ss_enc_nested['params']['encoder'],
        }

        # Use a dummy waveform with some non-zero values to make it non-trivial.
        key = jax.random.PRNGKey(42)
        dummy_waveforms_vals = jax.random.normal(key, (1, 9600, 2), dtype=jnp.float32)
        dummy_waveforms = sl.Sequence(dummy_waveforms_vals, jnp.ones((1, 9600), dtype=bool))

        print("Generating embeddings reference...")
        sys.stdout.flush()
        spectrostream_module = spectrostream_config.make()
        embeddings = spectrostream_module.apply(
            {'params': ss_params},
            waveform=dummy_waveforms,
            training=False,
            method=spectrostream_module.waveform_to_embeddings,
        )
        embeddings_vals = jax.device_get(embeddings.values)
        np.save(outdir / 'jax_fp32_ss_embeddings.npy', embeddings_vals)
        print(f"embeddings: shape={embeddings_vals.shape}, dtype={embeddings_vals.dtype}")
        sys.stdout.flush()

        print("Generating codes reference...")
        sys.stdout.flush()
        codes = spectrostream_module.apply(
            {'params': ss_params},
            waveform=dummy_waveforms,
            training=False,
            method=spectrostream_module.waveform_to_codes,
        )
        # Truncate codes to 16 as JAX does in __call__
        codes_vals = jax.device_get(codes.values[:, :, :16])
        np.save(outdir / 'jax_fp32_ss_codes.npy', codes_vals)
        print(f"codes: shape={codes_vals.shape}, dtype={codes_vals.dtype}")
        sys.stdout.flush()

        def custom_call_test(self, waveforms, training):
            codes = self.waveform_to_codes(waveforms, training=training)
            codes_truncated = codes[:, :, : self.quantizer.config.num_expected_input_codes]
            output = self.codes_to_waveform(codes_truncated, training=training)
            return codes, codes_truncated, output

        print("Running JAX SpectroStream end-to-end custom_call_test...")
        sys.stdout.flush()
        codes_full, codes_truncated, ss_output = spectrostream_module.apply(
            {'params': ss_params},
            waveforms=dummy_waveforms,
            training=False,
            method=custom_call_test,
        )

        codes_full_vals = jax.device_get(codes_full.values)
        codes_trunc_vals = jax.device_get(codes_truncated.values)
        ss_output_vals = jax.device_get(ss_output.values)

        print(f"codes_full: shape={codes_full_vals.shape}, mean/max/min: {np.mean(codes_full_vals):.6f} {np.max(codes_full_vals):.6f} {np.min(codes_full_vals):.6f}")
        print(f"codes_trunc: shape={codes_trunc_vals.shape}, mean/max/min: {np.mean(codes_trunc_vals):.6f} {np.max(codes_trunc_vals):.6f} {np.min(codes_trunc_vals):.6f}")
        print(f"ss_output: shape={ss_output_vals.shape}, mean/max/min: {np.mean(ss_output_vals):.6f} {np.max(ss_output_vals):.6f} {np.min(ss_output_vals):.6f}")
        sys.stdout.flush()

        np.save(outdir / 'jax_fp32_ss_output.npy', ss_output_vals)
        np.save(outdir / 'jax_fp32_ss_input.npy', jax.device_get(dummy_waveforms_vals))

        print(f"\nSaved all reference data to {outdir}")


if __name__ == '__main__':
    main()
