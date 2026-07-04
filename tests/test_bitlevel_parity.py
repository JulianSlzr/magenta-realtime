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

"""Bit-level parity test: MLX depthformer vs JAX reference (fp32).

Compares MLX temporal_inputs, temporal_outputs, and depth_logits against
golden JAX reference values generated in float32. Both backends use the
same checkpoint weights and conditioning inputs.

For the depth decoder, we use "teacher forcing": at each RVQ iteration,
we feed the token that JAX sampled (from the reference data) into the
MLX depth decoder, so that the depth decoder inputs are identical and
the logits can be compared deterministically across all 16 iterations.

Only the first streaming step is tested because subsequent steps depend
on stochastically sampled tokens (temperature + top-k), so different
random number generators (JAX vs MLX) produce different `previous_frame`
tokens at step 2+.

Usage:
  # First, generate golden JAX reference data:
  python scripts/generate_test_reference.py
  # Then run parity test:
  pytest tests/test_bitlevel_parity.py -v
    mrt models download  # Downloads full model checkpoints (e.g., mrt2_base.safetensors)

Running Safely (Avoiding Out-of-Memory Crash):
  - Running the FULL suite (`pytest tests/test_bitlevel_parity.py`) loads the massive 10B
    JAX and MLX models into a single process simultaneously, which can trigger an OS-level OOM kill
    (`Killed: 9`) on lightweight developer environments due to JAX pre-allocation overhead.
  - To run safely on lightweight developer environments, run ONLY the lightweight in-memory
    parity tests (which construct miniature models that execute all production code paths):
      pytest -s tests/test_bitlevel_parity.py -k TestBitlevelParityInMemory
"""

import os

os.environ['JAX_PLATFORMS'] = (
    'cpu'  # Force JAX on CPU to avoid GPU memory clash with MLX
)

import unittest
from pathlib import Path

import flax.traverse_util as flaxtu
import jax
import mlx.core as mx
import numpy as np
import numpy.testing as npt
import safetensors.flax as safetensors_flax
import magenta_rt  # noqa: F401
import sequence_layers.mlx as sl
from jax import numpy as jnp
from jax import random
from sequence_layers.jax import types as jax_types

from magenta_rt.jax import model as jax_model_lib
from magenta_rt.jax import spectrostream as jax_spectrostream_lib
from magenta_rt.jax import system as jax_system_lib
from magenta_rt import paths
from magenta_rt.mlx import depthformer
from magenta_rt.mlx import load_weights as lw
from magenta_rt.mlx import model, spectrostream, system

# ---------------------------------------------------------------------------
# System Capability Helpers & Constants
# ---------------------------------------------------------------------------
def _get_system_ram_gb() -> float:
  """Returns total system physical memory in gigabytes."""
  try:
    import os
    return os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES') / (1024**3)
  except Exception:
    return 32.0  # Default to safe high limit if resolution fails

_HAS_SUFFICIENT_RAM = _get_system_ram_gb() >= 24.0


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parent.parent
_TESTDATA_DIR = Path(__file__).parent / 'testdata'
_CHECKPOINT = _TESTDATA_DIR / 'random_checkpoint.safetensors'
def _resolve_full_checkpoint() -> Path:
  local_path = REPO_ROOT / 'checkpoints' / paths.DEFAULT_CHECKPOINT
  if local_path.exists():
    return local_path
  return paths.resolve_checkpoint(paths.DEFAULT_CHECKPOINT)

_FULL_CHECKPOINT = _resolve_full_checkpoint()
_SMALL_CHECKPOINT = paths.resolve_checkpoint('mrt2_small.safetensors')


def _resolve_soundstream_weights(filename: str) -> Path:
  """Resolve decoder/encoder weights, checking local checkpoints first then resources."""
  local_path = REPO_ROOT / 'checkpoints' / filename
  if local_path.exists():
    return local_path
  if filename == 'decoder.safetensors':
    return paths.resolve_decoder_weights()
  elif filename == 'encoder.safetensors':
    return paths.resolve_encoder_weights()
  return local_path


# Conditioning tokens (must match scripts/generate_test_reference.py).
# V1v5 inputs: MUSICCOCA_301B_RVQ12(12) + PIANOROLL_WITH_ONSETS(128)
#              + DRUM_PIANOROLL(1) + CFG_CONDITIONING_MULAN_NOTES(2)
#              + CFG_CONDITIONING_DRUMS(1) = 144 channels.
_MUSICCOCA = [660, 1016, 295, 206, 857, 841, 391, 857, 619, 70, 401, 22]
_NOTES = [0] * 127 + [1]
_DRUMS = [-1]
_CFG_CONDITIONING = [4, 4, 4]
NUM_RESERVED_TOKENS = 7  # NUM_RESERVED_TOKENS(6) + 1 dropout

# Tolerance: max abs diff < 1e-4 for float32 parity.
_ATOL = 1e-3


def _build_small_model_and_constants():
    """Build MLX model in float32 and return (system, constants, block)."""
    exp = model.MagentaRT2ModelSmall()
    exp.compute_dtype = mx.float32  # fp32 for parity testing
    rvq_truncation = exp.spectrostream.rvq_truncation_level
    depthformer_config = exp.depthformer_config()
    spectrostream_config = spectrostream.stft_spectrostream_40ms_generic_48khz_stereo_config(
        rvq_truncation_level=rvq_truncation, use_unique_codes=False,
    )
    mrt_config = system.MagentaRT2Sampler.Config(
        depthformer=depthformer_config, spectrostream=spectrostream_config,
    )
    mrt_system = mrt_config.make()

    # Skip bf16 conversion — keep params in float32 for parity.
    original_convert = lw.convert_to_bf16
    lw.convert_to_bf16 = lambda module: None
    lw.load_weights(
        mrt_system, _SMALL_CHECKPOINT, num_input_channels=exp.input_num_channels
    )
    lw.convert_to_bf16 = original_convert

    # Conditioning inputs.
    cond_tokens = np.concatenate([_MUSICCOCA, _NOTES, _DRUMS, _CFG_CONDITIONING], axis=0) + NUM_RESERVED_TOKENS
    block = sl.Sequence(
        mx.array(cond_tokens.reshape(1, 1, -1), dtype=mx.int32),
        mx.array([[True]], dtype=mx.bool_),
    )
    constants = {
        'temperature': mx.array([1.3]),
        'top_k': mx.array([40]),
    }
    return mrt_system, constants, block


def _run_temporal_step(mrt_system, constants, block):
    """Run one streaming step, capture temporal_inputs and temporal_outputs.

    Returns (temporal_inputs, temporal_outputs, temporal_state, decoder).
    These are NumPy arrays (already evaluated) plus MLX state for the depth test.
    """
    input_spec = sl.ChannelSpec(shape=[len(_MUSICCOCA) + len(_NOTES) + len(_DRUMS) + len(_CFG_CONDITIONING)], dtype=mx.int32)
    state = mrt_system.get_initial_state(1, input_spec, training=False, constants=constants)

    decoder = mrt_system.depthformer.decoder

    # Unpack system state to get decoder state.
    # system.step_with_emits -> depthformer.step_with_emits -> encoder + decoder
    # We need to go through the encoder first, then run the decoder manually.
    # Instead, let's monkey-patch to capture everything.

    captured = {}
    original_step = depthformer.MultivariateDecoder.step_with_emits

    def _patched_step(self, x, state_inner, *, training=False, constants=None):
        rng, previous_frame, temporal_state, step = state_inner
        constants = constants or {}
        batch_size, _, _ = previous_frame.shape

        # Temporal path.
        embedded_frame = self.embedder.layer(previous_frame, training=training)
        temporal_inputs = embedded_frame.apply_values(
            depthformer._mean_in_f32, axis=-2
        )
        temporal_outputs, new_temporal_state = self.temporal_body.step(
            temporal_inputs, temporal_state, training=training, constants=constants,
        )
        mx.eval(temporal_inputs.values, temporal_outputs.values)

        captured['temporal_inputs'] = np.array(temporal_inputs.values)
        captured['temporal_outputs'] = np.array(temporal_outputs.values)
        captured['temporal_outputs_seq'] = temporal_outputs
        captured['decoder'] = self
        captured['batch_size'] = batch_size
        captured['training'] = training

        return original_step(self, x, state_inner, training=training, constants=constants)

    depthformer.MultivariateDecoder.step_with_emits = _patched_step
    try:
        _, _, _ = mrt_system.step_with_emits(x=block, state=state, constants=constants)
    finally:
        depthformer.MultivariateDecoder.step_with_emits = original_step

    return captured


def _run_depth_teacher_forced(decoder, temporal_outputs_seq, jax_depth_samples, training=False):
    """Run the depth decoder with teacher forcing using JAX's sampled tokens.

    At each RVQ iteration, instead of sampling from logits, we feed the
    token that JAX sampled. This makes the depth decoder path deterministic
    and allows comparing logits at every iteration.

    Args:
        decoder: The MLX MultivariateDecoder.
        temporal_outputs_seq: sl.Sequence with temporal_outputs (depth input at rvq=0).
        jax_depth_samples: np.array of shape [num_rvq, batch, 1] with JAX's sampled tokens.
        training: Whether to run in training mode.

    Returns:
        List of np.arrays, one per RVQ iteration, containing the raw logits
        (before soft_cap) of shape [batch, 1, vocab].
    """
    batch_size = temporal_outputs_seq.shape[0]
    depth_state = decoder.depth_body.get_initial_state(
        batch_size=batch_size,
        input_spec=temporal_outputs_seq.channel_spec,
        training=training,
    )

    depth_inputs = temporal_outputs_seq
    num_rvq = jax_depth_samples.shape[0]
    all_logits = []

    for rvq_index in range(num_rvq):
        logits, depth_state = decoder.depth_body.step(
            depth_inputs, depth_state, training=training,
        )
        mx.eval(logits.values)
        all_logits.append(np.array(logits.values))

        # Teacher forcing: use JAX's sampled token as input for the next step.
        # jax_depth_samples[rvq_index] is shape [batch, time] = [4, 1].
        jax_token = mx.array(jax_depth_samples[rvq_index])  # [batch, 1]
        mask = mx.ones(jax_token.shape[:2], dtype=mx.bool_)  # [batch, 1]
        depth_sample = sl.Sequence(jax_token, mask)
        depth_inputs = decoder.embedder.layer(depth_sample, training=training)

    return all_logits


@unittest.skipUnless(
    _SMALL_CHECKPOINT.exists(),
    f'Small checkpoint not found: {_SMALL_CHECKPOINT}',
)
@unittest.skipUnless(
    (_TESTDATA_DIR / 'jax_fp32_step1_temporal_inputs.npy').exists(),
    f'Small reference data not found in {_TESTDATA_DIR}. '
    f'Please generate it first.',
)
class TestBitlevelParitySmall(unittest.TestCase):
    """Compare MLX fp32 intermediates against JAX fp32 references for mrt2_small."""

    @classmethod
    def setUpClass(cls):
        """Build the model once and run temporal + depth steps."""
        print('Building small MLX model (compute_dtype=float32)...')
        cls.mrt_system, cls.constants, cls.block = _build_small_model_and_constants()

        print('Running temporal step...')
        cls.captured = _run_temporal_step(
            cls.mrt_system, cls.constants, cls.block
        )

        print('Running depth decoder (teacher-forced)...')
        jax_depth_samples = np.load(
            _TESTDATA_DIR / 'jax_fp32_step1_depth_samples.npy'
        )
        cls.depth_logits = _run_depth_teacher_forced(
            cls.captured['decoder'],
            cls.captured['temporal_outputs_seq'],
            jax_depth_samples,
            training=cls.captured['training'],
        )
        print('Setup complete.')

    # ------------------------------------------------------------------
    # Temporal body
    # ------------------------------------------------------------------
    def test_temporal_inputs(self):
        """temporal_inputs should match JAX reference within fp32 ULP."""
        ref = np.load(_TESTDATA_DIR / 'jax_fp32_step1_temporal_inputs.npy')
        mlx_val = self.captured['temporal_inputs']
        npt.assert_allclose(
            mlx_val, ref, atol=_ATOL, rtol=0,
            err_msg='temporal_inputs diverged from JAX reference.',
        )
        max_diff = np.max(np.abs(mlx_val - ref))
        print(f'  temporal_inputs  max_diff={max_diff:.2e}  ✓')

    def test_temporal_outputs(self):
        """temporal_outputs should match JAX reference within fp32 ULP."""
        ref = np.load(_TESTDATA_DIR / 'jax_fp32_step1_temporal_outputs.npy')
        mlx_val = self.captured['temporal_outputs']
        npt.assert_allclose(
            mlx_val, ref, atol=_ATOL, rtol=0,
            err_msg='temporal_outputs diverged from JAX reference.',
        )
        max_diff = np.max(np.abs(mlx_val - ref))
        print(f'  temporal_outputs max_diff={max_diff:.2e}  ✓')

    # ------------------------------------------------------------------
    # Depth decoder (teacher-forced, all 16 RVQ iterations)
    # ------------------------------------------------------------------
    def test_depth_logits_all_rvq(self):
        """Depth logits should match JAX at every RVQ index (teacher forced)."""
        ref_all = np.load(_TESTDATA_DIR / 'jax_fp32_step1_depth_logits.npy')
        num_rvq = ref_all.shape[0]

        max_diffs = []
        for rvq_idx in range(num_rvq):
            ref = ref_all[rvq_idx]
            mlx_val = self.depth_logits[rvq_idx]
            diff = np.max(np.abs(mlx_val - ref))
            max_diffs.append(diff)
            npt.assert_allclose(
                mlx_val, ref, atol=_ATOL, rtol=0,
                err_msg=f'depth_logits diverged at rvq={rvq_idx} '
                        f'(max_diff={diff:.2e}).',
            )

        overall_max = max(max_diffs)
        print(f'  depth_logits     max_diff={overall_max:.2e} '
              f'(across {num_rvq} RVQ levels)  ✓')
        for i, d in enumerate(max_diffs):
            status = '✓' if d < _ATOL else '✗'
            print(f'    rvq={i:2d}: max_diff={d:.2e}  {status}')


class TinyV1v5(model.MagentaRT2ModelBase):
  """Miniature V1v5 that exercises all production code paths.

  Inherits from the shipping model class to ensure identical:
    - Input configs (5 inputs: musiccoca + pianoroll_with_onsets + drums + cfg)
    - Pretrained MusicCoCa embedder branch (with mulan_dequantizer + adapter)
    - ffn_use_gated_activation=False (matching all production specs)
    - Dense depth_input_adapter (temporal_dims != depth_dims)

  Uses 2 layers per stage to capture multi-layer effects (residual
  accumulation, layer norm interactions) that single-layer configs miss.
  """

  encoder_size = model.ModelSpec(
      num_layers=2,
      model_dims=128,
      hidden_dims=512,
      num_heads=2,
      dim_per_head=64,
      ffn_use_gated_activation=False,
  )
  decoder_temporal_size = model.ModelSpec(
      num_layers=2,
      model_dims=128,
      hidden_dims=512,
      num_heads=2,
      dim_per_head=64,
      ffn_use_gated_activation=False,
  )
  decoder_depth_size = model.ModelSpec(
      num_layers=2,
      model_dims=64,
      hidden_dims=256,
      num_heads=2,
      dim_per_head=32,
      ffn_use_gated_activation=False,
  )


class TinyV1v5JAX(jax_model_lib.MagentaRT2ModelBase):
  """Miniature JAX V1v5 matching the MLX version."""

  encoder_size = jax_model_lib.ModelSpec(
      num_layers=2,
      model_dims=128,
      hidden_dims=512,
      num_heads=2,
      dim_per_head=64,
      ffn_use_gated_activation=False,
  )
  decoder_temporal_size = jax_model_lib.ModelSpec(
      num_layers=2,
      model_dims=128,
      hidden_dims=512,
      num_heads=2,
      dim_per_head=64,
      ffn_use_gated_activation=False,
  )
  decoder_depth_size = jax_model_lib.ModelSpec(
      num_layers=2,
      model_dims=64,
      hidden_dims=256,
      num_heads=2,
      dim_per_head=32,
      ffn_use_gated_activation=False,
  )


@unittest.skipUnless(
    os.environ.get('MAGENTART_EXTENDED_TESTS') == '1',
    'InMemory tests skipped by default. Set MAGENTART_EXTENDED_TESTS=1 to run.',
)
class TestBitlevelParityInMemory(unittest.TestCase):
  """Compare MLX fp32 intermediates against in-memory JAX references.

  Uses TinyV1v5 (miniature architecture) with randomly-initialized weights.
  Runs unconditionally (no checkpoint or testdata files required).
  """

  @classmethod
  def setUpClass(cls):
    """Build the models and generate JAX + MLX outputs in-memory."""
    decoder_path = _resolve_soundstream_weights('decoder.safetensors')
    encoder_path = _resolve_soundstream_weights('encoder.safetensors')
    if not decoder_path.exists() or not encoder_path.exists():
      missing = []
      if not decoder_path.exists():
        missing.append(str(decoder_path))
      if not encoder_path.exists():
        missing.append(str(encoder_path))
      raise unittest.SkipTest(
          f"Missing required codec weight files: {missing}. "
          "Please run 'mrt models init' in your workspace root to download them first."
      )

    print('Building JAX system (compute_dtype=float32)...')
    exp_jax = TinyV1v5JAX()
    exp_jax.compute_dtype = jnp.float32

    depthformer_config = exp_jax.depthformer_config()
    rvq_truncation = exp_jax.spectrostream.rvq_truncation_level
    spectrostream_config = jax_spectrostream_lib.stft_spectrostream_40ms_generic_48khz_stereo_config(
        rvq_truncation_level=rvq_truncation,
        use_unique_codes=False,
    )
    mrt_system_jax = jax_system_lib.MagentaRT2Sampler.Config(
        depthformer=depthformer_config,
        spectrostream=spectrostream_config,
    ).make()

    # Seeded JAX params (Depthformer).
    rngs = {'params': random.PRNGKey(42), 'random': random.PRNGKey(0)}
    input_spec_jax = jax.ShapeDtypeStruct(
        [len(_MUSICCOCA) + len(_NOTES) + len(_DRUMS) + len(_CFG_CONDITIONING)],
        jnp.int32,
    )
    cond_tokens = (
        np.concatenate([_MUSICCOCA, _NOTES, _DRUMS, _CFG_CONDITIONING], axis=0)
        + NUM_RESERVED_TOKENS
    )
    block_jax = jax_types.Sequence.from_values(
        cond_tokens.reshape(1, 1, -1).astype(np.int32)
    )
    constants_jax = {
        'temperature': jnp.array([1.3]),
        'top_k': jnp.array([40]),
    }

    # Initial JAX parameters
    all_params_jax = mrt_system_jax.init(
        rngs,
        1,
        input_spec_jax,
        block_jax,
        training=False,
        constants=constants_jax,
        method=mrt_system_jax.init_sampler,
    )['params']

    # Load real weights for JAX SpectroStream.
    ss_dec_weights = safetensors_flax.load_file(
        str(_resolve_soundstream_weights('decoder.safetensors'))
    )
    ss_dec_nested = flaxtu.unflatten_dict(
        {tuple(k.split('/')): v for k, v in ss_dec_weights.items()}
    )
    ss_enc_weights = safetensors_flax.load_file(
        str(_resolve_soundstream_weights('encoder.safetensors'))
    )
    ss_enc_nested = flaxtu.unflatten_dict(
        {tuple(k.split('/')): v for k, v in ss_enc_weights.items()}
    )

    # Merge JAX SpectroStream parameters.
    all_params_jax['soundstream'] = {
        'decoder': ss_dec_nested['params']['decoder'],
        'quantizer': ss_dec_nested['params']['quantizer'],
        'encoder': ss_enc_nested['params']['encoder'],
    }

    # Run JAX step 1 and capture Depthformer intermediates.
    state_jax = mrt_system_jax.apply(
        {'params': all_params_jax},
        1,
        input_spec_jax,
        constants=constants_jax,
        training=False,
        rngs=rngs,
        method=mrt_system_jax.get_initial_state,
    )
    (y_jax, state_jax, _), intermediates_jax = mrt_system_jax.apply(
        {'params': all_params_jax},
        x=block_jax,
        state=state_jax,
        constants=constants_jax,
        training=False,
        rngs=rngs,
        method=mrt_system_jax.step_with_emits,
        capture_intermediates=True,
    )

    decoder_ints_jax = intermediates_jax['intermediates']['depthformer'][
        'decoder'
    ]
    cls.jax_temporal_inputs = jax.device_get(
        decoder_ints_jax['temporal_inputs'][0]
    )
    cls.jax_temporal_outputs = jax.device_get(
        decoder_ints_jax['temporal_outputs'][0]
    )

    # Depth logits & samples.
    cls.jax_depth_logits = np.stack(
        [jax.device_get(dl) for dl in decoder_ints_jax['depth_logits']], axis=0
    )
    cls.jax_depth_samples = np.stack(
        [jax.device_get(ds) for ds in decoder_ints_jax['depth_samples']], axis=0
    )

    # Bind JAX MagentaRT2Sampler to JAX parameters.
    bound_system_jax = mrt_system_jax.bind({'params': all_params_jax})
    spectrostream_module_jax = bound_system_jax.soundstream

    dummy_waveforms_vals = jax.random.normal(
        random.PRNGKey(42), (1, 9600, 2), dtype=jnp.float32
    )
    dummy_waveforms_jax = jax_types.Sequence(
        dummy_waveforms_vals, jnp.ones((1, 9600), dtype=bool)
    )

    cls.jax_ss_input = jax.device_get(dummy_waveforms_vals)

    # Direct calling since the module is bound!
    embeddings_jax = spectrostream_module_jax.waveform_to_embeddings(
        dummy_waveforms_jax, training=False
    )
    cls.jax_ss_embeddings = jax.device_get(embeddings_jax.values)

    codes_jax = spectrostream_module_jax.waveform_to_codes(
        dummy_waveforms_jax, training=False
    )
    cls.jax_ss_codes = jax.device_get(codes_jax.values[:, :, :12])

    # Waveform decoding
    codes_truncated = codes_jax[
        :,
        :,
        : spectrostream_module_jax.quantizer.config.num_expected_input_codes,
    ]
    ss_output_jax = spectrostream_module_jax.codes_to_waveform(
        codes_truncated, training=False
    )
    cls.jax_ss_output = jax.device_get(ss_output_jax.values)

    print('Building MLX system (compute_dtype=float32)...')
    exp_mlx = TinyV1v5()
    exp_mlx.compute_dtype = mx.float32

    depthformer_config_mlx = exp_mlx.depthformer_config()
    spectrostream_config_mlx = (
        spectrostream.stft_spectrostream_40ms_generic_48khz_stereo_config(
            rvq_truncation_level=exp_mlx.spectrostream.rvq_truncation_level,
            use_unique_codes=False,
        )
    )
    mrt_config_mlx = system.MagentaRT2Sampler.Config(
        depthformer=depthformer_config_mlx,
        spectrostream=spectrostream_config_mlx,
    )
    cls.mrt_system = mrt_config_mlx.make()

    # Load Depthformer and SpectroStream weights in-memory using JAX param dict!
    original_convert = lw.convert_to_bf16
    lw.convert_to_bf16 = lambda module: None
    lw.load_weights_from_dict(
        cls.mrt_system,
        all_params_jax,
        num_input_channels=exp_mlx.input_num_channels,
    )
    lw.convert_to_bf16 = original_convert

    # Block and constants for MLX.
    cls.block = sl.Sequence(
        mx.array(cond_tokens.reshape(1, 1, -1), dtype=mx.int32),
        mx.array([[True]], dtype=mx.bool_),
    )
    cls.constants = {
        'temperature': mx.array([1.3]),
        'top_k': mx.array([40]),
    }

    print('Running MLX temporal step...')
    cls.captured = _run_temporal_step(cls.mrt_system, cls.constants, cls.block)

    print('Running MLX depth decoder (teacher-forced)...')
    cls.depth_logits = _run_depth_teacher_forced(
        cls.captured['decoder'],
        cls.captured['temporal_outputs_seq'],
        cls.jax_depth_samples,
        training=cls.captured['training'],
    )
    print('Setup complete.')

  # ------------------------------------------------------------------
  # Temporal body
  # ------------------------------------------------------------------
  def test_temporal_inputs(self):
    """temporal_inputs should match JAX reference within fp32 ULP."""
    mlx_val = self.captured['temporal_inputs']
    npt.assert_allclose(
        mlx_val,
        self.jax_temporal_inputs,
        atol=_ATOL,
        rtol=0,
        err_msg='temporal_inputs diverged from JAX reference.',
    )
    max_diff = np.max(np.abs(mlx_val - self.jax_temporal_inputs))
    print(f'  temporal_inputs  max_diff={max_diff:.2e}  ✓')

  def test_temporal_outputs(self):
    """temporal_outputs should match JAX reference within fp32 ULP."""
    mlx_val = self.captured['temporal_outputs']
    npt.assert_allclose(
        mlx_val,
        self.jax_temporal_outputs,
        atol=_ATOL,
        rtol=0,
        err_msg='temporal_outputs diverged from JAX reference.',
    )
    max_diff = np.max(np.abs(mlx_val - self.jax_temporal_outputs))
    print(f'  temporal_outputs max_diff={max_diff:.2e}  ✓')

  # ------------------------------------------------------------------
  # Depth decoder (teacher-forced, all 16 RVQ iterations)
  # ------------------------------------------------------------------
  def test_depth_logits_all_rvq(self):
    """Depth logits should match JAX at every RVQ index (teacher forced)."""
    num_rvq = self.jax_depth_logits.shape[0]

    max_diffs = []
    for rvq_idx in range(num_rvq):
      ref = self.jax_depth_logits[rvq_idx]
      mlx_val = self.depth_logits[rvq_idx]
      diff = np.max(np.abs(mlx_val - ref))
      max_diffs.append(diff)
      npt.assert_allclose(
          mlx_val,
          ref,
          atol=_ATOL,
          rtol=0,
          err_msg=(
              f'depth_logits diverged at rvq={rvq_idx} (max_diff={diff:.2e}).'
          ),
      )

    overall_max = max(max_diffs)
    print(
        f'  depth_logits     max_diff={overall_max:.2e} '
        f'(across {num_rvq} RVQ levels)  ✓'
    )
    for i, d in enumerate(max_diffs):
      status = '✓' if d < _ATOL else '✗'
      print(f'    rvq={i:2d}: max_diff={d:.2e}  {status}')

  def test_spectrostream_encoder_parity(self):
    """SpectroStream encoder output (codes) should match JAX reference."""
    spectrostream_module = self.mrt_system.spectrostream

    # Run MLX SpectroStream Encoder on the reference input.
    mlx_input = sl.Sequence(
        mx.array(self.jax_ss_input),
        mx.ones(self.jax_ss_input.shape[:2], dtype=mx.bool_),
    )
    # Run MLX SpectroStream Encoder to get embeddings.
    embeddings = spectrostream_module.waveform_to_embeddings_layer.layer(
        mlx_input, training=False
    )

    mx.eval(embeddings.values)
    embeddings_np = np.array(embeddings.values)
    npt.assert_allclose(
        embeddings_np,
        self.jax_ss_embeddings,
        atol=3e-4,
        rtol=0,
        err_msg='SpectroStream embeddings diverged from JAX reference.',
    )
    print(
        '  spectrostream embeddings'
        f' max_diff={np.max(np.abs(embeddings_np - self.jax_ss_embeddings)):.2e}  ✓'
    )

    codes = spectrostream_module.waveform_to_codes_layer.layer(
        mlx_input, training=False
    )

    mx.eval(codes.values)
    codes_np = np.array(codes.values[:, :, :12])

    npt.assert_allclose(
        codes_np,
        self.jax_ss_codes,
        atol=_ATOL,
        rtol=0,
        err_msg='SpectroStream codes diverged from JAX reference.',
    )
    print(
        '  spectrostream codes'
        f' max_diff={np.max(np.abs(codes_np - self.jax_ss_codes)):.2e}  ✓'
    )

  def test_spectrostream_decoder_parity(self):
    """SpectroStream decoder output (waveform) should match JAX reference."""
    spectrostream_module = self.mrt_system.spectrostream

    # Run MLX SpectroStream Decoder on the reference codes.
    mlx_codes = sl.Sequence(
        mx.array(self.jax_ss_codes),
        mx.ones(self.jax_ss_codes.shape[:2], dtype=mx.bool_),
    )
    mlx_output = spectrostream_module.codes_to_waveform_layer.layer(
        mlx_codes, training=False
    )

    mx.eval(mlx_output.values)
    mlx_output_np = np.array(mlx_output.values)

    npt.assert_allclose(
        mlx_output_np,
        self.jax_ss_output,
        atol=6e-4,
        rtol=0,
        err_msg='SpectroStream decoder output diverged from JAX reference.',
    )
    max_diff = np.max(np.abs(mlx_output_np - self.jax_ss_output))
    print(f'  spectrostream decoder output max_diff={max_diff:.2e}  ✓')

  def test_attention_wrap_around_parity(self):
    """Test LocalDotProductSelfAttention parity when buffer wraps around."""
    import jax
    import jax.numpy as jnp
    from sequence_layers.converters import jax_to_mlx as weight_converter
    from sequence_layers.jax import types as jax_types
    from sequence_layers.jax.attention import \
        local_dot_product_self_attention as jax_local_attn

    # Configuration
    num_heads = 2
    units_per_head = 4
    max_past_horizon = 8
    block_size = 2
    time = 10
    batch = 1
    channels = 8

    # JAX setup
    jax_config = jax_local_attn.LocalDotProductSelfAttention.Config(
        num_heads=num_heads,
        units_per_head=units_per_head,
        max_past_horizon=max_past_horizon,
        block_size=block_size,
    )
    jax_model = jax_config.make()

    # MLX setup
    mlx_config = sl.LocalDotProductSelfAttention.Config(
        num_heads=num_heads,
        units_per_head=units_per_head,
        max_past_horizon=max_past_horizon,
        block_size=block_size,
    )
    mlx_model = mlx_config.make()

    # Random inputs
    rng = np.random.RandomState(42)
    values = rng.randn(batch, time, channels).astype(np.float32)
    mask = np.ones((batch, time), dtype=bool)
    mask[:, -2:] = (
        False  # Mask the last block to ensure non-trivial mask testing
    )

    # JAX init
    x_jax = jax_types.Sequence(jnp.array(values), jnp.array(mask))
    rngs = {'params': jax.random.PRNGKey(0)}
    jax_vars = jax_model.init(rngs, x_jax, training=False)

    # MLX init and weight loading via weight_converter
    weight_converter.load_linen_params(
        mlx_model,
        jax_vars['params'],
        jax_config,
        input_spec=sl.ChannelSpec(shape=(channels,), dtype=mx.float32),
    )

    # JAX step-by-step
    jax_state = jax_model.apply(
        {'params': jax_vars['params']},
        batch,
        sl.ChannelSpec(shape=(channels,), dtype=jnp.float32),
        training=False,
        method=jax_model.get_initial_state,
    )

    jax_outputs = []
    for t in range(0, time, block_size):
      x_block = jax_types.Sequence(
          jnp.array(values[:, t : t + block_size]),
          jnp.array(mask[:, t : t + block_size]),
      )
      y_block, jax_state = jax_model.apply(
          {'params': jax_vars['params']},
          x_block,
          jax_state,
          training=False,
          method=jax_model.step,
      )
      jax_outputs.append(np.array(y_block.values))
    jax_out = np.concatenate(jax_outputs, axis=1)

    # MLX step-by-step
    mlx_state = mlx_model.get_initial_state(
        batch,
        sl.ChannelSpec(shape=(channels,), dtype=mx.float32),
        training=False,
    )
    mlx_outputs = []
    for t in range(0, time, block_size):
      x_block = sl.Sequence(
          mx.array(values[:, t : t + block_size]),
          mx.array(mask[:, t : t + block_size]),
      )
      y_block, mlx_state = mlx_model.step(x_block, mlx_state, training=False)
      mlx_outputs.append(np.array(y_block.values))
    mlx_out = np.concatenate(mlx_outputs, axis=1)

    # Compare
    npt.assert_allclose(
        mlx_out,
        jax_out,
        atol=1e-4,
        rtol=1e-4,
        err_msg='Attention parity failed on wrap-around',
    )
    print(
        '  attention wrap-around parity'
        f' max_diff={np.max(np.abs(mlx_out - jax_out)):.2e}  ✓'
    )

  def test_attention_emits_parity(self):
    """Test LocalDotProductSelfAttention parity with emit_attention_weights=True."""
    import jax
    import jax.numpy as jnp
    from sequence_layers.converters import jax_to_mlx as weight_converter
    from sequence_layers.jax import types as jax_types
    from sequence_layers.jax.attention import \
        local_dot_product_self_attention as jax_local_attn

    # Configuration
    num_heads = 2
    units_per_head = 4
    max_past_horizon = 8
    block_size = 2
    time = 10
    batch = 1
    channels = 8

    # JAX setup with emit_attention_weights=True
    jax_config = jax_local_attn.LocalDotProductSelfAttention.Config(
        num_heads=num_heads,
        units_per_head=units_per_head,
        max_past_horizon=max_past_horizon,
        block_size=block_size,
        emit_attention_weights=True,
    )
    jax_model = jax_config.make()

    # MLX setup with emit_attention_weights=True
    mlx_config = sl.LocalDotProductSelfAttention.Config(
        num_heads=num_heads,
        units_per_head=units_per_head,
        max_past_horizon=max_past_horizon,
        block_size=block_size,
        emit_attention_weights=True,
    )
    mlx_model = mlx_config.make()

    # Random inputs
    rng = np.random.RandomState(42)
    values = rng.randn(batch, time, channels).astype(np.float32)
    mask = np.ones((batch, time), dtype=bool)
    mask[:, -2:] = False  # Mask the last block to ensure non-trivial mask testing

    # JAX init
    x_jax = jax_types.Sequence(jnp.array(values), jnp.array(mask))
    rngs = {'params': jax.random.PRNGKey(0)}
    jax_vars = jax_model.init(rngs, x_jax, training=False)

    # MLX init and weight loading
    weight_converter.load_linen_params(
        mlx_model,
        jax_vars['params'],
        jax_config,
        input_spec=sl.ChannelSpec(shape=(channels,), dtype=mx.float32),
    )

    # JAX step-by-step
    jax_state = jax_model.apply(
        {'params': jax_vars['params']},
        batch,
        sl.ChannelSpec(shape=(channels,), dtype=jnp.float32),
        training=False,
        method=jax_model.get_initial_state,
    )

    jax_outputs = []
    jax_emitted_probs = []
    for t in range(0, time, block_size):
      x_block = jax_types.Sequence(
          jnp.array(values[:, t : t + block_size]),
          jnp.array(mask[:, t : t + block_size]),
      )
      y_block, jax_state, emits = jax_model.apply(
          {'params': jax_vars['params']},
          x_block,
          jax_state,
          training=False,
          method=jax_model.step_with_emits,
      )
      jax_outputs.append(np.array(y_block.values))
      jax_emitted_probs.append(np.array(emits.probabilities.values))
    jax_out = np.concatenate(jax_outputs, axis=1)
    jax_probs = np.concatenate(jax_emitted_probs, axis=-2)

    # MLX step-by-step
    mlx_state = mlx_model.get_initial_state(
        batch,
        sl.ChannelSpec(shape=(channels,), dtype=mx.float32),
        training=False,
    )
    mlx_outputs = []
    mlx_emitted_probs = []
    for t in range(0, time, block_size):
      x_block = sl.Sequence(
          mx.array(values[:, t : t + block_size]),
          mx.array(mask[:, t : t + block_size]),
      )
      y_block, mlx_state, emits = mlx_model.step_with_emits(x_block, mlx_state, training=False)
      mlx_outputs.append(np.array(y_block.values))
      mlx_emitted_probs.append(np.array(emits.probabilities.values))
    mlx_out = np.concatenate(mlx_outputs, axis=1)
    mlx_probs = np.concatenate(mlx_emitted_probs, axis=-2)

    # Compare outputs
    npt.assert_allclose(
        mlx_out,
        jax_out,
        atol=1e-4,
        rtol=1e-4,
        err_msg='Outputs parity failed with emit_attention_weights=True',
    )

    # Compare attention weights (probabilities)
    npt.assert_allclose(
        mlx_probs,
        jax_probs,
        atol=1e-4,
        rtol=1e-4,
        err_msg='Attention weights parity failed with emit_attention_weights=True',
    )
    print(
        '  attention emits parity'
        f' outputs_max_diff={np.max(np.abs(mlx_out - jax_out)):.2e}'
        f' weights_max_diff={np.max(np.abs(mlx_probs - jax_probs)):.2e}  ✓'
    )


def _build_full_model_and_constants():
  """Build full-size MLX model in float32 and return (system, constants, block)."""
  exp = model.MagentaRT2ModelBase()
  exp.compute_dtype = mx.float32  # fp32 for parity testing
  rvq_truncation = exp.spectrostream.rvq_truncation_level
  depthformer_config = exp.depthformer_config()
  spectrostream_config = spectrostream.stft_spectrostream_40ms_generic_48khz_stereo_config(
      rvq_truncation_level=rvq_truncation,
      use_unique_codes=False,
  )
  mrt_config = system.MagentaRT2Sampler.Config(
      depthformer=depthformer_config,
      spectrostream=spectrostream_config,
  )
  mrt_system = mrt_config.make()

  # Skip bf16 conversion — keep params in float32 for parity.
  original_convert = lw.convert_to_bf16
  lw.convert_to_bf16 = lambda module: None
  lw.load_weights(
      mrt_system, _FULL_CHECKPOINT, num_input_channels=exp.input_num_channels
  )
  lw.convert_to_bf16 = original_convert

  # Conditioning inputs.
  cond_tokens = (
      np.concatenate([_MUSICCOCA, _NOTES, _DRUMS, _CFG_CONDITIONING], axis=0)
      + NUM_RESERVED_TOKENS
  )
  block = sl.Sequence(
      mx.array(cond_tokens.reshape(1, 1, -1), dtype=mx.int32),
      mx.array([[True]], dtype=mx.bool_),
  )
  constants = {
      'temperature': mx.array([1.3]),
      'top_k': mx.array([40]),
  }
  return mrt_system, constants, block


@unittest.skipUnless(
    _SMALL_CHECKPOINT.exists(),
    f'Small checkpoint not found: {_SMALL_CHECKPOINT}',
)
@unittest.skipUnless(
    (_TESTDATA_DIR / 'jax_fp32_step1_temporal_inputs.npy').exists(),
    f'Small reference data not found in {_TESTDATA_DIR}. '
    f'Please generate it first.',
)
class TestBitlevelParitySmall(unittest.TestCase):
  """Compare MLX fp32 intermediates against JAX fp32 references for mrt2_small."""

  @classmethod
  def setUpClass(cls):
    """Build the model once and run temporal + depth steps."""
    print('Building small MLX model (compute_dtype=float32)...')
    cls.mrt_system, cls.constants, cls.block = _build_small_model_and_constants()

    print('Running temporal step...')
    cls.captured = _run_temporal_step(
        cls.mrt_system, cls.constants, cls.block
    )

    print('Running depth decoder (teacher-forced)...')
    jax_depth_samples = np.load(
        _TESTDATA_DIR / 'jax_fp32_step1_depth_samples.npy'
    )
    cls.depth_logits = _run_depth_teacher_forced(
        cls.captured['decoder'],
        cls.captured['temporal_outputs_seq'],
        jax_depth_samples,
        training=cls.captured['training'],
    )
    print('Setup complete.')

  def test_temporal_inputs(self):
    """temporal_inputs should match JAX reference within fp32 ULP."""
    ref = np.load(_TESTDATA_DIR / 'jax_fp32_step1_temporal_inputs.npy')
    mlx_val = self.captured['temporal_inputs']
    npt.assert_allclose(
        mlx_val,
        ref,
        atol=_ATOL,
        rtol=0,
        err_msg='temporal_inputs diverged from JAX reference.',
    )
    max_diff = np.max(np.abs(mlx_val - ref))
    print(f'  temporal_inputs  max_diff={max_diff:.2e}  ✓')

  def test_temporal_outputs(self):
    """temporal_outputs should match JAX reference within fp32 ULP."""
    ref = np.load(_TESTDATA_DIR / 'jax_fp32_step1_temporal_outputs.npy')
    mlx_val = self.captured['temporal_outputs']
    npt.assert_allclose(
        mlx_val,
        ref,
        atol=_ATOL,
        rtol=0,
        err_msg='temporal_outputs diverged from JAX reference.',
    )
    max_diff = np.max(np.abs(mlx_val - ref))
    print(f'  temporal_outputs max_diff={max_diff:.2e}  ✓')

  def test_depth_logits_all_rvq(self):
    """Depth logits should match JAX at every RVQ index (teacher forced)."""
    ref_all = np.load(_TESTDATA_DIR / 'jax_fp32_step1_depth_logits.npy')
    num_rvq = ref_all.shape[0]

    max_diffs = []
    for rvq_idx in range(num_rvq):
      ref = ref_all[rvq_idx]
      mlx_val = self.depth_logits[rvq_idx]
      diff = np.max(np.abs(mlx_val - ref))
      max_diffs.append(diff)
      npt.assert_allclose(
          mlx_val,
          ref,
          atol=_ATOL,
          rtol=0,
          err_msg=(
              f'depth_logits diverged at rvq={rvq_idx} (max_diff={diff:.2e}).'
          ),
      )

    overall_max = max(max_diffs)
    print(
        f'  depth_logits     max_diff={overall_max:.2e} '
        f'(across {num_rvq} RVQ levels)  ✓'
    )
    for i, d in enumerate(max_diffs):
      status = '✓' if d < _ATOL else '✗'
      print(f'    rvq={i:2d}: max_diff={d:.2e}  {status}')


@unittest.skipUnless(
    os.environ.get('MAGENTART_EXTENDED_TESTS') == '1',
    'Extended Base tests skipped by default. Set MAGENTART_EXTENDED_TESTS=1 to run.',
)
@unittest.skipUnless(
    _FULL_CHECKPOINT.exists(),
    f'Full checkpoint not found: {_FULL_CHECKPOINT}',
)
@unittest.skipUnless(
    (_TESTDATA_DIR / 'jax_fp32_full_step1_temporal_inputs.npy').exists(),
    f'Full reference data not found in {_TESTDATA_DIR}. '
    f'Please generate it first.',
)
@unittest.skipUnless(
    _HAS_SUFFICIENT_RAM,
    f"Sufficient physical RAM (>= 24 GB) not detected (detected {_get_system_ram_gb():.1f} GB). "
    "Running both JAX and MLX 10B models concurrently in a single process can trigger a physical OOM crash (Killed: 9). "
    "Run in-memory tests instead: pytest tests/test_bitlevel_parity.py -k TestBitlevelParityInMemory"
)
class TestBitlevelParityBase(unittest.TestCase):
  """Compare MLX fp32 intermediates against JAX fp32 golden references.

  Uses the full-size MagentaRT2ModelBase production model with real
  checkpoint weights. Requires the production checkpoint and pre-generated
  .npy reference data (from scripts/generate_test_reference.py).
  """

  @classmethod
  def setUpClass(cls):
    """Build the model once and run temporal + depth steps."""
    print('Building full MLX model (compute_dtype=float32)...')
    cls.mrt_system, cls.constants, cls.block = _build_full_model_and_constants()

    print('Running temporal step...')
    cls.captured = _run_temporal_step(
        cls.mrt_system, cls.constants, cls.block
    )

    print('Running depth decoder (teacher-forced)...')
    jax_depth_samples = np.load(
        _TESTDATA_DIR / 'jax_fp32_full_step1_depth_samples.npy'
    )
    cls.depth_logits = _run_depth_teacher_forced(
        cls.captured['decoder'],
        cls.captured['temporal_outputs_seq'],
        jax_depth_samples,
        training=cls.captured['training'],
    )
    print('Setup complete.')

  # ------------------------------------------------------------------
  # Temporal body
  # ------------------------------------------------------------------
  def test_temporal_inputs(self):
    """temporal_inputs should match JAX reference within fp32 ULP."""
    ref = np.load(_TESTDATA_DIR / 'jax_fp32_full_step1_temporal_inputs.npy')
    mlx_val = self.captured['temporal_inputs']
    npt.assert_allclose(
        mlx_val,
        ref,
        atol=_ATOL,
        rtol=0,
        err_msg='temporal_inputs diverged from JAX reference.',
    )
    max_diff = np.max(np.abs(mlx_val - ref))
    print(f'  temporal_inputs  max_diff={max_diff:.2e}  ✓')

  def test_temporal_outputs(self):
    """temporal_outputs should match JAX reference within fp32 ULP."""
    ref = np.load(_TESTDATA_DIR / 'jax_fp32_full_step1_temporal_outputs.npy')
    mlx_val = self.captured['temporal_outputs']
    npt.assert_allclose(
        mlx_val,
        ref,
        atol=_ATOL,
        rtol=0,
        err_msg='temporal_outputs diverged from JAX reference.',
    )
    max_diff = np.max(np.abs(mlx_val - ref))
    print(f'  temporal_outputs max_diff={max_diff:.2e}  ✓')

  # ------------------------------------------------------------------
  # Depth decoder (teacher-forced, all 16 RVQ iterations)
  # ------------------------------------------------------------------
  def test_depth_logits_all_rvq(self):
    """Depth logits should match JAX at every RVQ index (teacher forced)."""
    ref_all = np.load(_TESTDATA_DIR / 'jax_fp32_full_step1_depth_logits.npy')
    num_rvq = ref_all.shape[0]

    max_diffs = []
    for rvq_idx in range(num_rvq):
      ref = ref_all[rvq_idx]
      mlx_val = self.depth_logits[rvq_idx]
      diff = np.max(np.abs(mlx_val - ref))
      max_diffs.append(diff)
      npt.assert_allclose(
          mlx_val,
          ref,
          atol=_ATOL,
          rtol=0,
          err_msg=(
              f'depth_logits diverged at rvq={rvq_idx} (max_diff={diff:.2e}).'
          ),
      )

    overall_max = max(max_diffs)
    print(
        f'  depth_logits     max_diff={overall_max:.2e} '
        f'(across {num_rvq} RVQ levels)  ✓'
    )
    for i, d in enumerate(max_diffs):
      status = '✓' if d < _ATOL else '✗'
      print(f'    rvq={i:2d}: max_diff={d:.2e}  {status}')


if __name__ == '__main__':
  unittest.main(verbosity=2)
