"""
Echo TTS Inference — Generate speech from text using a trained checkpoint.

Usage:
    python inference.py --checkpoint path/to/step_XXXXXXX.pkl --text "Hello world" --output output.wav
    python inference.py --checkpoint path/to/step_XXXXXXX.pkl --text "Hello world" --speaker_ref ref.mp3 --output output.wav

Requires DACVAE weights at:
    ~/.cache/huggingface/hub/models--facebook--dacvae-watermarked/snapshots/.../weights.pth
    (auto-downloaded via: huggingface-cli download facebook/dacvae-watermarked weights.pth)
"""
import os, sys, argparse, pickle, time, types, importlib.util
import numpy as np

# TF mock (needed for HuggingFace imports)
for n in ['tensorflow','tensorflow.io','tensorflow.io.gfile']:
    m = types.ModuleType(n)
    m.__spec__ = importlib.util.spec_from_loader(n, loader=None)
    sys.modules[n] = m
sys.modules['tensorflow'].__version__ = '2.0.0'
sys.modules['tensorflow'].Tensor = type('T', (), {})
sys.modules['tensorflow'].Variable = type('V', (), {})

import jax
import jax.numpy as jnp
import soundfile as sf
from model import BlockDiT, BlockDiTConfig
from dacvae_autoencoder import DACVAE

SAMPLE_RATE = 48000
DACVAE_PTH = os.path.expanduser(
    "~/.cache/huggingface/hub/models--facebook--dacvae-watermarked/"
    "snapshots/8680102d141858a21bd533543966a2eb2e569f92/weights.pth"
)

def load_dacvae_params():
    """Convert DACVAE PyTorch weights to JAX/Flax."""
    import torch
    from flax.traverse_util import flatten_dict, unflatten_dict
    import ctypes

    pt_raw = torch.load(DACVAE_PTH, map_location="cpu", weights_only=False)
    flat_pt = {}
    for k, v in pt_raw["state_dict"].items():
        t = v.detach().cpu().float().contiguous()
        buf = (ctypes.c_float * t.numel()).from_address(t.data_ptr())
        flat_pt[k] = np.ctypeslib.as_array(buf).reshape(t.shape).copy()

    dacvae = DACVAE()
    dummy = jnp.zeros((1, 48000, 1))
    variables = dacvae.init(jax.random.PRNGKey(0), dummy, method="encode")
    flat_flax = flatten_dict(variables["params"], sep=".")

    # Build mapping (encoder + decoder + quantizer)
    mapping = {}
    for s in ["bias", "weight_g", "weight_v"]:
        mapping[f"encoder.conv_in.{s}"] = f"encoder.model.0.{s}"
    for n in range(1, 5):
        mapping[f"encoder.block_{n}.snake.alpha"] = f"encoder.model.{n}.block.0.alpha"
        for s in ["bias", "weight_g", "weight_v"]:
            mapping[f"encoder.block_{n}.down.{s}"] = f"encoder.model.{n}.block.1.{s}"
        for ri, bi in [(0, 4), (1, 5), (2, 8)]:
            for sub, fs in [(0, "snake_0.alpha"), (1, "conv_0"), (2, "snake_1.alpha"), (3, "conv_1")]:
                pt_p = f"encoder.model.{n}.block.{bi}.block.{sub}"
                fl_p = f"encoder.block_{n}.res_{ri}"
                if sub in (0, 2):
                    mapping[f"{fl_p}.{fs}"] = f"{pt_p}"
                else:
                    for s in ["bias", "weight_g", "weight_v"]:
                        mapping[f"{fl_p}.{fs}.{s}"] = f"{pt_p}.{s}"
    mapping["encoder.out_snake.alpha"] = "encoder.model.5.0.alpha"
    for s in ["bias", "weight_g", "weight_v"]:
        mapping[f"encoder.out_conv.{s}"] = f"encoder.model.5.1.{s}"
    for proj in ["in_proj", "out_proj"]:
        for s in ["bias", "weight_g", "weight_v"]:
            mapping[f"quantizer.{proj}.{s}"] = f"quantizer.{proj}.{s}"
    for s in ["bias", "weight_g", "weight_v"]:
        mapping[f"decoder.conv_in.{s}"] = f"decoder.model.0.{s}"
    for n in range(1, 5):
        mapping[f"decoder.block_{n}.snake.alpha"] = f"decoder.model.{n}.block.0.alpha"
        for s in ["bias", "weight_g", "weight_v"]:
            mapping[f"decoder.block_{n}.up.{s}"] = f"decoder.model.{n}.block.1.{s}"
        for ri, bi in [(0, 4), (1, 5), (2, 8)]:
            for sub, fs in [(0, "snake_0.alpha"), (1, "conv_0"), (2, "snake_1.alpha"), (3, "conv_1")]:
                pt_p = f"decoder.model.{n}.block.{bi}.block.{sub}"
                fl_p = f"decoder.block_{n}.res_{ri}"
                if sub in (0, 2):
                    mapping[f"{fl_p}.{fs}"] = f"{pt_p}"
                else:
                    for s in ["bias", "weight_g", "weight_v"]:
                        mapping[f"{fl_p}.{fs}.{s}"] = f"{pt_p}.{s}"
    mapping["decoder.out_snake.alpha"] = "decoder.wm_model.encoder_block.pre.0.alpha"
    for s in ["bias", "weight_g", "weight_v"]:
        mapping[f"decoder.out_conv.{s}"] = f"decoder.wm_model.encoder_block.pre.1.{s}"

    result = {}
    for fk in sorted(flat_flax.keys()):
        if fk not in mapping: continue
        pk = mapping[fk]
        if pk not in flat_pt:
            if pk + ".alpha" in flat_pt: pk = pk + ".alpha"
            else: continue
        pa = flat_pt[pk]
        fs = flat_flax[fk].shape
        if "alpha" in fk and len(pa.shape) == 3 and pa.shape[2] == 1:
            pa = pa.transpose(0, 2, 1)
        if pa.shape != fs: continue
        result[fk] = pa

    return unflatten_dict({k: jnp.array(v) for k, v in result.items()}, sep=".")


def tokenize(text, max_len=768):
    tokens = [0] + list(text.encode('utf-8'))  # BOS=0 + UTF-8 bytes
    tokens = tokens[:max_len]
    ids = np.zeros(max_len, dtype=np.int32)
    ids[:len(tokens)] = tokens
    mask = np.zeros(max_len, dtype=np.int32)
    mask[:len(tokens)] = 1
    return ids, mask


def encode_speaker_ref(audio_path, ae_params):
    """Encode a speaker reference audio to latent."""
    import subprocess
    tmp_wav = "/tmp/_ref_tmp.wav"
    subprocess.run(
        ["ffmpeg", "-y", "-i", audio_path, "-ar", str(SAMPLE_RATE),
         "-ac", "1", "-f", "wav", tmp_wav],
        capture_output=True, check=True)
    audio, _ = sf.read(tmp_wav, dtype="float32")
    if audio.ndim > 1: audio = audio[:, 0]
    dacvae = DACVAE()
    with jax.default_matmul_precision("float32"):
        z = dacvae.apply({"params": ae_params}, jnp.array(audio).reshape(1, -1, 1), method="encode")
    return np.array(z[0])


def main():
    parser = argparse.ArgumentParser(description="Echo TTS Inference")
    parser.add_argument("--checkpoint", required=True, help="Path to .pkl checkpoint")
    parser.add_argument("--text", required=True, help="Text to synthesize")
    parser.add_argument("--output", default="output.wav", help="Output wav path")
    parser.add_argument("--speaker_ref", default=None, help="Speaker reference audio (mp3/wav)")
    parser.add_argument("--cfg_scale", type=float, default=3.0, help="CFG scale (default: 3.0)")
    parser.add_argument("--steps", type=int, default=32, help="Diffusion steps (default: 32)")
    parser.add_argument("--duration", type=float, default=15.0, help="Max duration in seconds (default: 15)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    output_frames = 768  # must be 768 to match training (30.7s max)

    # Model config (1.3B)
    config = BlockDiTConfig(
        model_size=1536, intermediate_size=4224, num_layers=24, num_heads=12,
        norm_eps=1e-5, encoder_patch_size=4, encoder_model_size=1024,
        encoder_intermediate_size=2816, encoder_num_layers=10, encoder_num_heads=8,
        text_vocab_size=256, text_model_size=1024, text_intermediate_size=2816,
        text_num_heads=8, text_num_layers=10, timestep_embed_size=384,
        dtype=jnp.bfloat16, remat=False, adaln_rank=256,
    )
    model = BlockDiT(config)

    print(f"Loading checkpoint: {args.checkpoint}")
    with open(args.checkpoint, 'rb') as f:
        ckpt = pickle.load(f)
    params = jax.tree_util.tree_map(
        lambda x: jnp.array(x) if hasattr(x, 'shape') else x, ckpt['params'])
    print(f"Step: {ckpt.get('step', '?')}")

    print("Loading DACVAE...")
    ae_params = load_dacvae_params()
    dacvae = DACVAE()

    # Speaker reference
    if args.speaker_ref:
        print(f"Encoding speaker: {args.speaker_ref}")
        spk_lat = encode_speaker_ref(args.speaker_ref, ae_params)
        spk = np.zeros((512, 128), dtype=np.float32)
        L = min(spk_lat.shape[0], 512)
        spk[:L] = spk_lat[:L]
        spk_mask = np.zeros(512, dtype=np.int32)
        spk_mask[:L] = 1
    else:
        spk = np.zeros((512, 128), dtype=np.float32)
        spk_mask = np.zeros(512, dtype=np.int32)

    # Tokenize
    ids, mask = tokenize(args.text)
    ids_j, mask_j = jnp.array(ids)[None], jnp.array(mask)[None]
    spk_j, spk_m_j = jnp.array(spk)[None], jnp.array(spk_mask)[None]

    t_sched = jnp.linspace(0, 1, args.steps + 1)[::-1]

    @jax.jit
    def sample_step(p, x_t, t_val):
        t = t_val.reshape(1,)
        out_c = model.apply({'params': p}, x=x_t, t=t,
            text_input_ids=ids_j, text_mask=mask_j,
            speaker_latent=spk_j, speaker_mask=spk_m_j)
        out_u = model.apply({'params': p}, x=x_t, t=t,
            text_input_ids=jnp.zeros_like(ids_j), text_mask=jnp.zeros_like(mask_j),
            speaker_latent=spk_j * 0, speaker_mask=spk_m_j * 0)
        return out_u + args.cfg_scale * (out_c - out_u)

    @jax.jit
    def decode_latent(ae_p, lat):
        return dacvae.apply({"params": ae_p}, lat, method="decode")

    # Sample
    print(f"Generating ({args.steps} steps, {output_frames} frames)...")
    t0 = time.time()
    x_t = jax.random.normal(jax.random.PRNGKey(args.seed), (1, output_frames, 128))
    for i in range(args.steps):
        pred = sample_step(params, x_t, t_sched[i])
        x_t = x_t - pred * (t_sched[i] - t_sched[i + 1])

    # Decode
    with jax.default_matmul_precision("float32"):
        audio = decode_latent(ae_params, x_t)
    audio_np = np.array(audio[0, :, 0])

    # Normalize
    peak = np.max(np.abs(audio_np))
    if peak > 1e-4:
        audio_np = audio_np / peak * 0.9

    sf.write(args.output, audio_np, SAMPLE_RATE)
    print(f"Saved: {args.output} ({len(audio_np)/SAMPLE_RATE:.1f}s, {time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
