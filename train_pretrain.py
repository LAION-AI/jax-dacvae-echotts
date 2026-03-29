"""
Echo 800M Pre-Training from Scratch (1B samples)
Multi-dataset streaming on TPU v4-64 (32 chips, 8 hosts).

Datasets (batch ratios):
  5%  TTS-AGI/emotion-attribute-conditioning-dacvae
  10% TTS-AGI/podcast-tokenized-bg3.5-enj5
  35% TTS-AGI/emolia-hq-tokenized
  40% TTS-AGI/podcast-tokenized-bg2.5-enj4.5
"""

# ---- Mock tensorflow before any import can pull it ----
import types
import importlib.util
import sys

_tf_mock = types.ModuleType("tensorflow")
_tf_mock.__spec__ = importlib.util.spec_from_loader("tensorflow", loader=None)
_tf_mock.io = types.ModuleType("tensorflow.io")
_tf_mock.io.__spec__ = importlib.util.spec_from_loader("tensorflow.io", loader=None)
_tf_mock.io.gfile = types.ModuleType("tensorflow.io.gfile")
_tf_mock.io.gfile.__spec__ = importlib.util.spec_from_loader("tensorflow.io.gfile", loader=None)
_tf_mock.io.gfile.makedirs = lambda *a, **kw: None
_tf_mock.io.gfile.exists = lambda *a, **kw: False
class _DummyTF: pass
_tf_mock.Tensor = _DummyTF
_tf_mock.Variable = _DummyTF
_tf_mock.__version__ = "2.0.0"
sys.modules["tensorflow"] = _tf_mock
sys.modules["tensorflow.io"] = _tf_mock.io
sys.modules["tensorflow.io.gfile"] = _tf_mock.io.gfile

import os
import io
import json
import time
import shutil
import pickle
import tarfile
import random
import threading
import queue
import traceback
from functools import partial
from typing import Any, Dict, List, Tuple

import numpy as np
import requests

import jax
import jax.numpy as jnp

from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as P
from jax.experimental import multihost_utils

jax.config.update("jax_compilation_cache_dir", "/tmp/jax_cache")
jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)
jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)

import flax
import flax.linen as nn
from flax import struct
from flax.training import train_state

import optax

# ---- Import model from echo-tts-training ----
sys.path.insert(0, "/home/daniela/echo-tts-training")
from model import BlockDiT, BlockDiTConfig, get_logical_rules

# ---- Import load_tar_samples from adaln0_dataset ----
sys.path.insert(0, "/home/daniela/echo-tts-training")
from adaln0_dataset import load_tar_samples

# ---- Constants ----
HF_TOKEN = os.environ.get("HF_TOKEN", "")  # Set via: export HF_TOKEN=hf_your_token
HF_REPO = "TTS-AGI/echo-800m-pretrain-1b-v1"
HF_BASE = "https://huggingface.co/datasets/%s/resolve/main/"

CACHE_DIR = "/tmp/echo_pretrain_cache"
SILENCE_PATH = "/home/daniela/echo-tts-training/dacvae_report/silence_30s_latent.npz"
LOG_DIR = os.path.expanduser("~/training_logs/pretrain_1b")
STATS_JSON = os.path.join(LOG_DIR, "training_stats.json")
TRAINING_LOG = "/tmp/pretrain_1b.log"

LATENT_SIZE = 128
MAX_LATENT_LENGTH = 768
MAX_TEXT_LENGTH = 768
MAX_SPEAKER_LENGTH = 512

TOTAL_SAMPLES = 500_000_000

# ---- Dataset configs with batch ratios ----
DATASETS = {
    "emotion": {
        "repo": "TTS-AGI/emotion-attribute-conditioning-dacvae",
        "ratio": 0.05,
    },
    "podcast_bg35": {
        "repo": "TTS-AGI/podcast-tokenized-bg3.5-enj5",
        "ratio": 0.10,
    },
    "emilia": {
        "repo": "TTS-AGI/emolia-hq-tokenized",
        "ratio": 0.35,
    },
    "podcast_bg25": {
        "repo": "TTS-AGI/podcast-tokenized-bg2.5-enj4.5",
        "ratio": 0.40,
    },
}


# ---- Logging ----
_log_lock = threading.Lock()

def log(msg):
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    line = "[%s] %s" % (ts, msg)
    with _log_lock:
        print(line, flush=True)
        try:
            os.makedirs(os.path.dirname(TRAINING_LOG), exist_ok=True)
            with open(TRAINING_LOG, "a") as f:
                f.write(line + "\n")
        except:
            pass


# ---- Disk cleanup ----
def ensure_disk_space(min_gb=5):
    """Clean caches if disk is low."""
    try:
        st = os.statvfs("/")
        free_gb = (st.f_bavail * st.f_frsize) / (1024 ** 3)
        if free_gb < min_gb:
            log("Low disk: %.1fGB free, cleaning..." % free_gb)
            for d in [CACHE_DIR, os.path.expanduser("~/.cache/huggingface/hub")]:
                if os.path.exists(d):
                    for sub in os.listdir(d):
                        sub_path = os.path.join(d, sub)
                        if "datasets--" in sub or d == CACHE_DIR:
                            shutil.rmtree(sub_path, ignore_errors=True)
            time.sleep(10)
            st2 = os.statvfs("/")
            free_gb2 = (st2.f_bavail * st2.f_frsize) / (1024 ** 3)
            log("After cleanup: %.1fGB free" % free_gb2)
    except Exception as e:
        log("Disk cleanup error: %s" % str(e)[:100])


# ---- Silence latent ----
def load_silence_latent():
    """Load silence latent for padding."""
    data = np.load(SILENCE_PATH)
    silence = data["latent"]  # (750, 128)
    log("Loaded silence latent: shape=%s" % str(silence.shape))
    return silence.astype(np.float32)


# ---- HF upload ----
def _upload_ckpt_to_hf(local_path, repo_id, path_in_repo, token):
    """Upload checkpoint to HuggingFace in background thread."""
    def _upload():
        try:
            from huggingface_hub import HfApi
            api = HfApi(token=token)
            api.upload_file(
                path_or_fileobj=local_path,
                path_in_repo=path_in_repo,
                repo_id=repo_id,
                repo_type="model",
            )
            log("[HF] Uploaded %s to %s:%s" % (local_path, repo_id, path_in_repo))
        except Exception as e:
            log("[HF] Upload failed: %s" % str(e)[:200])
    t = threading.Thread(target=_upload, daemon=True)
    t.start()
    return t


def ensure_hf_repo():
    """Create HF repo if needed."""
    try:
        from huggingface_hub import HfApi
        api = HfApi(token=HF_TOKEN)
        api.create_repo(repo_id=HF_REPO, repo_type="model", private=True, exist_ok=True)
        log("[HF] Repo %s ready" % HF_REPO)
    except Exception as e:
        log("[HF] create_repo warning: %s" % str(e)[:200])


# ---- Tar download with retry and disk check ----
def download_tar(url, dest_path, session=None, max_retries=3):
    """Download tar with retries and disk space checks."""
    ensure_disk_space(min_gb=5)

    headers = {"Authorization": "Bearer " + HF_TOKEN}
    getter = session if session else requests

    for attempt in range(max_retries):
        try:
            resp = getter.get(url, headers=headers, stream=True, timeout=600)
            resp.raise_for_status()
            with open(dest_path, "wb") as f:
                for chunk in resp.iter_content(chunk_size=8 * 1024 * 1024):
                    f.write(chunk)
            return True
        except Exception as e:
            if attempt < max_retries - 1:
                wait = 5 * (attempt + 1)
                log("  [retry %d/%d] %s, waiting %ds..." % (
                    attempt + 1, max_retries, str(e)[:80], wait))
                time.sleep(wait)
                try:
                    os.remove(dest_path)
                except:
                    pass
            else:
                log("  [FAIL] Could not download %s: %s" % (
                    os.path.basename(dest_path), str(e)[:120]))
                try:
                    os.remove(dest_path)
                except:
                    pass
                return False
    return False


def extract_samples_from_tar(tar_path):
    """Extract samples from tar, compatible with load_tar_samples format."""
    npy_data = {}
    ref_data = {}
    json_data = {}

    try:
        with tarfile.open(tar_path) as tf_handle:
            for member in tf_handle.getmembers():
                if not member.isfile():
                    continue
                name = member.name
                if name.endswith(".ref.npy"):
                    key = name[:-8]
                    f = tf_handle.extractfile(member)
                    ref_data[key] = np.load(io.BytesIO(f.read()))
                elif name.endswith(".npy"):
                    key = name[:-4]
                    f = tf_handle.extractfile(member)
                    npy_data[key] = np.load(io.BytesIO(f.read()))
                elif name.endswith(".json"):
                    key = name[:-5]
                    f = tf_handle.extractfile(member)
                    json_data[key] = json.load(f)
    except Exception as e:
        log("  [WARN] Error reading tar %s: %s" % (tar_path, str(e)[:150]))
        return []

    common_keys = sorted(set(npy_data.keys()) & set(json_data.keys()))
    samples = []

    for key in common_keys:
        meta = json_data[key]
        text = meta.get("text", "") or ""
        latent = npy_data[key]

        if not text.strip() or latent.shape[0] < 10:
            continue

        ref = ref_data.get(key)
        if ref is None:
            continue

        samples.append({
            "key": key,
            "npy": latent.astype(np.float16),
            "ref": ref.astype(np.float16),
            "text": text,
            "meta": meta,
        })

    return samples


# ---- Per-dataset async streaming ----
class DatasetStream:
    """Async download threads for a single dataset."""

    def __init__(self, name, repo, ratio, seed=42, process_id=0, num_processes=1,
                 num_download_workers=3):
        self.name = name
        self.repo = repo
        self.ratio = ratio
        self.seed = seed
        self.process_id = process_id
        self.num_processes = num_processes
        self.num_download_workers = num_download_workers

        self._buffer = queue.Queue(maxsize=8192)
        self._stop_event = threading.Event()
        self._epoch = 0
        self._tars_yielded = 0
        self._total_samples = 0
        self._tar_files = []
        self._ready = threading.Event()
        self._error_count = 0

        # Job queue for download workers
        self._download_queue = queue.Queue(maxsize=64)

        # Start coordinator thread
        self._thread = threading.Thread(
            target=self._coordinator, daemon=True, name="ds_%s_coord" % name)
        self._thread.start()

    def _download_worker(self, worker_id):
        """Download thread: pull tar names from queue, download, extract, enqueue samples."""
        session = requests.Session()
        adapter = requests.adapters.HTTPAdapter(pool_connections=4, pool_maxsize=4)
        session.mount("https://", adapter)

        base_url = HF_BASE % self.repo
        rng = random.Random(self.seed + hash(self.name) + worker_id)

        while not self._stop_event.is_set():
            try:
                tar_name = self._download_queue.get(timeout=5)
            except queue.Empty:
                continue

            if tar_name is None:  # Sentinel
                break

            tmp_path = os.path.join(
                CACHE_DIR, "%s_%d_w%d_%s" % (self.name, self.process_id,
                worker_id, os.path.basename(tar_name)))

            os.makedirs(CACHE_DIR, exist_ok=True)

            ok = download_tar(base_url + tar_name, tmp_path, session=session)
            if not ok:
                self._error_count += 1
                continue

            try:
                samples = extract_samples_from_tar(tmp_path)
            except Exception as e:
                log("[Stream/%s] Extract error: %s" % (self.name, str(e)[:100]))
                samples = []

            # Delete tar after extraction
            try:
                os.remove(tmp_path)
            except:
                pass

            if samples:
                rng.shuffle(samples)
                for s in samples:
                    try:
                        self._buffer.put(s, timeout=600)
                        self._total_samples += 1
                    except queue.Full:
                        if self._stop_event.is_set():
                            return
                        break

            self._tars_yielded += 1
            if self._tars_yielded % 20 == 1:
                log("[Stream/%s] Processed tar %d (epoch %d, buffered ~%d)" % (
                    self.name, self._tars_yielded, self._epoch,
                    self._buffer.qsize()))

        session.close()

    def _coordinator(self):
        """Coordinator thread: list tars, dispatch to download workers."""
        # List tar files
        try:
            from huggingface_hub import HfApi
            api = HfApi(token=HF_TOKEN)
            all_files = api.list_repo_files(self.repo, repo_type="dataset", token=HF_TOKEN)
            self._tar_files = sorted([f for f in all_files if f.endswith(".tar")])
            log("[Stream/%s] Found %d tar files" % (self.name, len(self._tar_files)))
        except Exception as e:
            log("[Stream/%s] FATAL: Cannot list tars: %s" % (self.name, str(e)[:200]))
            self._ready.set()
            return

        if not self._tar_files:
            log("[Stream/%s] No tar files found!" % self.name)
            self._ready.set()
            return

        self._ready.set()

        # Shard tars across processes (interleaved)
        my_tars = [
            self._tar_files[i]
            for i in range(len(self._tar_files))
            if i % self.num_processes == self.process_id
        ]
        log("[Stream/%s] Process %d/%d: %d tars assigned, %d download workers" % (
            self.name, self.process_id, self.num_processes, len(my_tars),
            self.num_download_workers))

        # Start download worker threads
        workers = []
        for w in range(self.num_download_workers):
            t = threading.Thread(
                target=self._download_worker, args=(w,),
                daemon=True, name="ds_%s_dl%d" % (self.name, w))
            t.start()
            workers.append(t)

        rng = random.Random(self.seed + hash(self.name))

        while not self._stop_event.is_set():
            order = list(range(len(my_tars)))
            rng.shuffle(order)

            for idx in order:
                if self._stop_event.is_set():
                    return
                try:
                    self._download_queue.put(my_tars[idx], timeout=30)
                except queue.Full:
                    if self._stop_event.is_set():
                        return

            self._epoch += 1
            log("[Stream/%s] Epoch %d complete" % (self.name, self._epoch))

    def get_samples(self, n, timeout=0.5):
        """Get n samples from buffer. Non-blocking drain, then wait if empty."""
        items = []
        # Drain immediately available items (no blocking)
        for _ in range(n):
            try:
                items.append(self._buffer.get_nowait())
            except queue.Empty:
                break
        # If nothing available, wait briefly for at least 1
        if not items:
            try:
                items.append(self._buffer.get(timeout=timeout))
            except queue.Empty:
                pass
        return items

    @property
    def queue_depth(self):
        return self._buffer.qsize()

    def wait_ready(self, timeout=120):
        self._ready.wait(timeout=timeout)

    def stop(self):
        self._stop_event.set()


# ---- Collation ----
def collate_batch(items, silence_latent, max_latent_length=MAX_LATENT_LENGTH,
                  max_text_length=MAX_TEXT_LENGTH,
                  max_speaker_length=MAX_SPEAKER_LENGTH):
    """Collate list of sample dicts into numpy batch arrays.

    1. Pad audio with silence to max_latent_length
    2. BOS + UTF-8 byte tokenization for text
    3. Raw speaker latent, max_length
    4. Proper masks
    """
    bs = len(items)
    if bs == 0:
        return None

    # Audio latents with silence padding
    audio_latent = np.zeros((bs, max_latent_length, LATENT_SIZE), dtype=np.float32)
    audio_mask = np.zeros((bs, max_latent_length), dtype=np.int32)

    for i, item in enumerate(items):
        lat = item["npy"].astype(np.float32)
        length = min(lat.shape[0], max_latent_length)
        # Ensure latent length is multiple of 4 (encoder_patch_size)
        length = (length // 4) * 4
        audio_latent[i, :length] = lat[:length]
        audio_mask[i, :length] = 1

        # Silence padding for remaining frames
        if length < max_latent_length and silence_latent is not None:
            pad_len = max_latent_length - length
            silence_tiled = np.tile(
                silence_latent,
                (pad_len // silence_latent.shape[0] + 1, 1)
            )[:pad_len]
            audio_latent[i, length:] = silence_tiled

    # Text: BOS (0) + UTF-8 bytes
    text_tokens = np.zeros((bs, max_text_length), dtype=np.int32)
    text_mask = np.zeros((bs, max_text_length), dtype=np.int32)

    for i, item in enumerate(items):
        enc = list(item["text"].encode("utf-8"))
        tokens = [0] + enc  # BOS=0 + UTF-8 bytes
        length = min(len(tokens), max_text_length)
        text_tokens[i, :length] = tokens[:length]
        text_mask[i, :length] = 1

    # Speaker latents: raw, max 512 frames
    speaker_latent = np.zeros((bs, max_speaker_length, LATENT_SIZE), dtype=np.float32)
    speaker_mask = np.zeros((bs, max_speaker_length), dtype=np.int32)

    for i, item in enumerate(items):
        ref = item["ref"].astype(np.float32)
        length = min(ref.shape[0], max_speaker_length)
        # Ensure multiple of 4
        length = (length // 4) * 4
        speaker_latent[i, :length] = ref[:length]
        speaker_mask[i, :length] = 1

    return {
        "latent": audio_latent,
        "latent_mask": audio_mask,
        "text_input_ids": text_tokens,
        "text_mask": text_mask,
        "speaker_latent": speaker_latent,
        "speaker_latent_mask": speaker_mask,
    }


# ---- Multi-dataset batch assembly ----
class MultiDatasetBatcher:
    """Draw from 4 dataset streams at configured ratios."""

    def __init__(self, streams, ratios, local_bs, silence_latent):
        """
        streams: dict name -> DatasetStream
        ratios: dict name -> float (must sum to ~1.0, remaining filled from largest)
        local_bs: per-host batch size
        silence_latent: (L, 128) silence for padding
        """
        self.streams = streams
        self.silence_latent = silence_latent
        self.local_bs = local_bs

        # Compute per-dataset sample counts
        self.counts = {}
        allocated = 0
        names = sorted(ratios.keys())
        for name in names:
            n = max(1, round(local_bs * ratios[name]))
            self.counts[name] = n
            allocated += n

        # If under-allocated, add to largest ratio dataset
        remaining = local_bs - allocated
        if remaining > 0:
            largest = max(ratios, key=ratios.get)
            self.counts[largest] += remaining
        elif remaining < 0:
            # Over-allocated, trim from largest
            largest = max(self.counts, key=self.counts.get)
            self.counts[largest] += remaining  # remaining is negative

        count_str = ", ".join("%s=%d" % (k, v) for k, v in self.counts.items())
        log("[Batcher] Per-batch counts (total %d): %s" % (
            sum(self.counts.values()), count_str))

    def get_batch(self):
        """Get a collated batch from all streams."""
        all_items = []
        dataset_composition = {}

        for name, count in self.counts.items():
            stream = self.streams.get(name)
            if stream is None:
                continue

            t_pull = time.time()
            items = stream.get_samples(count, timeout=0.5)
            pull_time = time.time() - t_pull
            if pull_time > 1.0:
                log("[Batcher] SLOW: %s took %.1fs for %d/%d items (queue=%d)" % (
                    name, pull_time, len(items), count, stream.queue_depth))
            actual = len(items)
            dataset_composition[name] = actual

            if actual < count:
                log("[Batcher] WARNING: %s only provided %d/%d samples" % (
                    name, actual, count))

            all_items.extend(items)

        if not all_items:
            log("[Batcher] ERROR: No samples from any dataset!")
            return None, {}

        # Pad batch if too small (some datasets may have failed)
        target = sum(self.counts.values())
        while len(all_items) < target and all_items:
            all_items.append(random.choice(all_items))

        # Trim to exact size
        all_items = all_items[:target]

        # Shuffle the combined batch
        random.shuffle(all_items)

        batch = collate_batch(all_items, self.silence_latent)
        return batch, dataset_composition


# ---- Training ----
PyTreeDef = type(jax.tree_util.tree_structure(None))


def l2_norm(x):
    return jnp.sqrt(jax.tree_util.tree_reduce(
        lambda x, y: x + jnp.sum(y ** 2), x, initializer=0.0))


def count_params(params):
    return jax.tree_util.tree_reduce(
        lambda x, y: x + y.size, params, initializer=0)


def save_training_history(stats, path):
    """Save training history to JSON."""
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            json.dump(stats, f)
    except Exception as e:
        log("[STATS] Save error: %s" % str(e)[:100])


def main():
    # ---- Initialize JAX distributed ----
    jax.distributed.initialize()

    process_id = jax.process_index()
    num_processes = jax.process_count()
    num_devices = jax.device_count()
    local_devices = jax.local_device_count()

    log("Process %d/%d, devices: %d total, %d local" % (
        process_id, num_processes, num_devices, local_devices))

    # ---- Mesh: TPU v4-64 = 32 chips, 8 hosts ----
    # dp=1, fsdp=32, tp=1 for 800M model
    mesh = jax.make_mesh((1, num_devices, 1), ("dp", "fsdp", "tp"))
    log("Mesh shape: %s" % str(mesh.shape))

    # ---- Model config: 840M params ----
    # 1.6B parameter model (from run_pretraining_1_6b.py)
    model_config = BlockDiTConfig(
        model_size=1536,           # backbone hidden dim (1.6B)
        intermediate_size=4224,    # backbone FFN dim
        num_layers=24,             # same depth
        num_heads=12,              # 1536/12 = 128 head dim
        norm_eps=1e-5,
        encoder_patch_size=4,
        encoder_model_size=1024,   # larger encoder
        encoder_intermediate_size=2816,
        encoder_num_layers=10,     # deeper encoder
        encoder_num_heads=8,       # 1024/8 = 128 head dim
        text_vocab_size=256,       # byte-level (NOT extended tokenizer)
        text_model_size=1024,      # larger text encoder
        text_intermediate_size=2816,
        text_num_heads=8,
        text_num_layers=10,        # deeper text encoder
        timestep_embed_size=384,   # larger timestep embed
        dtype=jnp.bfloat16,
        remat=True,
        adaln_rank=256,
        # NO cond_vector_size -- no AdaLN conditioning
    )

    # ---- Batch size config ----
    # 1.6B model needs more memory per device. Start with 256 (8/device)
    global_bs = 256  # 1.6B model: 8/device (448 causes HBM thrashing)
    local_bs = global_bs // num_processes
    log("Global BS: %d, local BS: %d (%d per device)" % (
        global_bs, local_bs, local_bs // local_devices))

    # Total steps
    total_steps = TOTAL_SAMPLES // global_bs
    warmup_steps = int(total_steps * 0.05)
    ckpt_every_samples = 1_280_000  # every 5000 steps
    ckpt_every_steps = ckpt_every_samples // global_bs

    log("Total steps: %d, warmup: %d, ckpt every %d steps (%dM samples)" % (
        total_steps, warmup_steps, ckpt_every_steps,
        ckpt_every_samples // 1_000_000))

    # ---- Load silence latent ----
    silence_latent = load_silence_latent()

    # ---- Create HF repo (process 0 only) ----
    if process_id == 0:
        os.makedirs(LOG_DIR, exist_ok=True)
        ensure_hf_repo()

    # ---- Start dataset streams ----
    log("Starting dataset streams...")
    streams = {}
    ratios = {}
    for name, cfg in DATASETS.items():
        # More download workers for larger datasets
        n_workers = 4 if cfg["ratio"] >= 0.3 else 2
        streams[name] = DatasetStream(
            name=name,
            repo=cfg["repo"],
            ratio=cfg["ratio"],
            seed=42,
            process_id=process_id,
            num_processes=num_processes,
            num_download_workers=n_workers,
        )
        ratios[name] = cfg["ratio"]

    # Wait for all streams to list their tars
    for name, stream in streams.items():
        stream.wait_ready(timeout=120)
        log("[Stream/%s] Ready" % name)

    batcher = MultiDatasetBatcher(streams, ratios, local_bs, silence_latent)

    # ---- Build model ----
    model = BlockDiT(model_config)

    dummy_batch = {
        "x": jnp.ones((global_bs, MAX_LATENT_LENGTH, LATENT_SIZE), dtype=jnp.float32),
        "t": jnp.ones((global_bs,), dtype=jnp.float32),
        "text_input_ids": jnp.ones((global_bs, MAX_TEXT_LENGTH), dtype=jnp.int32),
        "text_mask": jnp.ones((global_bs, MAX_TEXT_LENGTH), dtype=jnp.int32),
        "speaker_latent": jnp.ones((global_bs, MAX_SPEAKER_LENGTH, LATENT_SIZE), dtype=jnp.float32),
        "speaker_mask": jnp.ones((global_bs, MAX_SPEAKER_LENGTH), dtype=jnp.int32),
    }

    init_rng = jax.random.PRNGKey(0)

    # ---- Optimizer: AdamW ----
    lr_schedule = optax.schedules.warmup_cosine_decay_schedule(
        init_value=0.0,
        peak_value=1e-4,
        warmup_steps=warmup_steps,
        decay_steps=total_steps,
    )

    def wd_mask(p):
        flat_p = flax.traverse_util.flatten_dict(p)
        nodecay = ["bias", "scale", "weight", "gate", "shift", "freqs",
                    "phases", "out_proj", "adaln_rank_shift",
                    "adaln_rank_scale", "adaln_rank_gate"]
        has_decay = lambda name: not any(nd in name for nd in nodecay)
        mask = {name: has_decay(name) for name in flat_p}
        return flax.traverse_util.unflatten_dict(mask)

    abstract_params = jax.eval_shape(
        lambda: model.init(init_rng, **dummy_batch)["params"])
    decay_mask = wd_mask(abstract_params)

    tx = optax.chain(
        optax.clip_by_global_norm(1.0),
        optax.adamw(
            lr_schedule,
            weight_decay=1e-2,
            mask=decay_mask,
            b1=0.9,
            b2=0.99,
        ),
    )

    # ---- Create train state ----
    def unbox(boxed):
        return jax.tree_util.tree_map(
            lambda x: x.unbox() if isinstance(x, flax.linen.spmd.LogicallyPartitioned) else x,
            boxed,
            is_leaf=lambda k: isinstance(k, flax.linen.spmd.LogicallyPartitioned),
        )

    def create_train_state():
        params = model.init(init_rng, **dummy_batch)["params"]
        state = train_state.TrainState.create(
            apply_fn=None, params=params, tx=tx)
        return state

    abstract_state = jax.eval_shape(create_train_state)
    logical_sharding = nn.get_partition_spec(abstract_state)
    state_sharding = nn.logical_to_mesh_sharding(
        logical_sharding, mesh, get_logical_rules(mesh))

    # ---- Check for existing checkpoint to resume ----
    resume_step = 0
    ckpt_dir = os.path.join(LOG_DIR, "ckpts")
    resume_ckpt = None
    if os.path.exists(ckpt_dir):
        import glob as _glob
        existing = sorted(_glob.glob(os.path.join(ckpt_dir, "step_*.pkl")))
        if existing:
            resume_ckpt = existing[-1]
            log("[RESUME] Found checkpoint: %s" % resume_ckpt)

    if resume_ckpt is not None:
        log("Loading checkpoint for resume...")
        with open(resume_ckpt, "rb") as f:
            ckpt_data = pickle.load(f)
        resume_step = ckpt_data.get("step", 0)
        log("[RESUME] Checkpoint step: %d, samples_seen: %d" % (
            resume_step, ckpt_data.get("samples_seen", 0)))

        # Init state from scratch with proper sharding
        log("[RESUME] Creating initial state for sharding info...")
        state = jax.jit(create_train_state, out_shardings=state_sharding)()
        state = unbox(state)

        # Get sharding from each param leaf, then device_put checkpoint params
        log("[RESUME] Loading checkpoint params into sharded state...")
        flat_state = {"/".join(str(k) for k in path): leaf
                      for path, leaf in jax.tree_util.tree_leaves_with_path(state.params)}
        flat_ckpt = flax.traverse_util.flatten_dict(ckpt_data["params"], sep="/")
        del ckpt_data

        for key in flat_state:
            if key in flat_ckpt:
                sharding = flat_state[key].sharding
                flat_state[key] = jax.device_put(jnp.array(flat_ckpt[key]), sharding)
        del flat_ckpt

        # Reconstruct params pytree with same structure as original
        # Use jax.tree_util to rebuild from leaves
        new_leaves = list(flat_state.values())
        treedef = jax.tree_util.tree_structure(state.params)
        new_params = treedef.unflatten(new_leaves)

        # Build new TrainState directly (bypass replace's pytree check)
        step_sharding = state.step.sharding
        new_step = jax.device_put(jnp.int32(resume_step), step_sharding)
        state = train_state.TrainState(
            step=new_step,
            apply_fn=state.apply_fn,
            params=new_params,
            tx=state.tx,
            opt_state=state.opt_state,
        )
        del flat_state, new_leaves

        num_params = count_params(jax.eval_shape(lambda: create_train_state().params))
        log("[RESUME] Resumed at step %d, %d params (%.1fM)" % (
            resume_step, num_params, num_params / 1e6))
    else:
        log("Initializing model from scratch...")
        state = jax.jit(create_train_state, out_shardings=state_sharding)()
        state = unbox(state)

        num_params = count_params(jax.eval_shape(lambda: create_train_state().params))
        log("Model initialized: %d params (%.1fM)" % (num_params, num_params / 1e6))

    # ---- Train step ----
    def train_step(state, batch, rng):
        rng_sigma, rng_sigma_mod, rng_x, rng_speaker_cfg, rng_text_cfg = \
            jax.random.split(rng, 5)

        def loss_fn(params):
            batch_size = batch["latent"].shape[0]

            # Stratified logit-normal timestep sampling
            offset = jax.random.uniform(rng_sigma, ())
            mod_offset = jax.random.randint(rng_sigma_mod, (), 0, batch_size)
            quantiles = (
                (jnp.arange(batch_size, dtype=jnp.int32) + mod_offset) % batch_size
                + offset
            ) / batch_size
            t = jax.lax.logistic(jax.scipy.stats.norm.ppf(quantiles))

            # CFG dropout (10% each)
            speaker_cfg_mask = jax.random.bernoulli(
                rng_speaker_cfg, 0.9, (batch_size,))
            text_cfg_mask = jax.random.bernoulli(
                rng_text_cfg, 0.9, (batch_size,))

            # x_t = (1-t)*x_0 + t*noise
            noise = jax.random.normal(rng_x, batch["latent"].shape)
            x_noised = (
                batch["latent"] * (1 - t[..., None, None])
                + noise * t[..., None, None]
            )

            # Model forward
            model_out = model.apply(
                {"params": params},
                x=x_noised,
                t=t,
                text_input_ids=batch["text_input_ids"],
                text_mask=batch["text_mask"] * text_cfg_mask[:, None].astype(jnp.int32),
                speaker_latent=batch["speaker_latent"] * speaker_cfg_mask[..., None, None],
                speaker_mask=batch["speaker_latent_mask"] * speaker_cfg_mask[..., None].astype(jnp.int32),
            )

            # Target: noise - x_0
            target = noise - batch["latent"]

            # Loss: MSE with latent mask
            loss_mask = batch["latent_mask"].astype(jnp.float32)
            loss_mask = loss_mask * (loss_mask.sum(axis=-1, keepdims=True) > 0)

            diff = (model_out - target) ** 2 * loss_mask[..., None]
            loss = jnp.mean(diff) / (jnp.mean(loss_mask) + 1e-6)

            metrics = {
                "loss": loss,
                "avg_latent_mask": jnp.mean(batch["latent_mask"]),
                "avg_speaker_mask": jnp.mean(batch["speaker_latent_mask"]),
            }
            return loss, metrics

        grad_fn = jax.value_and_grad(loss_fn, has_aux=True)
        (_, metrics), grads = grad_fn(state.params)

        metrics["grad_norm"] = l2_norm(grads)
        state = state.apply_gradients(grads=grads)
        metrics["param_norm"] = l2_norm(state.params)
        metrics["lr"] = lr_schedule(state.step) if callable(lr_schedule) else lr_schedule

        return state, metrics

    data_sharding = NamedSharding(mesh, P(("dp", "fsdp")))

    jit_train_step = jax.jit(
        train_step,
        in_shardings=(state_sharding, data_sharding, None),
        out_shardings=(state_sharding, None),
        donate_argnums=(0,),
    )

    # ---- Prepare data conversion ----
    def numpy_to_jax_batch(np_batch):
        """Convert numpy batch to sharded JAX arrays."""
        batch = {
            "latent": np_batch["latent"].astype(np.float32),
            "latent_mask": np_batch["latent_mask"].astype(np.int32),
            "text_input_ids": np_batch["text_input_ids"].astype(np.int32),
            "text_mask": np_batch["text_mask"].astype(np.int32),
            "speaker_latent": np_batch["speaker_latent"].astype(np.float32),
            "speaker_latent_mask": np_batch["speaker_latent_mask"].astype(np.int32),
        }
        batch = jax.tree_util.tree_map(
            lambda x: jax.make_array_from_process_local_data(
                NamedSharding(mesh, P(("dp", "fsdp"))), x
            ).astype(x.dtype),
            batch,
        )
        # Apply masks
        batch["latent"] = batch["latent"] * batch["latent_mask"][..., None]
        batch["speaker_latent"] = batch["speaker_latent"] * batch["speaker_latent_mask"][..., None]
        return batch

    # ---- Training stats ----
    train_stats = {
        "steps": [],
        "losses": [],
        "step_times": [],
        "lrs": [],
        "grad_norms": [],
        "samples_seen": [],
    }
    _hf_upload_threads = []

    # ---- Get first batch ----
    log("Getting first batch...")
    np_batch, ds_comp = batcher.get_batch()
    if np_batch is None:
        log("FATAL: Could not get first batch!")
        return
    batch = numpy_to_jax_batch(np_batch)
    log("First batch ready: %s" % str({k: v.shape for k, v in batch.items()}))
    log("Dataset composition: %s" % str(ds_comp))

    # Log first 5 conditioning samples
    for i in range(min(5, np_batch["text_input_ids"].shape[0])):
        text_ids = np_batch["text_input_ids"][i]
        text_len = int(np_batch["text_mask"][i].sum())
        text_bytes = bytes(text_ids[1:text_len].tolist())
        try:
            text_str = text_bytes.decode("utf-8", errors="replace")[:100]
        except:
            text_str = "<decode error>"
        lat_len = int(np_batch["latent_mask"][i].sum())
        spk_len = int(np_batch["speaker_latent_mask"][i].sum())
        log("  Sample %d: text='%s' lat=%d spk=%d" % (i, text_str, lat_len, spk_len))

    # ---- Training loop ----
    train_rng = jax.random.PRNGKey(42)
    compiled_flag = False
    t1 = time.time()
    step = int(np.array(state.step))

    log("Starting training loop at step %d, target %d steps" % (step, total_steps))

    while step < total_steps:
        step_rng = jax.random.fold_in(train_rng, step)

        try:
            state, metrics = jit_train_step(state, batch, step_rng)
        except Exception as e:
            err_str = str(e)
            if "RESOURCE_EXHAUSTED" in err_str or "OOM" in err_str.upper():
                log("OOM at BS=%d! Falling back to 384..." % global_bs)
                global_bs = 384
                local_bs = global_bs // num_processes
                batcher = MultiDatasetBatcher(
                    streams, ratios, local_bs, silence_latent)
                total_steps = TOTAL_SAMPLES // global_bs
                warmup_steps = int(total_steps * 0.05)
                ckpt_every_steps = ckpt_every_samples // global_bs
                log("New config: global_bs=%d, total_steps=%d" % (
                    global_bs, total_steps))
                # Re-get batch with new size
                np_batch, ds_comp = batcher.get_batch()
                batch = numpy_to_jax_batch(np_batch)
                continue
            else:
                log("FATAL train step error: %s" % err_str[:500])
                raise

        if not compiled_flag:
            compile_time = time.time() - t1
            log("First step compiled+executed in %.1fs" % compile_time)
            compiled_flag = True

        # Prefetch next batch while metrics are computed
        t_batch = time.time()
        np_batch, ds_comp = batcher.get_batch()
        t_jax = time.time()
        batch = numpy_to_jax_batch(np_batch)
        t_done = time.time()
        if step <= 20 or step % 100 == 0:
            log("[TIMING] get_batch=%.2fs collate+jax=%.2fs total=%.2fs" % (
                t_jax - t_batch, t_done - t_jax, t_done - t_batch))

        step = int(np.array(state.step))
        t2 = time.time()
        step_time = t2 - t1
        t1 = t2

        loss_val = float(np.array(metrics["loss"]))
        lr_val = float(np.array(metrics["lr"]))
        grad_norm_val = float(np.array(metrics["grad_norm"]))

        samples_done = step * global_bs
        progress = samples_done / TOTAL_SAMPLES * 100

        # Log every step for first 5, then every 10
        if step <= 5 or step % 10 == 0:
            # Compute running avg
            recent_losses = train_stats["losses"][-20:] + [loss_val]
            avg20 = sum(recent_losses) / len(recent_losses)

            sps = global_bs / step_time if step_time > 0 else 0
            sps_chip = sps / num_devices

            # Queue depths
            q_str = ",".join(
                "%s:%d" % (n[:6], s.queue_depth)
                for n, s in streams.items()
            )

            log("[TRAIN] Step %d/%d loss=%.4f avg20=%.4f time=%.2fs "
                "smp/s=%.0f (%.1f/chip) lr=%.2e gn=%.2f "
                "progress=%.2f%% samples=%d queues=[%s]" % (
                    step, total_steps, loss_val, avg20, step_time,
                    sps, sps_chip, lr_val, grad_norm_val,
                    progress, samples_done, q_str))

        # Update stats
        if step % 100 == 0 and process_id == 0:
            train_stats["steps"].append(step)
            train_stats["losses"].append(loss_val)
            train_stats["step_times"].append(step_time)
            train_stats["lrs"].append(lr_val)
            train_stats["grad_norms"].append(grad_norm_val)
            train_stats["samples_seen"].append(samples_done)
            save_training_history(train_stats, STATS_JSON)

        # Log conditioning samples every 1000 steps
        if step % 1000 == 0 and process_id == 0:
            for i in range(min(5, np_batch["text_input_ids"].shape[0])):
                text_ids = np_batch["text_input_ids"][i]
                text_len = int(np_batch["text_mask"][i].sum())
                text_bytes = bytes(text_ids[1:text_len].tolist())
                try:
                    text_str = text_bytes.decode("utf-8", errors="replace")[:80]
                except:
                    text_str = "<decode error>"
                log("  [Sample %d] text='%s' ds_comp=%s" % (i, text_str, ds_comp))

        # ---- Checkpointing ----
        # Save after step 1 (test), then every ckpt_every_steps
        do_ckpt = (step == 1) or (step > 0 and step % ckpt_every_steps == 0)
        if do_ckpt:
            log("[CKPT] Saving at step %d (%.1fM samples)..." % (
                step, samples_done / 1e6))

            # Gather params AND opt_state - use process_allgather for safety
            # This is a collective: ALL processes must call it
            from jax.experimental import multihost_utils
            gathered_params = multihost_utils.process_allgather(state.params, tiled=False)
            gathered_opt = multihost_utils.process_allgather(state.opt_state, tiled=False)
            local_params = jax.tree_util.tree_map(
                lambda x: np.array(x) if hasattr(x, 'shape') else x,
                gathered_params)
            local_opt = jax.tree_util.tree_map(
                lambda x: np.array(x) if hasattr(x, 'shape') else x,
                gathered_opt)
            del gathered_params, gathered_opt

            if process_id == 0:
                # Verify size
                param_count = sum(v.size for v in jax.tree_util.tree_leaves(local_params) if hasattr(v, 'size'))
                log("[CKPT] Param count: %d (%.0fM)" % (param_count, param_count / 1e6))

                ckpt_dir = os.path.join(LOG_DIR, "ckpts")
                os.makedirs(ckpt_dir, exist_ok=True)
                ckpt_path = os.path.join(ckpt_dir, "step_%07d.pkl" % step)

                with open(ckpt_path, "wb") as f:
                    pickle.dump({
                        "params": local_params,
                        "opt_state": local_opt,
                        "step": step,
                        "samples_seen": samples_done,
                    }, f)

                size_mb = os.path.getsize(ckpt_path) / 1e6
                log("[CKPT] Saved %s (%.1f MB, expected ~5200 MB)" % (ckpt_path, size_mb))

                if size_mb < 1000:
                    log("[CKPT] WARNING: checkpoint too small! Params may be incomplete!")

                # Upload to HF (only for regular checkpoints, not step 1 test)
                if step > 1:
                    for t in _hf_upload_threads:
                        t.join(timeout=1200)
                    _hf_upload_threads.clear()
                    t = _upload_ckpt_to_hf(
                        ckpt_path, HF_REPO,
                        "checkpoints/step_%07d.pkl" % step, HF_TOKEN)
                    _hf_upload_threads.append(t)

                # Clean old local checkpoints (keep last 2)
                import glob as _glob
                old_ckpts = sorted(_glob.glob(os.path.join(ckpt_dir, "step_*.pkl")))
                for oldf in old_ckpts[:-2]:
                    try: os.remove(oldf)
                    except: pass

            del local_params
            ensure_disk_space(min_gb=5)

    # ---- Final save ----
    log("Training complete! Saving final checkpoint...")
    from jax.experimental import multihost_utils
    gathered_params = multihost_utils.process_allgather(state.params, tiled=False)
    gathered_opt = multihost_utils.process_allgather(state.opt_state, tiled=False)
    local_params = jax.tree_util.tree_map(
        lambda x: np.array(x) if hasattr(x, 'shape') else x, gathered_params)
    local_opt = jax.tree_util.tree_map(
        lambda x: np.array(x) if hasattr(x, 'shape') else x, gathered_opt)
    del gathered_params, gathered_opt
    if process_id == 0:
        np_params = jax.tree_util.tree_map(
            lambda x: x.astype(np.float32) if hasattr(x, 'dtype') else x,
            local_params)
        os.makedirs(os.path.join(LOG_DIR, "ckpts"), exist_ok=True)
        final_path = os.path.join(LOG_DIR, "ckpts", "final_step_%07d.pkl" % step)
        with open(final_path, "wb") as f:
            pickle.dump({
                "params": np_params,
                "opt_state": local_opt,
                "step": step,
                "samples_seen": step * global_bs,
            }, f)
        log("[CKPT] Saved final: %s" % final_path)
        t = _upload_ckpt_to_hf(
            final_path, HF_REPO,
            "checkpoints/final_step_%07d.pkl" % step, HF_TOKEN)
        t.join(timeout=600)

    del np_params

    # Wait for pending uploads
    for t in _hf_upload_threads:
        t.join(timeout=120)

    # Stop streams
    for stream in streams.values():
        stream.stop()

    log("Done! Total samples: %d" % (step * global_bs))
    time.sleep(60)


if __name__ == "__main__":
    main()
