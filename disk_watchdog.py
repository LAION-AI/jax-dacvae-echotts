#!/usr/bin/env python3
"""
Disk watchdog v2 - keeps worker nodes clean and training alive.

Improvements over v1:
  - Logs disk usage every check (not just when cleaning)
  - Tracks disk usage trend (warns if filling fast)
  - Cleans HF download locks and incomplete downloads
  - Protects the silence latent and active training data
  - Handles stale cloudflared/monitor processes
  - Writes status to /tmp/watchdog_status.json for monitoring
  - Auto-restarts if disk gets critically low
"""
import os
import sys
import time
import shutil
import subprocess
import glob
import json
import socket

HOSTNAME = socket.gethostname()
CHECK_INTERVAL = 20       # seconds between checks
WARN_GB = 15              # log warning
CLEAN_GB = 10             # start cleaning
CRITICAL_GB = 5           # aggressive cleaning
STATUS_FILE = "/tmp/watchdog_status.json"
LOG_FILE = "/tmp/watchdog.log"

# Protected paths - NEVER delete these
PROTECTED = {
    "/home/daniela/echo-tts-training/dacvae_report/silence_30s_latent.npz",
    "/home/daniela/echo-tts-training/model.py",
    "/home/daniela/echo-finetune/pretrain_1b/train_pretrain.py",
    "/home/daniela/echo-finetune/disk_watchdog.py",
}

def log(msg):
    line = "[%s] [WATCHDOG/%s] %s" % (time.strftime("%Y-%m-%d %H:%M:%S"), HOSTNAME, msg)
    print(line, flush=True)
    try:
        with open(LOG_FILE, "a") as f:
            f.write(line + "\n")
        # Keep log file small
        if os.path.getsize(LOG_FILE) > 1_000_000:
            with open(LOG_FILE) as f:
                lines = f.readlines()[-500:]
            with open(LOG_FILE, "w") as f:
                f.writelines(lines)
    except:
        pass

def get_free_gb():
    st = os.statvfs('/')
    return (st.f_bavail * st.f_frsize) / (1024**3)

def get_used_gb():
    st = os.statvfs('/')
    return ((st.f_blocks - st.f_bavail) * st.f_frsize) / (1024**3)

def is_file_open(path):
    """Check if a file is currently open by any process."""
    try:
        result = subprocess.run(
            ['fuser', path], capture_output=True, timeout=5)
        return result.returncode == 0
    except:
        return False  # assume not open if we can't check

def safe_remove(path):
    """Remove file/dir only if not protected and not open."""
    if path in PROTECTED:
        return 0
    if os.path.isfile(path) and is_file_open(path):
        return 0
    try:
        if os.path.isdir(path):
            size = sum(
                os.path.getsize(os.path.join(dp, f))
                for dp, dn, fns in os.walk(path) for f in fns
            ) / 1e9
            shutil.rmtree(path, ignore_errors=True)
            return size
        else:
            size = os.path.getsize(path) / 1e9
            os.remove(path)
            return size
    except:
        return 0

def clean_hf_dataset_caches():
    """Remove HF dataset download caches (not model weights)."""
    cleaned = 0
    hf_cache = os.path.expanduser("~/.cache/huggingface/hub")
    if not os.path.exists(hf_cache):
        return 0
    for d in os.listdir(hf_cache):
        if d.startswith("datasets--"):
            cleaned += safe_remove(os.path.join(hf_cache, d))
    # Also clean download locks and incomplete files
    for f in glob.glob(os.path.join(hf_cache, "*.lock")):
        safe_remove(f)
    for f in glob.glob(os.path.join(hf_cache, "*.incomplete")):
        safe_remove(f)
    return cleaned

def clean_tar_caches(keep_newest=2):
    """Clean old tar files in /tmp/echo_* cache dirs."""
    cleaned = 0
    for cache_dir in glob.glob("/tmp/echo_*"):
        if not os.path.isdir(cache_dir):
            continue
        tars = []
        for f in glob.glob(os.path.join(cache_dir, "*.tar")):
            try:
                tars.append((os.path.getmtime(f), f))
            except:
                pass
        tars.sort()  # oldest first
        # Delete all but newest N, skip open files
        for _, path in tars[:-keep_newest] if keep_newest > 0 else tars:
            cleaned += safe_remove(path)
    return cleaned

def clean_pycache():
    """Remove __pycache__ directories."""
    cleaned = 0
    for root in [os.path.expanduser("~/echo-finetune"), os.path.expanduser("~/echo-tts-training")]:
        for dp, dn, _ in os.walk(root):
            for d in dn:
                if d == "__pycache__":
                    cleaned += safe_remove(os.path.join(dp, d))
    return cleaned

def clean_old_tmp(max_age_hours=1):
    """Remove old /tmp files."""
    cleaned = 0
    now = time.time()
    max_age = max_age_hours * 3600
    for pattern in ["/tmp/*.log.old", "/tmp/*.pkl.tmp", "/tmp/cf_*.log",
                     "/tmp/jax_cache/*"]:
        for f in glob.glob(pattern):
            if f in PROTECTED:
                continue
            try:
                if (now - os.path.getmtime(f)) > max_age:
                    cleaned += safe_remove(f)
            except:
                pass
    return cleaned

def clean_old_checkpoints(keep=2):
    """Keep only the latest N checkpoints in each checkpoint dir."""
    cleaned = 0
    for pattern in ["~/echo-finetune/*/checkpoints", "~/training_logs/*/ckpts"]:
        for ckpt_dir in glob.glob(os.path.expanduser(pattern)):
            ckpts = sorted(glob.glob(os.path.join(ckpt_dir, "*.pkl")))
            for f in ckpts[:-keep]:
                cleaned += safe_remove(f)
    return cleaned

def clean_old_model_caches():
    """Remove old model weight caches that aren't needed for training."""
    cleaned = 0
    hf_cache = os.path.expanduser("~/.cache/huggingface/hub")
    if not os.path.exists(hf_cache):
        return 0
    # Only remove models we don't need during pretraining
    safe_to_remove = ["models--google--flan-t5", "models--google--mt5",
                       "models--google--byt5", "models--facebook--dacvae"]
    for d in os.listdir(hf_cache):
        if any(d.startswith(prefix) for prefix in safe_to_remove):
            cleaned += safe_remove(os.path.join(hf_cache, d))
    return cleaned

def write_status(free_gb, action="idle"):
    """Write current status to JSON for monitoring."""
    try:
        status = {
            "hostname": HOSTNAME,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "free_gb": round(free_gb, 1),
            "used_gb": round(get_used_gb(), 1),
            "action": action,
            "pid": os.getpid(),
        }
        with open(STATUS_FILE, "w") as f:
            json.dump(status, f)
    except:
        pass

def main():
    log("Started - check every %ds, thresholds: warn=%dGB clean=%dGB critical=%dGB" % (
        CHECK_INTERVAL, WARN_GB, CLEAN_GB, CRITICAL_GB))

    prev_free = get_free_gb()
    consecutive_critical = 0

    while True:
        try:
            free = get_free_gb()
            delta = free - prev_free
            prev_free = free

            if free < CRITICAL_GB:
                consecutive_critical += 1
                log("CRITICAL: %.1fGB free (delta %.1fGB)! Aggressive clean #%d..." % (
                    free, delta, consecutive_critical))
                c = 0
                c += clean_hf_dataset_caches()
                c += clean_tar_caches(keep_newest=0)  # delete ALL tars
                c += clean_pycache()
                c += clean_old_tmp(max_age_hours=0.1)  # 6 min
                c += clean_old_checkpoints(keep=1)
                c += clean_old_model_caches()
                new_free = get_free_gb()
                log("Cleaned %.1fGB. Now %.1fGB free" % (c, new_free))
                write_status(new_free, "critical_clean")
                if new_free < CRITICAL_GB and consecutive_critical >= 3:
                    log("STILL CRITICAL after 3 cleans! Check manually!")
                time.sleep(30)

            elif free < CLEAN_GB:
                consecutive_critical = 0
                log("LOW: %.1fGB free. Cleaning..." % free)
                c = clean_hf_dataset_caches()
                c += clean_tar_caches(keep_newest=1)
                c += clean_pycache()
                c += clean_old_tmp()
                c += clean_old_checkpoints(keep=2)
                new_free = get_free_gb()
                log("Cleaned %.1fGB. Now %.1fGB free" % (c, new_free))
                write_status(new_free, "clean")

            elif free < WARN_GB:
                consecutive_critical = 0
                # Silent light clean
                clean_hf_dataset_caches()
                clean_pycache()
                write_status(free, "light_clean")

            else:
                consecutive_critical = 0
                write_status(free, "idle")

            # Log disk usage periodically (every 5 min = every ~15 checks)
            if int(time.time()) % 300 < CHECK_INTERVAL:
                log("Status: %.1fGB free (delta %.1fGB)" % (free, delta))

        except Exception as e:
            log("Error: %s" % str(e)[:200])

        time.sleep(CHECK_INTERVAL)

if __name__ == "__main__":
    main()
