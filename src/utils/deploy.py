"""Copy a run's best checkpoint to models/<env_name>.pt."""

import os
import shutil


def save_release_checkpoint(output_dir: str, env_name: str, models_dir: str = "models") -> str | None:
    """returns the destination path, or None if there was nothing to copy"""
    candidates = [
        os.path.join(output_dir, "best_success_rate.pt"),
        os.path.join(output_dir, "best.pt"),
    ]
    src = next((p for p in candidates if os.path.exists(p)), None)
    if src is None:
        print(f"[deploy] no checkpoint found in {output_dir} - nothing to release.")
        return None

    os.makedirs(models_dir, exist_ok=True)
    dst = os.path.join(models_dir, f"{env_name}.pt")

    # keep one backup of the file that is being replaced
    if os.path.exists(dst):
        backup = os.path.join(models_dir, f"{env_name}_replaced_prev.pt")
        shutil.copy2(dst, backup)
        print(f"[deploy] previous {dst} backed up -> {backup}")

    shutil.copy2(src, dst)
    print(f"[deploy] copied {src} -> {dst} (for the next robot simulation run)")
    return dst
