import os
import glob
import subprocess


def _first_free_index():
    devices = set(list(glob.glob("/dev/video*")))
    for i in range(100):
        if (f"/dev/video{i}" not in devices):
            return i
    return -1

def create_new_webcam(label: str = "VirtualCam") -> int:
    idx = _first_free_index()
    if (idx == -1):
        raise RuntimeError(
            "No free /dev/video* slots found (searched video0–video99). "
            "You probably have too many devices or something is leaking v4l2loopback nodes."
        )
    device = f"/dev/video{idx}"

    try:
        subprocess.run(
            [
                "sudo",
                "modprobe",
                "v4l2loopback",
                f"video_nr={idx}",
                f"card_label={label}",
                "exclusive_caps=1",
            ],
            check=True,
        )
    except subprocess.CalledProcessError as e:
        raise RuntimeError(
            "Failed to load v4l2loopback using modprobe. "
            "Check that the sudo and v4l2loopback kernel module are installed."
        )

    if not os.path.exists(device):
        raise RuntimeError(
            f"v4l2loopback claimed success but {device} does not exist. "
            "Kernel or udev might be misconfigured."
        )

    return idx
