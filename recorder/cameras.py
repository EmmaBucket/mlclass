"""
The cameras this Mac has right now, in the order OpenCV numbers them.

Separate from record.py so the home screen can list them without waiting for
OpenCV and MediaPipe to load. `python -m recorder.cameras` prints them as JSON.
"""
import json
import subprocess


def camera_inventory():
    """Cameras in AVFOUNDATION ORDER -- the same order OpenCV indexes -- without
    opening any of them (no camera light, no iPhone chime). [(name, uid), ...]

    Why not system_profiler (what this used to use): it OMITS Continuity
    cameras entirely. With an iPhone connected, system_profiler said
    [FaceTime, C920] while OpenCV saw [FaceTime, C920, iPhone] -- or a
    different order again -- so "position 1" meant two different cameras and
    picking the monitor webcam opened the phone.
    """
    try:                                    # PyObjC ships with Anaconda
        import objc
        ns = {}
        objc.loadBundle("AVFoundation", ns,
                        bundle_path="/System/Library/Frameworks/AVFoundation.framework")
        devs = ns["AVCaptureDevice"].devicesWithMediaType_("vide")
        got = [(str(d.localizedName()), str(d.uniqueID())) for d in devs]
        if got:
            return got
    except Exception:
        pass
    try:                                    # fallback: misses Continuity cameras
        out = subprocess.run(["system_profiler", "-json", "SPCameraDataType"],
                             capture_output=True, text=True, timeout=15).stdout
        cams = json.loads(out).get("SPCameraDataType", [])
        return [(c.get("_name", "?"), c.get("spcamera_unique-id", c.get("_name", "?")))
                for c in cams]
    except Exception:
        return []


if __name__ == "__main__":
    print(json.dumps([name for name, _ in camera_inventory()]))
