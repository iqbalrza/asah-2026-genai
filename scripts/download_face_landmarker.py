"""Unduh model resmi MediaPipe dari versi yang dipakai dalam Face Match."""

import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
SHA256 = "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff"
DESTINATION = Path(__file__).resolve().parents[1] / "models" / "face_landmarker.task"


def main() -> None:
    if DESTINATION.is_file() and hashlib.sha256(DESTINATION.read_bytes()).hexdigest() == SHA256:
        print(f"Model siap di {DESTINATION}")
        return
    with urlopen(URL, timeout=60) as response:
        data = response.read()
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise SystemExit("Checksum model Face Landmarker tidak sesuai.")
    DESTINATION.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=DESTINATION.parent) as temp:
        model = Path(temp) / DESTINATION.name
        model.write_bytes(data)
        model.replace(DESTINATION)
    print(f"Model siap di {DESTINATION}")


if __name__ == "__main__":
    main()
