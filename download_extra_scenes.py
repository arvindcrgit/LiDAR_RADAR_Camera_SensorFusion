# Downloads 60 random KITTI scenes that are not in the course selection,
# without the full 40 GB. They show whether the detector also works on
# scenes nobody tuned it for.
import io
import random
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BASE_URL = "https://s3.eu-central-1.amazonaws.com/avg-kitti"
COURSE = Path("data/kitti/data_object_image_2/training/image_2")
OUT = Path("data/kitti_extra")
FOLDERS = {"calib": "txt", "label_2": "txt", "image_2": "png", "velodyne": "bin"}


def pick_frames():
    course = {path.stem for path in COURSE.glob("*.png")}
    if not course:
        raise SystemExit(f"No course pictures in {COURSE}")
    others = [f"{i:06d}" for i in range(7481) if f"{i:06d}" not in course]
    random.seed(1)  # always the same 60
    return random.sample(others, 60)


# lets zipfile read a zip on the web as if it were a local file
class RemoteFile(io.RawIOBase):
    def __init__(self, url):
        self.url = url
        self.pos = 0
        head = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(head, timeout=60) as r:
            self.size = int(r.headers["Content-Length"])

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=io.SEEK_SET):
        start = {io.SEEK_SET: 0, io.SEEK_CUR: self.pos, io.SEEK_END: self.size}[whence]
        self.pos = start + offset
        return self.pos

    def readinto(self, buffer):
        if self.pos >= self.size:
            return 0
        end = min(self.pos + len(buffer), self.size) - 1
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{end}"})
        with urllib.request.urlopen(req, timeout=60) as r:
            data = r.read()
        buffer[:len(data)] = data
        self.pos += len(data)
        return len(data)


def download(job):
    folder, frames = job
    target = OUT / f"data_object_{folder}" / "training" / folder
    target.mkdir(parents=True, exist_ok=True)
    names = [f"{frame}.{FOLDERS[folder]}" for frame in frames]
    missing = [n for n in names if not (target / n).exists()]
    if missing:
        remote = RemoteFile(f"{BASE_URL}/data_object_{folder}.zip")
        with zipfile.ZipFile(io.BufferedReader(remote, 1 << 20)) as z:
            for name in missing:
                (target / name).write_bytes(z.read(f"training/{folder}/{name}"))


if __name__ == "__main__":
    frames = pick_frames()
    jobs = [(folder, frames[i::3]) for folder in FOLDERS for i in range(3)]
    with ThreadPoolExecutor(len(jobs)) as pool:
        list(pool.map(download, jobs))
    print(f"{len(frames)} scenes saved in {OUT}")
