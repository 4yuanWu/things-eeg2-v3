"""AutoDL 环境自检与 THINGS-EEG2 分批下载。下载阶段只用标准库，不反序列化 EEG。"""
import argparse
import hashlib
import http.client
from pathlib import Path
import shutil
import sys
import time
from urllib.request import Request, urlopen

ROOT = Path("/root/autodl-tmp")
EEG = "https://huggingface.co/datasets/LidongYang/EEG_Image_decode/resolve/dbe34bb2407164f70883c661c76664f0d596e522/"
NICE = "https://raw.githubusercontent.com/eeyhsong/NICE-EEG/a7709d81af9c4971c711b03fbee4e09e01477c4b/"
# EEG 使用仓库公布的 LFS SHA-256，图像特征使用已核对形状的文件摘要。
FILES = {
    'Preprocessed_data_250Hz/sub-01/preprocessed_eeg_test.npy': (2016003002, '0489b80781c1a79afa2f952309af30c4a8c1396c5518cdb316b4f3b251a154b9'),
    'Preprocessed_data_250Hz/sub-01/preprocessed_eeg_training.npy': (8336163007, 'a6a023c7d8983690aba43f2eaf2e9982739bc0f51981e2e392cb89e014698237'),
    'Preprocessed_data_250Hz/sub-02/preprocessed_eeg_test.npy': (2016003002, '951ba71502ef10c025e33471f22d9c7944780b997d673400e88e4716043f9408'),
    'Preprocessed_data_250Hz/sub-02/preprocessed_eeg_training.npy': (8336163007, 'be1becfde2d659d11368f930d1b822c21fc4fb28a19bb95c7f4dc192f5d9b9d0'),
    'Preprocessed_data_250Hz/sub-03/preprocessed_eeg_test.npy': (2016003002, '179a29b277563e9b2d7929fa0076eefde755a9f9ddc3213fd3bb84dd8aeab0fd'),
    'Preprocessed_data_250Hz/sub-03/preprocessed_eeg_training.npy': (8336163007, '25d52e758241e2622ec903fb78280c33b6f7fadd223016baabbc1c85489deb62'),
    'Preprocessed_data_250Hz/sub-04/preprocessed_eeg_test.npy': (2016003002, 'cba83bc49213f8783d29e1717e63c0b429967601ea417adf6671dbfd2336c03e'),
    'Preprocessed_data_250Hz/sub-04/preprocessed_eeg_training.npy': (8336163007, 'a658b1a82504f6f426a53a4a3ac28601b9988ec109b676d85b211a57a13d3e27'),
    'Preprocessed_data_250Hz/sub-05/preprocessed_eeg_test.npy': (2016003002, '82200125cb50924c66ce05748e4abe351821aa41907e96583d62862614fb9740'),
    'Preprocessed_data_250Hz/sub-05/preprocessed_eeg_training.npy': (8336163007, 'b9ac68b2bb0d9469d0d8570874f6be9b7d135c031655409c67510907da6fe7c5'),
    'Preprocessed_data_250Hz/sub-06/preprocessed_eeg_test.npy': (2016003002, '6a44e65e272fc9d5eb0e29f501cd8f20cde07483bb3acb5103dced124b4bfb67'),
    'Preprocessed_data_250Hz/sub-06/preprocessed_eeg_training.npy': (8336163007, '940ca2c6a40b24fd082c5844f146e694e80d3595101679ab7ccb3a9afff24e79'),
    'Preprocessed_data_250Hz/sub-07/preprocessed_eeg_test.npy': (2016003002, '817fba7310acbc80230c85b8c6af8e5be59987394df6124b28f3ae8b4e5f9f54'),
    'Preprocessed_data_250Hz/sub-07/preprocessed_eeg_training.npy': (8336163007, 'ba446573a787a98462d4b0ab09923b9b7452a542c19d60cfd97ceffbbc5d71da'),
    'Preprocessed_data_250Hz/sub-08/preprocessed_eeg_test.npy': (2016003002, 'ed94eecd82ffdb125a497d79685da08e94b1411d18c339d461fb930f2d160710'),
    'Preprocessed_data_250Hz/sub-08/preprocessed_eeg_training.npy': (8336163007, '1ddd73ef392883004c384cda1fdf7ef7a95e2078fba8e49293bcf381c1c762c2'),
    'Preprocessed_data_250Hz/sub-09/preprocessed_eeg_test.npy': (2016003002, 'e1fafda025c7b494f55c1b94d9d90d40bcecaf1960ec1dbecfc922e3583f5ac1'),
    'Preprocessed_data_250Hz/sub-09/preprocessed_eeg_training.npy': (8336163007, '421e23e5006042a3a76cbccf53b0329d06f3b8b677a079ec3ec27693e59cdb8e'),
    'Preprocessed_data_250Hz/sub-10/preprocessed_eeg_test.npy': (2016003002, 'c4babd3bc2fe7066c2cc2707259a41b267e03d13bc6d062272e820b20aa9e8e9'),
    'Preprocessed_data_250Hz/sub-10/preprocessed_eeg_training.npy': (8336163007, 'ab043e48057258bab478bebf8796c36787306a3cd08a0ca5f8f2492ee9f23e76'),
    'dnn_feature/center_clip.npy': (614528, '40286760c0559dcc644aa13e9914508b2ec55a795cee46473e786e61a4406060'),
    'dnn_feature/clip_feature_maps_training.npy': (50811008, '85fe0038b117d99e2fcba3f83e8eb7fbd81bc32b3c07a7056dbb6789f57b944e'),
}


def check_gpu():
    import torch
    print("Python", sys.version.split()[0], "PyTorch", torch.__version__, "CUDA", torch.version.cuda)
    if not torch.cuda.is_available():
        raise SystemExit("未检测到 GPU。无卡模式可直接运行 sample 或 all，验卡需正常开机。")
    print(torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))
    x = torch.ones((256, 256), device="cuda", requires_grad=True)
    (x @ x).mean().backward()
    if not torch.allclose(x.grad, torch.full_like(x, 2.0 / 256)):
        raise SystemExit("GPU 计算结果异常")
    print("GPU 前向和反向计算通过")


def verify(path, key):
    size, expected = FILES[key]
    digest = hashlib.sha256()
    if path.stat().st_size != size:
        raise SystemExit(f"文件长度异常，请检查 {path}")
    with path.open("rb") as src:
        for block in iter(lambda: src.read(4 * 1024**2), b""):
            digest.update(block)
    if digest.hexdigest() != expected:
        raise SystemExit(f"校验失败，请隔离该文件再重试 {path}")
    print("SHA-256 通过", key, flush=True)


def download(folder, key):
    target = folder / key
    if target.exists():
        verify(target, key)
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_suffix(".npy.part")
    size = FILES[key][0]
    url = (NICE if key.startswith("dnn_feature/") else EEG) + key
    for attempt in range(5):
        if key.startswith("dnn_feature/") and attempt == 2:
            # 固定提交的 CDN 可能临时返回 503。备用路径仍须通过同一 SHA-256。
            url = "https://raw.githubusercontent.com/eeyhsong/NICE-EEG/main/" + key
        offset = part.stat().st_size if part.exists() else 0
        if offset >= size:
            break
        try:
            req = Request(url, headers={"Range": f"bytes={offset}-"} if offset else {})
            with urlopen(req, timeout=60) as response:
                if response.status == 206:
                    if not response.headers.get("Content-Range", "").startswith(f"bytes {offset}-"):
                        raise OSError("断点位置不匹配")
                elif response.status == 200:
                    offset = 0  # 服务器不支持断点，重新写入临时文件
                else:
                    raise OSError(f"HTTP {response.status}")
                print(key, "起始字节", offset, flush=True)
                last = time.monotonic()
                with part.open("ab" if offset else "wb") as f:
                    while block := response.read(1024**2):
                        f.write(block)
                        if time.monotonic() - last > 15:
                            print(key, f"{f.tell()/size:.1%}", flush=True)
                            last = time.monotonic()
            if part.stat().st_size < size:
                raise OSError("下载中断")
            break
        except (OSError, http.client.HTTPException) as exc:
            print(key, exc, flush=True)
            if attempt == 4:
                raise SystemExit("请检查网络后重新运行同一命令，已保留下载进度。")
            time.sleep(2 ** attempt)
    verify(part, key)
    part.rename(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["gpu", "sample", "all"],
                        help="gpu 验卡，sample 下载 Sub-01 和图像特征，all 下载十人和图像特征")
    default = Path(__file__).resolve().parents[1] / "data"
    if Path(__file__).resolve().parent == ROOT:
        default = ROOT / "things_eeg2" / "data"
    parser.add_argument("--data", type=Path, default=default, help="数据目录，默认在工程下的 data")
    args = parser.parse_args()
    folder = args.data.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(folder).free
    print("数据盘剩余空间 %.1f GB" % (free / 1e9), flush=True)
    if args.mode == "gpu":
        check_gpu()
        return
    keys = [k for k in FILES if k.startswith("dnn_feature/")]
    keys += [k for k in FILES if k.startswith("Preprocessed") and
             (args.mode == "all" or "/sub-01/" in k)]
    needed = sum(FILES[k][0] for k in keys if not (folder / k).exists()
                 and not (folder / k).with_suffix(".npy.part").exists())
    for key in keys:
        part = (folder / key).with_suffix(".npy.part")
        if part.exists() and not (folder / key).exists():
            needed += max(0, FILES[key][0] - part.stat().st_size)
    reserve = 5 if args.mode == "sample" else 18
    if free < needed + reserve * 1_000_000_000:
        raise SystemExit(f"数据盘空间不足，含预留空间需 {needed / 1e9 + reserve:.1f} GB 可用。")
    for key in keys:
        download(folder, key)
    print("全部所选文件已校验", folder)


if __name__ == "__main__":
    main()
