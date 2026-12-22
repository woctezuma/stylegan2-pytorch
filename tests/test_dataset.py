from io import BytesIO

import lmdb
import numpy as np
import pytest
from PIL import Image
from torchvision import transforms

from dataset import MultiResolutionDataset


def make_lmdb(path, n_images):
    env = lmdb.open(str(path), map_size=16 * 1024 * 1024)
    rng = np.random.RandomState(0)

    with env.begin(write=True) as txn:
        txn.put("length".encode("utf-8"), str(n_images).encode("utf-8"))

        for i in range(n_images):
            array = rng.randint(0, 256, size=(8, 8, 3), dtype=np.uint8)
            buffer = BytesIO()
            Image.fromarray(array).save(buffer, format="JPEG")
            key = f"256-{str(i).zfill(5)}".encode("utf-8")
            txn.put(key, buffer.getvalue())

    env.close()


def test_len_and_getitem(tmp_path):
    make_lmdb(tmp_path / "data", 2)
    dataset = MultiResolutionDataset(
        str(tmp_path / "data"), transform=transforms.ToTensor(), resolution=256
    )

    assert len(dataset) == 2
    assert dataset[0].shape == (3, 8, 8)


def test_missing_key_raises_clear_error(tmp_path):
    make_lmdb(tmp_path / "data", 1)
    dataset = MultiResolutionDataset(
        str(tmp_path / "data"), transform=transforms.ToTensor(), resolution=256
    )

    with pytest.raises(IOError, match="256-00001"):
        dataset[1]
