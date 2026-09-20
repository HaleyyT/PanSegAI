"""Register the archived PanSegAI trainer with nnU-Net 2.8.1."""
from importlib.metadata import version
from pathlib import Path
import hashlib

import nnunetv2

NAME = "nnUNetTrainer_PanSegAI_Tversky_100epochs"
EXPECTED_SHA256 = "6b82e108a124da8b386b32c91a2d50a1adba32cfbd4f787ac815ed1a91d60783"


def main():
    if version("nnunetv2") != "2.8.1":
        raise RuntimeError("This model requires nnunetv2==2.8.1.")

    source = Path(__file__).with_name(f"{NAME}.py")
    content = source.read_bytes()
    if hashlib.sha256(content).hexdigest() != EXPECTED_SHA256:
        raise RuntimeError("Trainer source differs from the archived training code.")

    trainer_dir = (
        Path(nnunetv2.__path__[0]) / "training" / "nnUNetTrainer"
    )
    destination = trainer_dir / source.name

    if destination.exists():
        if destination.read_bytes() != content:
            raise RuntimeError(f"Different trainer already exists: {destination}")
    else:
        with destination.open("xb") as handle:
            handle.write(content)

    from nnunetv2.utilities.find_class_by_name import recursive_find_python_class

    discovered = recursive_find_python_class(
        str(trainer_dir), NAME, "nnunetv2.training.nnUNetTrainer"
    )
    if discovered is None:
        raise RuntimeError("Trainer copied, but nnU-Net discovery failed.")

    print("Archived source integrity: PASS")
    print("nnU-Net trainer discovery: PASS")
    print("Registered:", destination)
    print("No model loaded or training started.")


if __name__ == "__main__":
    main()
