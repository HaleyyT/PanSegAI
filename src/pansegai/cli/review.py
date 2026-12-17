"""Interactive `pansegai review` walkthrough.

The flow of the real app: choose a scan, let PanSegAI generate the
pancreas mask, choose a plane and slice, save the mask, then optionally
save visualisations of it. The scan is genuinely validated (real
existence/format checks via `pansegai.visualization.slices`).

Live automatic segmentation isn't connected in this build, so the
"generated" mask and its pictures come from the bundled sample pair in
`prototype/assets` rather than being computed from your file. This is
stated plainly when the mask is generated, once.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np

from pansegai.visualization import slices


_PACKAGED_ASSETS = Path(__file__).resolve().parents[1] / "web" / "static" / "assets"
ASSETS_DIR = _PACKAGED_ASSETS if _PACKAGED_ASSETS.is_dir() else Path(__file__).resolve().parents[3] / "prototype" / "assets"
SAMPLE_SCAN = ASSETS_DIR / "ct_scan.nii.gz"
SAMPLE_MASK = ASSETS_DIR / "pancreas_mask.nii.gz"
# Shown in prompts/examples: a short, realistic-looking relative path
# (works when run from the repo root).
SAMPLE_SCAN_EXAMPLE = "prototype/assets/ct_scan.nii.gz"
DEFAULT_OUTPUT_DIR = "pansegai_output"

WIDTH = 62


def box(*lines: str, centre: bool = False) -> None:
    print("┌" + "─" * (WIDTH - 2) + "┐")
    for line in lines:
        body = line.center(WIDTH - 2) if centre else f"  {line}".ljust(WIDTH - 2)
        print("│" + body + "│")
    print("└" + "─" * (WIDTH - 2) + "┘")


def banner() -> None:
    box("PanSegAI — pancreas segmentation review")


def farewell(saved: list[Path], *, interrupted: bool = False) -> None:
    print()
    box(
        "",
        "Thank you for using PanSegAI",
        "",
        "Exiting early — see you next time." if interrupted else "Session complete — see you next time.",
        "",
        centre=True,
    )

    if saved:
        print(f"\nYour files ({len(saved)}):")
        for path in saved:
            print(f"  ✓ {path}")

    else:
        print("\nNo files were saved this session.")

    print("\nResearch and review use only — not a clinical tool.\n")


def section(title: str) -> None:
    print()
    print(f"── {title} " + "─" * max(0, WIDTH - 4 - len(title)))


def intro() -> None:
    print(
        "\nLoad a scan, PanSegAI generates the pancreas mask, and you choose\n"
        "which slice to save and view.\n"
        "A value in [brackets] is the default — press Enter to accept it,\n"
        "or type your own.\n"
    )


def prompt(message: str, default: str = "") -> str:
    suffix = f" [{default}]" if default else ""
    try:
        raw = input(f"{message}{suffix}: ").strip()

    except EOFError:
        raw = ""

    return raw or default


def confirm(message: str, default: str = "n") -> bool:
    return prompt(f"{message} (y/n)", default=default).lower() in {"y", "yes"}


def choose_option(label: str, options: dict[str, str], default: str) -> str:
    keys = list(options)
    hint = ", ".join(keys[:-1]) + f" or {keys[-1]}"

    while True:
        choice = prompt(f"Pick {hint}", default=default)

        if choice in options:
            return options[choice]

        print(f"Not a valid {label} — pick {hint}.")


def load_scan_step() -> tuple[object, np.ndarray]:
    section("1. Choose a scan")

    print(f"(e.g. {SAMPLE_SCAN_EXAMPLE})")

    while True:
        raw = prompt("Path to a scan", SAMPLE_SCAN_EXAMPLE)
        is_sample = raw.strip().lower() in {"sample", SAMPLE_SCAN_EXAMPLE}
        path = SAMPLE_SCAN if is_sample else Path(raw)

        try:
            image, data = slices.load_scan(path)
            shown_path = SAMPLE_SCAN_EXAMPLE if is_sample else path
            print(f"Loaded {shown_path} — {data.shape[0]}x{data.shape[1]}x{data.shape[2]}")
            return image, data

        except ValueError as exc:
            print(f"That doesn't look like a valid scan file: {exc}")


def generate_mask_step() -> None:
    print("\nGenerating pancreas mask...")
    print("Live segmentation isn't connected in this build — the mask is a")
    print("representative sample result, not one computed from your scan.")


def choose_axis() -> str:
    section("2. Choose a plane")
    print("  1) Axial")
    print("  2) Coronal")
    print("  3) Sagittal")
    return choose_option("choice", {"1": "axial", "2": "coronal", "3": "sagittal"}, default="1")


def choose_slice(shape: tuple[int, int, int], axis: str) -> int:
    section("3. Choose a slice")
    count = slices.slice_count(shape, axis)
    default_index = slices.middle_slice(shape, axis)
    print(f"({axis} has {count} slices, numbered 0-{count - 1})")

    while True:
        raw = prompt("Slice index", default=str(default_index))

        try:
            index = int(raw)

        except ValueError:
            print("Enter a whole number.")
            continue

        if not (0 <= index < count):
            print(f"Slice must be between 0 and {count - 1}.")
            continue

        return index


def choose_output_folder() -> Path:
    while True:
        raw = prompt("Folder to save into", default=DEFAULT_OUTPUT_DIR)
        folder = Path(raw).expanduser()

        if folder.exists() and not folder.is_dir():
            print(f"'{folder}' is a file, not a folder. Enter a folder path.")
            continue

        return folder


SAVED: list[Path] = []  # every file written this session, for the farewell screen


def write_output(target: Path, write) -> bool:
    """Run `write(target)` unless the user declines to overwrite; report errors."""
    if target.exists() and not confirm(f"{target} already exists. Overwrite?"):
        print("Skipped.")
        return False

    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        write(target)

    except (OSError, ValueError) as exc:
        print(f"Couldn't save to {target}: {exc}")
        return False

    if target not in SAVED:
        SAVED.append(target)

    return True


def render_sample(mode: str, axis: str, index: int) -> tuple[np.ndarray, int]:
    """Render one slice of the bundled sample result; returns (rgb, slice used)."""
    scan_image, scan_data = slices.load_scan(SAMPLE_SCAN)
    mask_data = slices.load_mask(SAMPLE_MASK, reference=scan_image)

    if not (0 <= index < slices.slice_count(scan_data.shape, axis)):
        index = slices.middle_slice(scan_data.shape, axis)

    scan_plane = slices.extract_slice(scan_data, axis, index)
    mask_plane = slices.extract_slice(mask_data, axis, index)
    return slices.render_slice(scan_plane, mask_plane, mode=mode), index


def save_mask_step() -> Path:
    section("4. Choose where to save the mask")
    print("(the mask is saved as pancreas_mask.nii.gz in this folder)")
    folder = choose_output_folder()
    target = folder / "pancreas_mask.nii.gz"

    if write_output(target, lambda path: shutil.copyfile(SAMPLE_MASK, path)):
        print(f"Saved mask to: {target}")

    return folder


VISUALISATIONS = {
    "mask": ("mask only", "mask"),
    "overlay": ("scan + mask overlay", "scan_mask_overlay"),
}


def save_visualisation_step(folder: Path, axis: str, index: int) -> None:
    section("5. See a visualisation?")
    default = "3"

    while True:
        print("  1) No thanks")
        print("  2) Mask only")
        print("  3) Scan + mask overlay")
        mode = choose_option("choice", {"1": "none", "2": "mask", "3": "overlay"}, default=default)

        if mode == "none":
            return

        rgb, used = render_sample(mode, axis, index)

        label, name = VISUALISATIONS[mode]
        target = folder / f"visualisation_{name}_{axis}_{used}.png"

        if write_output(target, lambda path: slices.save_slice(rgb, path)):
            print(f"Saved {label}, {axis} slice {used}, to: {target}")

        if not confirm("\nSave another visualisation?"):
            return

        default = "1"
        print()


def run_once() -> None:
    _, scan_data = load_scan_step()
    generate_mask_step()
    axis = choose_axis()
    index = choose_slice(scan_data.shape, axis)
    folder = save_mask_step()
    save_visualisation_step(folder, axis, index)


def run() -> int:
    if not (SAMPLE_SCAN.is_file() and SAMPLE_MASK.is_file()):
        print(f"error: sample files not found in {ASSETS_DIR}. Run this from a checkout of the repo.")
        return 2

    SAVED.clear()
    banner()
    intro()

    try:
        while True:
            run_once()

            if not confirm("\nRun through it again?"):
                break

            print()

    except KeyboardInterrupt:
        print()
        farewell(SAVED, interrupted=True)
        return 130

    farewell(SAVED)
    return 0
