"""Run and check a 256x256 f32-input/f32-output Tile Gaussian blur."""

from __future__ import annotations

import argparse
import os
from collections.abc import Sequence

import torch
import torch.nn.functional as F

from cuda_tile_runner import launch


_IMAGE_SIZE = 256
_TILE_SIZE = 16


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Launch a CUDA Tile Gaussian-blur kernel and check its result."
        )
    )
    parser.add_argument(
        "bytecode",
        type=os.fsdecode,
        help="path to a CUDA Tile IR bytecode file",
    )
    parser.add_argument(
        "--grid",
        nargs=3,
        type=int,
        metavar=("X", "Y", "Z"),
        default=(16, 16, 1),
        help="logical launch grid (default: 16 16 1)",
    )
    args = parser.parse_args(argv)

    expected_grid = (_IMAGE_SIZE // _TILE_SIZE, _IMAGE_SIZE // _TILE_SIZE, 1)
    if tuple(args.grid) != expected_grid:
        parser.error(
            f"this fixed-size kernel requires --grid "
            f"{expected_grid[0]} {expected_grid[1]} {expected_grid[2]}"
        )

    try:
        import torch
    except ImportError as exc:
        parser.error(f"PyTorch is required: {exc}")

    if not torch.cuda.is_available():
        parser.error("PyTorch does not have access to a CUDA GPU")

    device = torch.device("cuda:0")
    element_count = _IMAGE_SIZE * _IMAGE_SIZE
    tiles_per_dimension = _IMAGE_SIZE // _TILE_SIZE

    # Create a deterministic image with spatial variation.
    base = torch.arange(
        element_count, dtype=torch.float32, device=device
    ).reshape(
        tiles_per_dimension,
        tiles_per_dimension,
        _TILE_SIZE,
        _TILE_SIZE,
    )
    base = base.permute(0, 2, 1, 3).reshape(_IMAGE_SIZE, _IMAGE_SIZE)
    input_image = (base / (element_count - 1)).to(torch.float32)

    # Materialize the replicate border consumed by the Tile kernel.
    kernel_input = F.pad(
        input_image.unsqueeze(0).unsqueeze(0),
        (1, 1, 1, 1),
        mode="replicate",
    ).squeeze(0).squeeze(0).contiguous()

    output = torch.zeros((_IMAGE_SIZE, _IMAGE_SIZE), dtype=torch.float32, device=device)

    stream = torch.cuda.current_stream(device)
    launch(
        args.bytecode,
        kernel_input,
        output,
        grid=tuple(args.grid),
        stream=stream,
        device=device.index,
    )

    actual = output.cpu()

    # Reference uses the same 3x3 kernel and replicate-border policy.
    kernel = torch.tensor(
        [[0.0625, 0.125, 0.0625], [0.125, 0.25, 0.125], [0.0625, 0.125, 0.0625]],
        dtype=torch.float32,
        device="cpu",
    ).reshape(1, 1, 3, 3)

    inp = input_image.cpu().unsqueeze(0).unsqueeze(0)  # shape: 1,1,H,W
    inp_padded = F.pad(inp, (1, 1, 1, 1), mode="replicate")
    expected = F.conv2d(inp_padded, kernel, padding=0).squeeze(0).squeeze(0)

    is_finite = torch.isfinite(actual)
    if not torch.all(is_finite).item():
        nonfinite_count = torch.count_nonzero(~is_finite).item()
        print(
            "Gaussian blur result is incorrect "
            f"({nonfinite_count} non-finite output values)."
        )
        return 1

    matches = torch.allclose(actual, expected, rtol=1e-3, atol=1e-3)

    if matches:
        print("Gaussian blur result is correct.")
        return 0

    max_absolute_error = torch.max(torch.abs(actual - expected)).item()
    print(f"Gaussian blur result is incorrect (maximum absolute error: {max_absolute_error}).")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
