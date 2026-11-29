"""Exercise the optional Gaudi2 magnitude through PyTorch's complex tensor API.

Set GC_KERNEL_PATH to the built library and run once per bridge mode. Supply
--compile in eager mode for a compiled call through the public entry point.
"""
import argparse

import torch
import habana_frameworks.torch.core as htcore

import hpu_complex
from hpu_complex.tpc import enable_tpc_magnitude


def check(run, cpu, device):
    expected = torch.hypot(cpu.real.double(), cpu.imag.double()).float()
    value = run(device)
    assert value.device.type == "hpu" and value.shape == expected.shape
    htcore.mark_step()
    actual = value.cpu()
    assert torch.equal(actual.isnan(), expected.isnan())
    comparable = ~expected.isnan()
    assert torch.equal(actual[comparable].view(torch.int32), expected[comparable].view(torch.int32))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compile", action="store_true")
    args = parser.parse_args()
    hpu_complex.enable()
    assert enable_tpc_magnitude() and enable_tpc_magnitude()
    run = torch.compile(torch.abs, backend="hpu_backend", dynamic=False) if args.compile else torch.abs
    values = torch.tensor([0, -2147483648, 1, 2, 0x007fffff, 0x00800000, 0x7f7fffff,
                           0x7f800000, 0x7fc00000], dtype=torch.int32).view(torch.float32)
    pairs = torch.cartesian_prod(values, values).contiguous()
    cpu = torch.view_as_complex(pairs)
    hpu = torch.view_as_complex(pairs.to("hpu"))
    for source, target in [(cpu, hpu), (cpu[3:], hpu[3:]), (cpu[0], hpu[0]),
                           (cpu[1:1], hpu[1:1]), (cpu[::3], hpu[::3]),
                           (cpu.view(9, 9).T, hpu.view(9, 9).T)]:
        check(run, source, target)

    # The first two pairs fall on opposite sides of a midpoint that rounds to
    # an exact tie in binary64. The last two are exact ties rounding down and up.
    pair_words = torch.tensor([[0x355362bb, 0x2f68a030], [0x22a281b8, 0x1ccbf70a],
                               [0x77f8f0bb, 0x77a5ef54], [0x5c54d489, 0x5c24727c]], dtype=torch.int32)
    expected_words = torch.tensor([0x355362bb, 0x22a281b9, 0x78159666, 0x5c867ae8], dtype=torch.int32)
    midpoint_values = torch.view_as_complex(pair_words.view(torch.float32).to("hpu"))
    actual = run(midpoint_values)
    htcore.mark_step()
    assert torch.equal(actual.cpu().view(torch.int32), expected_words)

    generator = torch.Generator().manual_seed(311)
    pair = torch.randn(2, 3, 4, 5, 6, 2, generator=generator)
    cpu = torch.view_as_complex(pair)
    hpu = torch.view_as_complex(pair.to("hpu"))
    check(run, cpu.permute(4, 2, 1, 0, 3), hpu.permute(4, 2, 1, 0, 3))
    check(run, cpu.conj(), hpu.conj())

    # A weighted loss exercises the complex abs backward and its sign kernel.
    cpu = cpu.flatten()[:257].detach().requires_grad_()
    hpu = torch.view_as_complex(torch.view_as_real(cpu.detach()).to("hpu")).requires_grad_()
    weights = torch.linspace(-2, 3, cpu.numel())
    ref, = torch.autograd.grad((cpu.abs() * weights).sum(), cpu)
    got, = torch.autograd.grad((run(hpu) * weights.to("hpu")).sum(), hpu)
    htcore.mark_step()
    torch.testing.assert_close(got.cpu(), ref, rtol=2e-6, atol=3e-7)


if __name__ == "__main__":
    main()
