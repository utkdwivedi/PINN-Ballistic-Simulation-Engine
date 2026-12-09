"""Compare a finite-difference heat solution with a decaying sine wave."""

import math
import sys
from pathlib import Path
from time import perf_counter


def solve(intervals: int, final_time: float) -> tuple[list[float], list[float]]:
    """Solve u_t = u_xx on the unit interval with both endpoints fixed at zero."""
    steps = math.ceil(final_time * intervals**2 / 0.4)
    ratio = final_time * intervals**2 / steps
    positions = [i / intervals for i in range(intervals + 1)]
    values = [math.sin(math.pi * x) for x in positions]
    values[0] = values[-1] = 0.0
    for _ in range(steps):
        interior = [
            center + ratio * (left - 2 * center + right)
            for left, center, right in zip(values, values[1:], values[2:])
        ]
        values = [0.0, *interior, 0.0]
    return positions, values


def write_plot(path: Path, positions: list[float], values: list[float], exact: list[float]) -> None:
    def point(x: float, y: float) -> str:
        return f"{65 + 560*x:.2f},{230 - 170*y:.2f}"

    curve = " ".join(point(x, y) for x, y in zip(positions, exact))
    dots = []
    for x, y in zip(positions[::4], values[::4]):
        px, py = point(x, y).split(",")
        dots.append(f'<circle cx="{px}" cy="{py}" r="3.5" fill="#bb4b17"/>')
    path.write_text(
        f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 690 315" role="img">
<title>Heat diffusion along a rod at time 0.05</title>
<desc>Analytical curve and numerical samples on a unit rod with cold endpoints.</desc>
<rect width="690" height="315" fill="white"/>
<g font-family="sans-serif" fill="#19252d">
<text x="65" y="29" font-size="20">Temperature along the rod at t = 0.05</text>
<path d="M65 60V230H625" fill="none" stroke="#65747c"/>
<text x="44" y="66">1</text><text x="44" y="234">0</text>
<text x="61" y="251">0</text><text x="620" y="251">1</text>
<text x="310" y="251">Position</text>
<polyline points="{curve}" stroke="#19698a" stroke-width="2.5" fill="none"/>
{"".join(dots)}
<path d="M155 283h32" stroke="#19698a" stroke-width="2.5"/>
<text x="195" y="288">Analytical</text><circle cx="360" cy="283" r="3.5" fill="#bb4b17"/>
<text x="373" y="288">Finite difference</text>
</g></svg>
''',
        encoding="utf-8",
    )


def main() -> int:
    start = perf_counter()
    final_time = 0.05
    positions, values = solve(80, final_time)
    decay = math.exp(-math.pi**2 * final_time)
    exact = [math.sin(math.pi * x) * decay for x in positions]
    error = max(abs(y - reference) for y, reference in zip(values, exact))
    print(f"Maximum absolute error: {error:.8f} (limit 0.0001)")
    if not math.isfinite(error) or error > 0.0001:
        return 1
    output = Path("heat_diffusion.svg")
    write_plot(output, positions, values, exact)
    print(f"Wrote {output.resolve()} in {perf_counter() - start:.3f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
