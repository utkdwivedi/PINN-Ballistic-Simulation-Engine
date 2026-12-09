# Heat diffusion along a rod

A unit-length rod starts warmer in the middle than at either end. Both ends stay at zero temperature. How much does the middle cool by time 0.05?

From the repository root, run this with Python 3.10 or later. It uses only the standard library, runs on a CPU, and needs no datasets.

```sh
python examples/heat_diffusion/heat_diffusion.py
```

Open `heat_diffusion.svg` in the current directory. The orange numerical samples should sit on the blue analytical curve. The midpoint starts at 1 and cools to about 0.6105. Running the command again replaces the plot.

## How to check the result

In dimensionless units the equation is ∂u/∂t = ∂²u/∂x². Starting from sin(πx), the exact solution is exp(−π²t) sin(πx). The example uses a forward time step and centered spatial differences on 80 intervals. It chooses the time step so that Δt/Δx² is at most 0.4, below the method's stability limit of 0.5.

The script compares all 81 grid values with the exact solution at the final time. It exits with an error if the maximum absolute difference exceeds 0.0001. A fresh Windows environment running Python 3.12.10 produced an error of 0.00005422 and wrote the plot in 0.013 seconds, excluding interpreter startup.
