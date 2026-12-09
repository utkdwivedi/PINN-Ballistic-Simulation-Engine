# Heat diffusion along a rod

A unit-length rod starts warmer in the middle than at either end. Both ends stay at zero temperature. How much does the middle cool by time 0.05?

## Make your first plot

You need Python 3.10 or later and a browser to view the plot. The example uses only Python's standard library. If you're starting on GitHub, open the repository's **Code** menu, choose **Download ZIP**, and extract the archive. If you already have a checkout, use that folder.

Open a terminal in the extracted folder or checkout that contains both `README.md` and `examples`. Check that `python --version` prints 3.10 or later, then run:

```sh
python examples/heat_diffusion/heat_diffusion.py
```

Look for `Maximum absolute error: 0.00005422 (limit 0.0001)` and a second line giving the full path to `heat_diffusion.svg`. Open that file in your browser. The orange numerical samples should sit on the blue analytical curve. The midpoint starts at 1 and cools to about 0.6105. Running the command again replaces the plot.

If your terminal cannot find `python`, try `python3 --version` on macOS or Linux, or `py -3 --version` on Windows. Use the same launcher for the example if it reports a supported version. If none is available, [install Python](https://www.python.org/downloads/) and reopen the terminal. A “can't open file” error usually means the terminal is in the wrong folder. Check that you can see the `examples` directory there.

If you're still stuck, [open a bug report](https://github.com/utkdwivedi/PINN-Ballistic-Simulation-Engine/issues/new/choose) with your operating system, Python version, command, and first error message.

## How to check the result

In dimensionless units the equation is ∂u/∂t = ∂²u/∂x². Starting from sin(πx), the exact solution is exp(−π²t) sin(πx). The example uses a forward time step and centered spatial differences on 80 intervals. It chooses the time step so that Δt/Δx² is at most 0.4, below the method's stability limit of 0.5.

The script compares all 81 grid values with the exact solution at the final time. It exits with an error if the maximum absolute difference exceeds 0.0001. A fresh Windows environment running Python 3.12.10 produced an error of 0.00005422 and wrote the plot in 0.013 seconds, excluding interpreter startup.
