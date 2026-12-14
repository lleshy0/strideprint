"""Split a phyphox recording into an enrollment part and a few probe parts."""

import os

import click
import pandas as pd

FILES = ("Accelerometer.csv", "Gyroscope.csv")
MIN_SECONDS = 12  # one 10 s window plus a margin for resampling


@click.command()
@click.argument("folder")
@click.option("--probes", type=click.IntRange(1, 3), default=2)
@click.option("--trim", default=5.0, help="Seconds cut from the start and the end.")
def main(folder: str, probes: int, trim: float):
    folder = folder.rstrip("/")
    sensors = {file: pd.read_csv(os.path.join(folder, file)) for file in FILES}
    start = max(data.iloc[:, 0].min() for data in sensors.values()) + trim
    end = min(data.iloc[:, 0].max() for data in sensors.values()) - trim

    middle = (start + end) / 2
    probe_seconds = (end - middle) / probes
    if probe_seconds < MIN_SECONDS:
        raise click.ClickException(f"Probes would be {probe_seconds:.1f} s, need at least {MIN_SECONDS} s.")

    names = ["enrollment"] + [f"probe_{i}" for i in range(1, probes + 1)]
    bounds = [start] + [middle + i * probe_seconds for i in range(probes + 1)]
    for name, begin, stop in zip(names, bounds, bounds[1:]):
        os.makedirs(os.path.join(f"{folder}_split", name), exist_ok=True)
        for file, data in sensors.items():
            time = data.iloc[:, 0]
            data[(time >= begin) & (time < stop)].to_csv(os.path.join(f"{folder}_split", name, file), index=False)
        print(f"{name}: {stop - begin:.1f} s")


if __name__ == "__main__":
    main()
