from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "examples"
OUTPUT.mkdir(parents=True, exist_ok=True)


def _dataset(
    project: str,
    classes: list[str],
    centers: list[float],
    fluorescence: tuple[str, str],
    absorbance: str,
) -> pd.DataFrame:
    rng = np.random.default_rng(20261012 if project == "tetracycline" else 20261013)
    rows = []
    for class_index, (label, center) in enumerate(zip(classes, centers)):
        for batch_index in range(1, 6):
            batch_shift = rng.normal(0, 0.12)
            for prep_index in range(1, 3):
                prep_id = f"{label}-B{batch_index}-P{prep_index}"
                prep_shift = rng.normal(0, 0.08)
                for replicate in range(1, 3):
                    noise = rng.normal(0, 0.035, size=12)
                    t0 = 24.8 + 0.15 * batch_shift + noise[6]
                    delta_t = 1.4 + center * 0.72 + prep_shift + noise[7]
                    slope = delta_t / 32 + noise[8] * 0.03
                    i2 = 80 + 5 * center + noise[5] * 8
                    ratio = 0.55 + center * 0.28 + prep_shift * 0.05
                    row = {
                        "sample_id": f"{prep_id}-R{replicate}",
                        "measurement_id": f"M-{prep_id}-{replicate}",
                        "preparation_id": prep_id,
                        "batch_id": f"B{batch_index}",
                        "analyte": label,
                        "concentration": 10 + class_index * 5,
                        "concentration_unit": "uM",
                        "matrix": "buffer",
                        "R": 205 - center * 20 + batch_shift + noise[0] * 5,
                        "G": 175 + center * 12 - batch_shift + noise[1] * 5,
                        "B": 145 + center * 18 + noise[2] * 5,
                        absorbance: 0.18
                        + center * 0.22
                        + prep_shift * 0.02
                        + noise[3] * 0.02,
                        fluorescence[0]: i2 * ratio + noise[4] * 3,
                        fluorescence[1]: i2,
                        "T0": t0,
                        "Tmax": t0 + delta_t,
                        "T_0s": t0,
                        "T_10s": t0 + slope * 10 + noise[9] * 0.03,
                        "T_20s": t0 + slope * 20 + noise[10] * 0.03,
                        "T_30s": t0 + slope * 30 + noise[11] * 0.03,
                    }
                    rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    tetracycline = _dataset(
        "tetracycline",
        ["TC", "CTC", "OTC", "DOX"],
        [0.7, 1.5, 2.3, 3.1],
        ("I360", "I560"),
        "A652",
    )
    amino = _dataset(
        "amino-acid",
        ["Gly", "Cys", "Lys", "Asp"],
        [0.5, 1.3, 2.1, 2.9],
        ("I450", "I520"),
        "A520",
    )
    tetracycline.to_csv(
        OUTPUT / "tetracycline_demo.csv", index=False, encoding="utf-8-sig"
    )
    amino.to_csv(OUTPUT / "amino-acid_demo.csv", index=False, encoding="utf-8-sig")
    print(
        f"Wrote {len(tetracycline)} tetracycline rows and {len(amino)} amino-acid rows to {OUTPUT}"
    )


if __name__ == "__main__":
    main()
