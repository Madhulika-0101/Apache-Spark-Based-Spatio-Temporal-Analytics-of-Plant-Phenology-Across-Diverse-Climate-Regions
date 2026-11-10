"""
SMOKE-TEST ONLY.  Generates a SYNTHETIC Parquet dataset that mimics the *layout and schema*
of the Assignment-1 analytical dataset (Hive-partitioned by year/siteID, 15 physical columns,
join fan-out duplicates on `uid`).  It exists purely so the LA-2 notebook can be executed
end-to-end in CI / on a laptop without the 1.8 GB NEON download.

NOTHING produced from this data is a scientific result.  Never report outputs of a run
that points at this folder.

Usage:  python tools/make_smoke_test_parquet.py  smoke_parquet
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

out = Path(sys.argv[1] if len(sys.argv) > 1 else "smoke_parquet")
rng = np.random.default_rng(42)
SITES = ["HARV", "UNDE", "GRSM", "KONZ", "CPER", "CLBJ", "NIWO", "ONAQ", "SOAP", "BONA"]
PHENOS = ["Leaves", "Open flowers", "Colored leaves", "Breaking leaf buds"]
PEAK = {"Leaves": 190, "Open flowers": 160, "Colored leaves": 280, "Breaking leaf buds": 120}
FIRST_YEAR = {s: 2014 for s in SITES}
FIRST_YEAR.update({"NIWO": 2016, "ONAQ": 2016, "SOAP": 2017, "BONA": 2017})
LAST_YEAR = 2024
N_IND = 12

for site in SITES:
    inds = [f"NEON.PLA.D00.{site}.{i:05d}" for i in range(N_IND)]
    for year in range(FIRST_YEAR[site], LAST_YEAR + 1):
        rows = []
        # weekly visits in the growing season, 4-weekly otherwise (none in winter at NIWO/BONA)
        days = list(range(100, 300, 7)) + ([] if site in ("NIWO", "BONA") else list(range(20, 100, 28)) + list(range(300, 360, 28)))
        for doy in days:
            date = pd.Timestamp(year=year, month=1, day=1) + pd.Timedelta(days=doy - 1 + int(rng.integers(0, 3)))
            for ph in PHENOS:
                p = float(np.exp(-0.5 * ((doy - PEAK[ph]) / 35.0) ** 2))
                for ind in inds:
                    u = rng.random()
                    st = "missed" if u < 0.03 else "uncertain" if u < 0.06 else ("yes" if rng.random() < p else "no")
                    uid = f"{site}-{date:%Y%m%d}-{ind[-5:]}-{ph[:3]}"
                    fan = int(rng.integers(1, 4))          # simulated join fan-out
                    for k in range(fan):
                        rows.append(dict(
                            uid=uid, plotID=f"{site}_{int(ind[-5:]) % 3:03d}", individualID=ind,
                            species=f"Species {k}" if rng.random() < .2 else "Species 0",
                            date=date.date(), month=date.month, dayOfYear=date.dayofyear,
                            phenophaseName=ph, phenophaseStatus=st,
                            is_active=int(st == "yes"), is_missed=int(st == "missed"),
                            phenophaseIntensity=None if rng.random() < .75 else "10 to 100",
                            intensity_numeric=np.nan, phenophaseIntensityDefinition=None,
                            dataQF="legacyData" if rng.random() < .1 else None))
        df = pd.DataFrame(rows)
        d = out / f"year={year}" / f"siteID={site}"
        d.mkdir(parents=True, exist_ok=True)
        df.to_parquet(d / "part-00000.snappy.parquet", index=False, compression="snappy")
print("synthetic smoke-test dataset written to", out.resolve())
