"""Turns the CDC's NHANES 2005-2010 survey files into one table, data/nhanes.csv.

    python nhanes_data.py

Keeps adults aged 21+ (like the Pima dataset) who were not pregnant and had a
fasting glucose test. Sex is 0 for women and 1 for men. In the measurement
columns a 0 means "not measured". Family history is 1 if a close relative had
diabetes, and 0 if not or if the person did not know.
"""
import csv
import struct
from pathlib import Path

FOLDER = Path(__file__).parent / "data" / "nhanes"
OUTPUT = Path(__file__).parent / "data" / "nhanes.csv"
COLUMNS = ["Sex", "Pregnancies", "Glucose", "Blood pressure", "Skin thickness",
           "Insulin", "BMI", "Waist", "Upper blood pressure", "HDL cholesterol",
           "Triglycerides", "Family history", "Age", "Diabetes"]


def ibm_number(raw):
    """SAS files store numbers in an old IBM format. None means missing."""
    raw = raw.ljust(8, b"\0")
    if raw[1:] == b"\0" * 7 and raw[0] != 0:
        return None
    fraction = int.from_bytes(raw[1:], "big") / 2 ** 56
    value = fraction * 16.0 ** ((raw[0] & 127) - 64)
    if value < 1e-70:  # how these files write zero
        return 0.0
    return -value if raw[0] & 128 else value


def read_xpt(path, wanted):
    """Read the wanted columns of a SAS transport file: {person id: {column: value}}."""
    data = path.read_bytes()
    start = data.index(b"HEADER RECORD*******NAMESTR")
    count = int(data[start + 54:start + 58])
    fields, row_length = {}, 0
    for i in range(count):
        entry = data[start + 80 + i * 140:start + 80 + (i + 1) * 140]
        length = struct.unpack(">h", entry[4:6])[0]
        name = entry[8:16].decode("ascii").strip()
        position = struct.unpack(">i", entry[84:88])[0]
        fields[name] = (position, length)
        row_length = max(row_length, position + length)
    missing = [c for c in ["SEQN", *wanted] if c not in fields]
    if missing:
        raise ValueError(f"{path.name} has no column {missing}")

    first = data.index(b"HEADER RECORD*******OBS", start) + 80
    people = {}
    for at in range(first, len(data) - row_length + 1, row_length):
        row = data[at:at + row_length]
        if not row.strip():  # blank padding at the end of the file
            break
        get = lambda c: ibm_number(row[fields[c][0]:sum(fields[c])])
        people[int(get("SEQN"))] = {c: get(c) for c in wanted}
    return people


def build():
    rows = []
    lower = ["BPXDI1", "BPXDI2", "BPXDI3", "BPXDI4"]
    upper = ["BPXSY1", "BPXSY2", "BPXSY3", "BPXSY4"]

    def average(readings, columns):
        known = [v for c in columns if (v := readings.get(c))]
        return round(sum(known) / len(known), 1) if known else 0

    for cycle in "DEF":  # 2005-06, 2007-08, 2009-10
        load = lambda name, cols: read_xpt(FOLDER / f"{name}_{cycle}.xpt", cols)
        demo = load("DEMO", ["RIAGENDR", "RIDAGEYR", "RIDEXPRG"])
        lab = load("GLU", ["LBXGLU", "LBXIN"])
        body = load("BMX", ["BMXBMI", "BMXTRI", "BMXWAIST"])
        pressure = load("BPX", lower + upper)
        diabetes = load("DIQ", ["DIQ010"])
        births = load("RHQ", ["RHQ131", "RHQ160"])
        hdl = load("HDL", ["LBDHDD"])
        fats = load("TRIGLY", ["LBXTR"])
        family = load("MCQ", ["MCQ300C"])  # 1 = close relative had diabetes

        for person, d in demo.items():
            man = d["RIAGENDR"] == 1
            if d["RIDAGEYR"] < 21 or d["RIDEXPRG"] == 1:
                continue
            glucose = lab.get(person, {}).get("LBXGLU")
            # 1 = yes, 2 = no, 3 = borderline (not diagnosed, so counted as no)
            answer = diabetes.get(person, {}).get("DIQ010")
            history = births.get(person, {})
            pregnancies = 0 if man or history.get("RHQ131") == 2 else history.get("RHQ160")
            if glucose is None or answer not in (1, 2, 3):
                continue
            if pregnancies is None or pregnancies >= 77:  # 77/99 = no answer
                continue
            readings = pressure.get(person, {})
            size = body.get(person, {})
            rows.append([
                int(man), round(pregnancies), glucose,
                average(readings, lower),
                size.get("BMXTRI") or 0, lab[person]["LBXIN"] or 0,
                size.get("BMXBMI") or 0, size.get("BMXWAIST") or 0,
                average(readings, upper),
                hdl.get(person, {}).get("LBDHDD") or 0,
                fats.get(person, {}).get("LBXTR") or 0,
                int(family.get(person, {}).get("MCQ300C") == 1),
                round(d["RIDAGEYR"]), int(answer == 1)])

    with open(OUTPUT, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(COLUMNS)
        writer.writerows([[round(v, 2) for v in r] for r in rows])
    return rows


if __name__ == "__main__":
    rows = build()
    print(f"Saved to {OUTPUT.name}:")
    for sex, label in enumerate(["women", "men"]):
        group = [r for r in rows if r[0] == sex]
        print(f"  {len(group)} {label}, {sum(r[-1] for r in group)} with diagnosed diabetes")
    print(f"Fasting glucose 126+ but never diagnosed: "
          f"{sum(r[2] >= 126 and not r[-1] for r in rows)}")
    for i, name in enumerate(COLUMNS[:-1]):
        if name in ("Sex", "Family history"):
            print(f"  {name}: {sum(r[i] for r in rows)} people have a 1")
            continue
        known = [r[i] for r in rows if r[i] or name == "Pregnancies"]
        print(f"  {name:<21}{len(rows) - len(known):>5} missing   lowest {min(known):7.2f}"
              f"   average {sum(known) / len(known):7.2f}   highest {max(known):7.2f}")
