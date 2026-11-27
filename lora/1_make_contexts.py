"""
Genere des contextes synthetiques de faits (meme format que src/vlm/sitrep.py::_facts) et les separe par SCENE :
noms de zones et images ne sont partages entre train / val / test.
  python 1_make_contexts.py --img_dir <dossier d'images RGB de scenes diverses> --n 900
"""
import argparse, glob, json, os, random
import numpy as np
from lora_common import *

p = argparse.ArgumentParser()
p.add_argument("--img_dir", required=True)
p.add_argument("--n", type=int, default=900)
p.add_argument("--out", default="lora_data/contexts.json")
a = p.parse_args()
rng = random.Random(0); nrng = np.random.default_rng(0)

communes = ["Badji Mokhtar","Boucheghouf","Dahouara","Hanancha","Ain Souda","Mechroha","Mechtat Mhania","Souk Ahras","Sedrata","Taoura",
 "Bologhine","Sidi Yahia","Bir Mourad Rais","El Harrach","Bab El Oued","Hussein Dey","Birkhadem","Baraki","Draria","Cheraga",
 "Jijel","El Milia","Taher","Ziama Mansouriah","Sidi Abdelaziz","Kaous","Texenna","Chekfa","El Ancer","Settara",
 "Tizi Ouzou","Azazga","Bejaia","Akbou","Sidi Aich","Skikda","Collo","Azzaba","El Harrouch","Annaba",
 "Guelma","Heliopolis","Bouchegouf","Oued Zenati","Constantine","El Khroub","Ain Smara","Mila","Chelghoum Laid","Setif",
 "Medea","Berrouaghia","Blida","Chrea","Boumerdes","Dellys","Tipaza","Cherchell","Chlef","Tenes"]
dairas = ["Daira Boucheghouf","Daira Hammam Nbails","Daira Mechroha","Daira Khezara","Daira Sedrata","Daira El Milia","Daira Taher",
 "Daira Azazga","Daira Akbou","Daira Collo","Daira Azzaba","Daira El Khroub","Daira Berrouaghia","Daira Cherchell","Daira Tenes"]
roads = ["RN 16","RN 44","CW 19","RN 5","CW 12","RN 27","RN 3"]
def zone():
    r = rng.random(); c = rng.choice(communes)
    if r < 0.5: return c, f"{c}, {rng.choice(dairas)}"
    if r < 0.75: return c, c
    return c, f"{c}, {rng.choice(roads)}"

imgs = sorted(glob.glob(os.path.join(a.img_dir, "**", "*.png"), recursive=True) + glob.glob(os.path.join(a.img_dir, "**", "*.jpg"), recursive=True))
assert len(imgs) >= 30, "il faut au moins 30 images differentes"
rng.shuffle(imgs)
ni = len(imgs); img_split = {"train": imgs[: int(.7*ni)], "val": imgs[int(.7*ni): int(.85*ni)], "test": imgs[int(.85*ni):]}
cs = communes[:]; rng.shuffle(cs); nc = len(cs)
com_split = {"train": set(cs[: int(.7*nc)]), "val": set(cs[int(.7*nc): int(.85*nc)]), "test": set(cs[int(.85*nc):])}
share = {"train": .7, "val": .15, "test": .15}

def severity(fp, lp):
    b = max(fp, lp); return "critical" if b > 2 else "high" if b > .5 else "moderate" if b > .02 else "low"

ctxs = []
for split, sh in share.items():
    for i in range(int(a.n * sh)):
        r = rng.random()
        kind = "none" if r < .12 else "flood" if r < .52 else "landslide" if r < .77 else "compound"
        fl = kind in ("flood", "compound"); ls = kind in ("landslide", "compound")
        fpx = int(10 ** nrng.uniform(3.2, 6.3)) if fl else 0; lpx = int(10 ** nrng.uniform(2.0, 4.3)) if ls else 0
        fpc = round(fpx / 15_000_000 * 100, 4) if fl else 0.0; lpc = round(lpx / 15_000_000 * 100, 4) if ls else 0.0
        et = {"none": "flash_flood", "flood": "flash_flood", "landslide": "landslide", "compound": "compound_hazard"}[kind]
        lines = [f"Event type (rule-based): {et}", f"Severity (rule-based): {severity(fpc, lpc)}"]
        req = [et.replace("_", " ").split()[0] if et != "flash_flood" else "flood", severity(fpc, lpc)]
        hz = []
        def zones_for():
            names = []
            for _ in range(rng.choice([0, 1, 2, 3, 3])):
                c, full = zone()
                if c in com_split[split] and full not in names: names.append(full)
            return names
        if fl:
            hz.append("flood"); pm = round(float(nrng.uniform(.62, .995)), 3); km = round(fpx * 1e-4, 2)
            lines.append(f"Flood: {fpx:,} pixels, {km} km2, max probability {pm}"); req += [f"{fpx:,}|{km}"]
            zn = zones_for(); lines.append("Flood zones: " + (", ".join(zn[:3]) or "not identified"))
            if zn: req.append(zn[0])
        if ls:
            hz.append("landslide"); pm = round(float(nrng.uniform(.62, .95)), 3)
            lines.append(f"Landslide: {lpx:,} pixels, max probability {pm}"); req += [f"{lpx:,}"]
            zn = zones_for(); lines.append("Landslide zones: " + (", ".join(zn[:3]) or "not identified"))
            if zn: req.append(zn[0])
        if not hz:
            lines.append("No flood or landslide detected in the study window"); req = []
        if hz and rng.random() < .6:
            if fl: lines.append(f"Scenario flood depth (kinematic-wave PINN, 50 mm/h, 1 h): {round(float(nrng.uniform(.01, .6)), 3)} m")
            if ls: lines.append(f"Slope-stability factor of safety (assumed soil parameters): {round(float(nrng.uniform(.7, 4.0)), 2)}")
        ctxs.append(dict(split=split, kind=kind, facts="\n".join(lines), required=req, hazards=hz, image=rng.choice(img_split[split])))
os.makedirs(os.path.dirname(a.out), exist_ok=True)
json.dump(ctxs, open(a.out, "w"), indent=1, ensure_ascii=False)
from collections import Counter
print(Counter((c["split"], c["kind"]) for c in ctxs))
