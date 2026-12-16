# /// script
# requires-python = ">=3.10, <3.13"
# dependencies = [
#     "pymol-open-source-whl",
# ]
# ///

from __future__ import annotations

import os
from pathlib import Path

os.environ["PYOPENGL_PLATFORM"] = "osmesa"

import pymol  # pytype: disable=import-error

pymol.pymol_argv = ["pymol", "-cq"]
pymol.finish_launching()

from pymol import cmd  # pytype: disable=import-error

ROOT = Path(r"G:\Meu Drive\DOCKING_scoring")
SHOW_DIR = ROOT / "benchmark" / "results" / "showcase_structures"
FIG_DIR = ROOT / "benchmark" / "results" / "figures"
ART_FIG_DIR = Path(r"C:\Users\Administrador\.gemini\antigravity\brain\d1466ed5-829e-4c74-9d23-caead94d7478\figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)
ART_FIG_DIR.mkdir(parents=True, exist_ok=True)

CASES = [
    ("6YYO_Q1K", "6YYO (Q1K) — V4-S1 0.420 A vs V0 9.803 A"),
    ("7OFF_VCB", "7OFF (VCB) — V4-S1 0.285 A vs V0 6.442 A"),
    ("7P5T_5YG", "7P5T (5YG) — V4-S1 1.083 A vs V0 10.717 A"),
    ("7TAB_vs_2GRC", "7TAB vs Apo 2GRC — V6_cross 0.768 A vs V0 2.771 A"),
]

for cid, title in CASES:
    cdir = SHOW_DIR / cid
    rec_p = cdir / "receptor.pdb"
    nat_p = cdir / "native.pdb"
    v0_p = cdir / "v0_top1.pdb"
    win_p = cdir / "winner_top1.pdb"
    for fp in (rec_p, nat_p, v0_p, win_p):
        if not fp.exists():
            print(f"MISSING FILE: {fp}")
            cmd.quit()
            raise SystemExit(1)

    cmd.reinitialize()
    cmd.bg_color("white")
    cmd.set("ray_opaque_background", 1)
    cmd.set("antialias", 2)
    cmd.set("depth_cue", 1)
    cmd.set("cartoon_fancy_helices", 1)
    cmd.set("dash_gap", 0.25)
    cmd.set("dash_radius", 0.08)

    cmd.load(str(rec_p), "receptor")
    cmd.load(str(nat_p), "native_lig")
    cmd.load(str(win_p), "winner_lig")
    cmd.load(str(v0_p), "v0_lig")

    n_tot = cmd.count_atoms("all")
    print(f"[{cid}] loaded atoms={n_tot}")
    if n_tot == 0:
        print(f"ERROR: zero atoms loaded for {cid}")
        cmd.quit()
        raise SystemExit(1)

    # Protein styling: clean cartoon + pocket sticks + subtle translucent surface
    cmd.hide("everything", "receptor")
    cmd.show("cartoon", "receptor")
    cmd.color("gray85", "receptor")
    cmd.set("cartoon_transparency", 0.25, "receptor")

    cmd.select("pocket_res", "byres (receptor within 4.5 of native_lig)")
    cmd.show("sticks", "pocket_res")
    cmd.color("slate", "pocket_res and elem C")
    cmd.util.cnc("pocket_res")
    cmd.set("stick_radius", 0.12, "pocket_res")

    cmd.create("pocket_surf", "receptor within 8.5 of native_lig")
    cmd.show("surface", "pocket_surf")
    cmd.color("gray90", "pocket_surf")
    cmd.set("transparency", 0.78, "pocket_surf")

    # Ligand styling: Native = forest/green, Winner = cyan, V0 Failure = magenta
    for obj, c_name, rad in [
        ("native_lig", "forest", 0.22),
        ("winner_lig", "cyan", 0.20),
        ("v0_lig", "hotpink", 0.16),
    ]:
        cmd.hide("everything", obj)
        cmd.show("sticks", obj)
        cmd.color(c_name, f"{obj} and elem C")
        cmd.util.cnc(obj)
        cmd.set("stick_radius", rad, obj)
    cmd.set("stick_transparency", 0.30, "v0_lig")

    # Polar contacts between rescued winner pose and receptor pocket
    cmd.distance("hbonds_win", "winner_lig", "pocket_res", 3.5, mode=2)
    cmd.hide("labels", "hbonds_win")
    cmd.color("yelloworange", "hbonds_win")

    # Orient cleanly around native + winner pocket (while still keeping V0 visible if nearby)
    cmd.select("focus_view", "native_lig or winner_lig or (receptor within 5.5 of native_lig)")
    cmd.orient("focus_view")
    cmd.zoom("native_lig or winner_lig or v0_lig", buffer=3.5)

    out_png = FIG_DIR / f"{cid}_binding_site.png"
    out_pse = FIG_DIR / f"{cid}_binding_site.pse"
    art_png = ART_FIG_DIR / f"{cid}_binding_site.png"
    cmd.png(str(out_png), width=1200, height=900, dpi=150)
    cmd.save(str(out_pse))
    art_png.write_bytes(out_png.read_bytes())
    print(f"[{cid}] saved {out_png} and {out_pse}")

cmd.quit()
