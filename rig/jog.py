"""
Fast manual jogging and target recording. Run directly on the Pi.

Exists because driving the rig through one-off `python3 -c` invocations over
SSH cost ~15s per move, almost all of it interpreter and import startup rather
than servo travel. This does the same work in one short command.

    python3 jog.py 70 110          move to pan=70 tilt=110
    python3 jog.py 70              move pan only, hold current tilt
    python3 jog.py --tilt 105      move tilt only, hold current pan
    python3 jog.py --save 1        record the current position as target 1
    python3 jog.py --list          show recorded targets
    python3 jog.py --clear         wipe all targets

Position is remembered in a small state file, because these servos have NO
position feedback -- nothing can read back where the arm actually is. The file
records what was last COMMANDED, which is the only thing knowable. If a servo
was unplugged, stalled or slipped, the file will still say what we asked for.
"""
import argparse
import json
import os
import sys
import time

from detect_and_aim import aim, clamp, PAN_MIN, PAN_MAX, TILT_MIN, TILT_MAX

STATE_PATH = "/tmp/jog_state.json"
TARGETS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "targets.json")
SETTLE_S = 2.0


def load_state():
    try:
        with open(STATE_PATH) as f:
            s = json.load(f)
            return float(s["pan"]), float(s["tilt"])
    except Exception:
        return 90.0, 120.0          # neutral default if we have never moved


def save_state(pan, tilt):
    with open(STATE_PATH, "w") as f:
        json.dump({"pan": pan, "tilt": tilt}, f)


def load_targets():
    try:
        with open(TARGETS_PATH) as f:
            return json.load(f)
    except Exception:
        return {"_note": "Operator-confirmed firing positions, as COMMANDED servo "
                         "angles. Valid only while the rig and weeds stay put.",
                "targets": []}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("pan", nargs="?", type=float, help="Pan angle.")
    p.add_argument("tilt", nargs="?", type=float, help="Tilt angle.")
    p.add_argument("--tilt", dest="tilt_only", type=float, help="Move tilt, hold pan.")
    p.add_argument("--save", type=int, metavar="N", help="Record current position as target N.")
    p.add_argument("--list", action="store_true")
    p.add_argument("--clear", action="store_true")
    args = p.parse_args()

    if args.clear:
        d = load_targets(); d["targets"] = []
        json.dump(d, open(TARGETS_PATH, "w"), indent=2)
        print("targets cleared")
        return

    if args.list:
        d = load_targets()
        if not d["targets"]:
            print("no targets recorded")
        for t in sorted(d["targets"], key=lambda x: x["id"]):
            print(f"  target {t['id']}: pan={t['pan']} tilt={t['tilt']}")
        return

    cur_pan, cur_tilt = load_state()

    if args.save is not None:
        d = load_targets()
        d["targets"] = [t for t in d["targets"] if t["id"] != args.save]
        d["targets"].append({"id": args.save, "pan": cur_pan, "tilt": cur_tilt})
        d["targets"].sort(key=lambda t: t["id"])
        json.dump(d, open(TARGETS_PATH, "w"), indent=2)
        print(f"target {args.save} = pan {cur_pan} tilt {cur_tilt}   "
              f"({len(d['targets'])} recorded)")
        return

    pan = cur_pan if args.pan is None else args.pan
    tilt = cur_tilt
    if args.tilt is not None:
        tilt = args.tilt
    if args.tilt_only is not None:
        tilt = args.tilt_only
    if args.pan is None and args.tilt_only is None:
        p.error("give a pan angle, or --tilt, or --save/--list/--clear")

    pan_c = clamp(pan, PAN_MIN, PAN_MAX)
    tilt_c = clamp(tilt, TILT_MIN, TILT_MAX)
    if (pan_c, tilt_c) != (pan, tilt):
        print(f"NOTE clamped to limits: pan {pan}->{pan_c}, tilt {tilt}->{tilt_c}")

    aim(pan_c, tilt_c)
    time.sleep(SETTLE_S)
    save_state(pan_c, tilt_c)
    print(f"pan={pan_c} tilt={tilt_c}")


if __name__ == "__main__":
    main()
