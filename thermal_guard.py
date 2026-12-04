"""Run a command while watching the Mac's temperature, pausing it when the machine gets hot.

  python thermal_guard.py -- python finetune_gemma_mlx.py train

Every few seconds it reads CPU and GPU temperature (macmon) and macOS's own thermal state, and
appends them to a CSV. This is a safety net: the command is paused only at "critical" or at
--max-temp, and resumed once the state is back to "fair" or better and the temperature is under
--resume-temp. finetune_gemma_mlx.py also rests after each epoch with cool_down().
"""
import argparse
import csv
import ctypes
import ctypes.util
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

STATES = ["nominal", "fair", "serious", "critical"]
SERIOUS, CRITICAL = 2, 3


def thermal_state():
    """macOS's NSProcessInfo.thermalState: 0 nominal, 1 fair, 2 serious, 3 critical."""
    ctypes.cdll.LoadLibrary(ctypes.util.find_library("Foundation"))
    objc = ctypes.cdll.LoadLibrary(ctypes.util.find_library("objc"))
    objc.objc_getClass.restype = objc.sel_registerName.restype = ctypes.c_void_p
    objc.objc_getClass.argtypes = objc.sel_registerName.argtypes = [ctypes.c_char_p]
    send = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)(("objc_msgSend", objc))
    info = send(objc.objc_getClass(b"NSProcessInfo"), objc.sel_registerName(b"processInfo"))
    return int(send(info, objc.sel_registerName(b"thermalState")) or 0)


def read_sensors():
    sample = json.loads(subprocess.run(
        ["macmon", "pipe", "-s", "1", "-i", "500"], capture_output=True, text=True, check=True, timeout=30).stdout)
    memory = sample.get("memory", {})
    return {"cpu_c": round(sample["temp"]["cpu_temp_avg"], 1), "gpu_c": round(sample["temp"]["gpu_temp_avg"], 1),
            "state": thermal_state(), "swap_gb": round(memory.get("swap_usage", 0) / 1e9, 1),
            "memory_pressure": memory.get("pressure_level", 0)}


def should_pause(paused, state, temp, max_temp, resume_temp):
    """Whether the command should be paused now, given whether it already is."""
    if paused:
        return state >= SERIOUS or temp >= resume_temp
    return state >= CRITICAL or temp >= max_temp


def cool_down(min_seconds, target_c, max_seconds=600, read=read_sensors, sleep=time.sleep, clock=time.time):
    """Idle for at least min_seconds, then until CPU and GPU are down to target_c, at most max_seconds.

    Returns (seconds waited, last reading).
    """
    start = clock()
    while True:
        reading, waited = read(), clock() - start
        cool = max(reading["cpu_c"], reading["gpu_c"]) <= target_c
        if waited >= max_seconds or (waited >= min_seconds and cool):
            return waited, reading
        sleep(5)


def describe(reading):
    return (f"cpu {reading['cpu_c']}C gpu {reading['gpu_c']}C, {STATES[reading['state']]}, "
            f"swap {reading['swap_gb']} GB")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--max-temp", type=float, default=105, help="pause at this temperature (C)")
    parser.add_argument("--resume-temp", type=float, default=90, help="resume below this temperature (C)")
    parser.add_argument("--every", type=float, default=10, help="seconds between readings")
    parser.add_argument("--log", default="outputs/thermal.csv")
    parser.add_argument("command", nargs=argparse.REMAINDER, help="-- then the command to run")
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("give a command after --")

    first = read_sensors()  # fail before starting anything if the sensors cannot be read
    print(f"[thermal] before: {describe(first)}", flush=True)
    Path(args.log).parent.mkdir(parents=True, exist_ok=True)
    new_log = not Path(args.log).exists()
    child = subprocess.Popen(command, start_new_session=True)  # its own group, so all of it can be paused
    paused, pauses, peak_cpu, peak_gpu, worst, reported = False, 0, first["cpu_c"], first["gpu_c"], first["state"], 0.0

    def send(sig):
        if child.poll() is None:
            os.killpg(child.pid, sig)

    def stop(signum, frame):
        send(signal.SIGCONT)
        send(signal.SIGTERM)

    signal.signal(signal.SIGTERM, stop)
    try:
        with open(args.log, "a", newline="") as f:
            log = csv.writer(f)
            if new_log:
                log.writerow(["time", "cpu_c", "gpu_c", "state", "swap_gb", "memory_pressure", "paused"])
            while child.poll() is None:
                reading = read_sensors()
                hot = should_pause(paused, reading["state"], max(reading["cpu_c"], reading["gpu_c"]),
                                   args.max_temp, args.resume_temp)
                if hot != paused:
                    paused = hot
                    pauses += paused
                    send(signal.SIGSTOP if paused else signal.SIGCONT)
                    print(f"[thermal] {'PAUSED' if paused else 'resumed'}: {describe(reading)}", flush=True)
                peak_cpu, peak_gpu = max(peak_cpu, reading["cpu_c"]), max(peak_gpu, reading["gpu_c"])
                worst = max(worst, reading["state"])
                log.writerow([time.strftime("%Y-%m-%dT%H:%M:%S"), reading["cpu_c"], reading["gpu_c"],
                              STATES[reading["state"]], reading["swap_gb"], reading["memory_pressure"], int(paused)])
                f.flush()
                if time.time() - reported >= 60:
                    reported = time.time()
                    print(f"[thermal] {describe(reading)}{' (paused)' if paused else ''}", flush=True)
                try:
                    child.wait(timeout=args.every)
                except subprocess.TimeoutExpired:
                    pass
    except KeyboardInterrupt:
        send(signal.SIGCONT)
        send(signal.SIGINT)
    finally:
        send(signal.SIGCONT)  # never leave the command frozen
        if child.poll() is None and sys.exc_info()[0] is not None:
            send(signal.SIGTERM)
        child.wait()
        print(f"[thermal] peak cpu {peak_cpu}C gpu {peak_gpu}C, worst state {STATES[worst]}, "
              f"paused {pauses} times, log {args.log}", flush=True)
    sys.exit(child.returncode)


if __name__ == "__main__":
    main()
