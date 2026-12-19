"""Sample aggregate CPU and RSS for supplied server process IDs during a workload."""

import argparse
import json
import time
import psutil


def sample(ids, seconds):
    processes = [psutil.Process(i) for i in ids]
    for proc in processes:
        proc.cpu_percent()
    peak = cpu = 0
    for _ in range(seconds):
        time.sleep(1)
        peak = max(peak, sum(proc.memory_info().rss for proc in processes))
        cpu = max(cpu, sum(proc.cpu_percent() for proc in processes))
    return dict(seconds=seconds, peak_rss_bytes=peak, peak_cpu_percent=cpu)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("pids", type=int, nargs="+")
    p.add_argument("--seconds", type=int, default=60)
    a = p.parse_args()
    print(json.dumps(sample(a.pids, a.seconds)))
