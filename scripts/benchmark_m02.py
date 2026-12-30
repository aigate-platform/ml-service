import os
import time
import threading
import psutil

os.environ.setdefault(
    "COMPRESSION_MODEL_DIR",
    "microsoft/llmlingua-2-bert-base-multilingual-cased-meetingbank",
)

from m02_compression import Compressor, compress

process = psutil.Process()
peak_rss = [process.memory_info().rss]
stop_monitor = threading.Event()


def monitor_memory():
    while not stop_monitor.wait(0.1):
        try:
            current = process.memory_info().rss
            peak_rss[0] = max(peak_rss[0], current)
        except psutil.Error:
            pass


def measure(function):
    cpu_before = process.cpu_times()
    start = time.perf_counter()

    result = function()

    elapsed = time.perf_counter() - start
    cpu_after = process.cpu_times()

    cpu_time = cpu_after.user - cpu_before.user + cpu_after.system - cpu_before.system

    cpu_percent = cpu_time / elapsed * 100

    return result, elapsed, cpu_percent


def memory_mb(value):
    return round(value / 1024 / 1024, 1)


body = {
    "config": {"enabled": True, "mode": "medium"},
    "fragments": [
        {
            "id": "benchmark-001",
            "text": (
                "За последние несколько недель команда провела анализ "
                "обращений пользователей. Основная проблема связана с "
                "высоким временем обработки запросов и большим объёмом "
                "контекста. По результатам анализа необходимо сократить "
                "повторяющуюся информацию, сохранив важные условия и "
                "первичные источники. [source:doc-001] "
                "В итоговом отчёте нужно описать выявленные проблемы, "
                "предложенные решения и ожидаемый результат внедрения."
            ),
        }
    ],
}

monitor = threading.Thread(target=monitor_memory, daemon=True)
monitor.start()

try:
    ram_before = process.memory_info().rss

    engine, load_time, load_cpu = measure(Compressor)

    ram_after_load = process.memory_info().rss

    print("\n=== M02 PERFORMANCE BENCHMARK ===")
    print(f"Model load time: {load_time:.2f} sec")
    print(f"CPU during model load: {load_cpu:.1f}%")
    print(f"RAM before model: {memory_mb(ram_before)} MB")
    print(f"RAM after model: {memory_mb(ram_after_load)} MB")

    results = []

    for i in range(1, 6):
        result, elapsed, cpu = measure(lambda: compress(body, engine))

        results.append(elapsed)

        print(
            f"Request {i}: "
            f"{elapsed:.2f} sec | CPU: {cpu:.1f}% | "
            f"RAM: {memory_mb(process.memory_info().rss)} MB"
        )

        assert len(result) == 1
        assert result[0]["id"] == "benchmark-001"
        assert "[source:doc-001]" in result[0]["text"]

    print("\n=== SUMMARY ===")
    print(f"First request: {results[0]:.2f} sec")
    print(f"Average repeated requests: {sum(results[1:]) / 4:.2f} sec")
    print(f"Peak RAM: {memory_mb(peak_rss[0])} MB")
    print("All integrity checks: PASSED")

finally:
    stop_monitor.set()
    monitor.join()
