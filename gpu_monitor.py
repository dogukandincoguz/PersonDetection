"""
Displays real-time GPU status in the terminal during training.
Run in a separate PowerShell window.
"""

import time
import os
import pynvml

pynvml.nvmlInit()
handle = pynvml.nvmlDeviceGetHandleByIndex(0)

def get_bar(value, max_value, width=30, char="█"):
    filled = int(width * value / max_value)
    bar = char * filled + "░" * (width - filled)
    return bar

print("=" * 55)
print("  GPU Monitor - Press Ctrl+C to exit")
print("=" * 55)

try:
    while True:
        os.system("cls")

        # GPU Info
        name        = pynvml.nvmlDeviceGetName(handle)
        mem_info    = pynvml.nvmlDeviceGetMemoryInfo(handle)
        util        = pynvml.nvmlDeviceGetUtilizationRates(handle)
        temp        = pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU)
        power_draw  = pynvml.nvmlDeviceGetPowerUsage(handle) / 1000
        power_limit = pynvml.nvmlDeviceGetEnforcedPowerLimit(handle) / 1000

        mem_used_gb  = mem_info.used  / 1024**3
        mem_total_gb = mem_info.total / 1024**3
        mem_pct      = mem_info.used / mem_info.total * 100

        print(f"\n  {name}")
        print("  " + "─" * 51)

        # GPU Utilization
        gpu_bar = get_bar(util.gpu, 100)
        print(f"  GPU Util     : [{gpu_bar}] {util.gpu:3d}%")

        # Memory Utilization
        mem_bar = get_bar(mem_used_gb, mem_total_gb)
        print(f"  VRAM Util    : [{mem_bar}] {mem_pct:4.1f}%")
        print(f"                  {mem_used_gb:.2f} GB / {mem_total_gb:.2f} GB")

        # Temperature
        temp_bar = get_bar(temp, 100)
        temp_str = f"{temp}C"
        if temp >= 85:
            temp_str += " (!)"
        print(f"  Temperature  : [{temp_bar}] {temp_str}")

        # Power
        power_bar = get_bar(power_draw, power_limit)
        print(f"  Power        : [{power_bar}] {power_draw:.0f}W / {power_limit:.0f}W")

        print("  " + "─" * 51)
        print(f"  Updating... (Every 3 seconds)       Exit: Ctrl+C")

        time.sleep(3)

except KeyboardInterrupt:
    print("\n\n  Monitor closed.")
    pynvml.nvmlShutdown()

