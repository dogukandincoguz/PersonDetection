"""
Eğitim sırasında GPU durumunu anlık olarak terminalde gösterir.
Ayrı bir PowerShell penceresinde çalıştır.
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
print("  GPU Monitor - Cikis icin Ctrl+C")
print("=" * 55)

try:
    while True:
        os.system("cls")

        # GPU Bilgileri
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

        # GPU Kullanimi
        gpu_bar = get_bar(util.gpu, 100)
        print(f"  GPU Kullanim : [{gpu_bar}] {util.gpu:3d}%")

        # Memory Kullanimi
        mem_bar = get_bar(mem_used_gb, mem_total_gb)
        print(f"  VRAM Kullanim: [{mem_bar}] {mem_pct:4.1f}%")
        print(f"                  {mem_used_gb:.2f} GB / {mem_total_gb:.2f} GB")

        # Sicaklik
        temp_bar = get_bar(temp, 100)
        temp_str = f"{temp}C"
        if temp >= 85:
            temp_str += " (!)"
        print(f"  Sicaklik     : [{temp_bar}] {temp_str}")

        # Guc
        power_bar = get_bar(power_draw, power_limit)
        print(f"  Guc          : [{power_bar}] {power_draw:.0f}W / {power_limit:.0f}W")

        print("  " + "─" * 51)
        print(f"  Guncelleniyor... (3 saniyede bir)   Cikis: Ctrl+C")

        time.sleep(3)

except KeyboardInterrupt:
    print("\n\n  Monitor kapatildi.")
    pynvml.nvmlShutdown()
