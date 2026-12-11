"""Performance : latence, tokens, débit, mémoire GPU, énergie et coût."""
from __future__ import annotations

import statistics
import subprocess
import threading
import time
from typing import Any


def percentile(values: list[float], q: float) -> float | None:
    """Percentile par interpolation linéaire (q entre 0 et 100)."""
    if not values:
        return None
    s = sorted(values)
    k = (len(s) - 1) * q / 100
    lo, hi = int(k), min(int(k) + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def latency_stats(records: list[dict[str, Any]]) -> dict[str, float | int | None]:
    """Statistiques sur les patients envoyés au modèle (temps total d'un appel, pas le premier token)."""
    lat = [r["latency_s"] for r in records if r.get("latency_s") is not None]
    tin = [r["usage"].get("input_tokens", 0) for r in records if r.get("usage")]
    tout = [r["usage"].get("output_tokens", 0) for r in records if r.get("usage")]
    total = sum(lat)
    return {
        "latence_mediane_s": round(statistics.median(lat), 2) if lat else None,
        "latence_p95_s": round(percentile(lat, 95), 2) if lat else None,
        "latence_moyenne_s": round(statistics.mean(lat), 2) if lat else None,
        "temps_generation_total_s": round(total, 1),
        "tokens_entree_moyen": round(statistics.mean(tin), 1) if tin else None,
        "tokens_sortie_moyen": round(statistics.mean(tout), 1) if tout else None,
        "tokens_sortie_par_s": round(sum(tout) / total, 1) if total else None,
        "patients_par_heure": round(3600 * len(lat) / total, 1) if total else None,
    }


def cost_per_1000(total_seconds: float, n: int, hourly_cost_eur: float | None) -> float | None:
    """Coût pour 1 000 comptes rendus = heures GPU x coût horaire, ramené à 1 000 patients."""
    if not n or hourly_cost_eur is None:
        return None
    return round(total_seconds / 3600 * hourly_cost_eur / n * 1000, 2)


class GpuMonitor:
    """Échantillonne mémoire et puissance d'une carte via nvidia-smi dans un thread.

    Avec vLLM, la mémoire est réservée au démarrage (gpu_memory_utilization) : le pic mesuré est
    surtout cette réservation. Si nvidia-smi ne répond pas, le moniteur se désactive sans erreur.
    """

    def __init__(self, gpu: int, interval_s: float = 1.0) -> None:
        self.gpu = gpu
        self.interval_s = interval_s
        self.samples: list[tuple[float, float, float]] = []   # (temps, mémoire Mio, puissance W)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self.available = True

    def _query(self) -> tuple[float, float] | None:
        try:
            out = subprocess.check_output(
                ["nvidia-smi", f"--id={self.gpu}", "--query-gpu=memory.used,power.draw",
                 "--format=csv,noheader,nounits"], text=True, timeout=5, stderr=subprocess.DEVNULL)
            mem, power = (float(x.strip()) for x in out.strip().split(","))
            return mem, power
        except Exception:
            return None

    def _run(self) -> None:
        while not self._stop.is_set():
            q = self._query()
            if q is None:
                self.available = False
                return
            self.samples.append((time.time(), *q))
            self._stop.wait(self.interval_s)

    def __enter__(self) -> "GpuMonitor":
        self._thread.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self._stop.set()
        self._thread.join(timeout=10)

    def summary(self) -> dict[str, float | None]:
        if len(self.samples) < 2:
            return {"gpu_memoire_pic_mio": None, "gpu_puissance_moyenne_w": None, "gpu_energie_wh": None}
        energy_wh = sum((t2 - t1) * p1 for (t1, _, p1), (t2, _, _) in zip(self.samples, self.samples[1:])) / 3600
        return {
            "gpu_memoire_pic_mio": max(m for _, m, _ in self.samples),
            "gpu_puissance_moyenne_w": round(statistics.mean(p for _, _, p in self.samples), 1),
            "gpu_energie_wh": round(energy_wh, 2),
        }
