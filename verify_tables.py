import numpy as np
import importlib.util

def load_mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

m1 = load_mod("m1", "figures1,2,5,8.py")
m3 = load_mod("m3", "figure3.py")
m4 = load_mod("m4", "figure4.py")
m7 = load_mod("m7", "figure7.py")

print("=== ТАБЛИЦА 1 (Спонтанный трафик, FIG A, R=1000, сезон дождей) ===")
m1.rng = np.random.default_rng(42)
m1.R = 1000
for s in m1.SEASONS:
    for k in (1, 3, 5, 8):
        _ = m1.run(k, s, True)  # прогон в точном порядке FIG A

# Прямой расчёт показателей для табл. 1 (k = 1, 2, 3, 4, 5, 8)
m1.rng = np.random.default_rng(42)
for k in (1, 2, 3, 4, 5, 8):
    st = m1.stats(m1.run(k, "saison des pluies", True))
    print(f"k={k}: P(D<=24)={st[24]*100:.1f}%, P95={st['p95']:.1f} ч")

print("\n=== ТАБЛИЦА 2 (Плановые отправления, FIG E, R=1500, сезон дождей) ===")
w3 = m3.make_worlds("pluie", 1500)
for k, m in [(2, 1), (2, 2), (3, 2), (4, 2), (5, 2), (5, 3)]:
    p24, p95, _ = m3.evaluate(w3, k, m)
    print(f"(k={k}, m={m}): P(D<=24)={p24*100:.1f}%, P95={p95:.1f} ч")

print("\n=== ТАБЛИЦА 3 (Двухосевая диверсификация, FIG F, R=1000) ===")
w4 = m4.make_worlds("pluie", 1000)
base_B = w4["blk"]["B"].copy()
rr = np.random.default_rng(5).random(w4["blk"]["A"].shape)
for rho in (0.0, 0.5, 1.0):
    w4["blk"]["B"] = base_B | (w4["blk"]["A"] & (rr < rho))
    vals = [m4.evaluate(w4, *c)[0]*100 for c in ((4, 2, 0), (4, 2, 2), (6, 3, 3))]
    print(f"rho={rho}: (4,2,0)={vals[0]:.1f}%, (4,2,2)={vals[1]:.1f}%, (6,3,3)={vals[2]:.1f}%")

print("\n=== ТАБЛИЦА 4 / РИС. 5 (Параллельный режим, FIG D, R=1000) ===")
m1.rng = np.random.default_rng(42)
m1.R = 1000
L_sec = m1.run(5, "saison seche", True)
L_pluie = m1.run(5, "saison des pluies", True)
for d in (4, 12, 18, 36, 72):
    med_p = np.median(np.minimum(d, L_pluie))
    p95_p = np.percentile(np.minimum(d, L_pluie), 95)
    print(f"Отказ {d} ч (дождь): медиана={med_p:.1f} ч, P95={p95_p:.1f} ч")

print("\n=== ТАБЛИЦА 5 / РИС. 7 (Пять узлов Габона, FIG G, R=800) ===")
base7 = m7.make_base(800)
for label, wb in (("axe_unique", False), ("deux_axes", True)):
    T = m7.table(base7, wb)
    F, _ = m7.exact_front(T)
    print(f"{label}: решений={len(F)}, min(F2)={F[:,1].min()*100:.1f}%, min(F1)={F[:,0].min()*100:.1f}%")
