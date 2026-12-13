import numpy as np
import importlib.util

def load_mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

m1 = load_mod("m1", "script1.py")
m3 = load_mod("m3", "script2.py")
m4 = load_mod("m4", "script3.py")
m7 = load_mod("m7", "script5.py")

print("=== ТАБЛИЦА 1 (Спонтанный трафик, РИС A, R=1000, сезон дождей) ===")
m1.rng = np.random.default_rng(42)
m1.R = 1000
for s in m1.SEASONS:
    for k in (1, 3, 5, 8):
        res = m1.run(k, s, True)  
        if k == 5:
            st_fig = m1.stats(res)
            print(f"[РИС A - {s}] k=5: P(D<=24)={st_fig[24]*100:.1f}%")

m1.rng = np.random.default_rng(42)
for k in (1, 2, 3, 4, 5, 8):
    st = m1.stats(m1.run(k, "saison des pluies", True))
    print(f"k={k}: P(D<=24)={st[24]*100:.1f}%, P95={st['p95']:.1f} ч")

print("\n=== ТАБЛИЦА 2 (Плановые отправления, РИС E, R=1500, сезон дождей) ===")
w3 = m3.make_worlds("pluie", 1500)
for k, m in [(2, 1), (2, 2), (3, 2), (4, 2), (5, 2), (5, 3)]:
    p24, p95, _ = m3.evaluate(w3, k, m)
    print(f"(k={k}, m={m}): P(D<=24)={p24*100:.1f}%, P95={p95:.1f} ч")

print("\n=== ТАБЛИЦА 3 (Двухосевая диверсификация, РИС F, R=1000) ===")
w4 = m4.make_worlds("pluie", 1000)
base_B = w4["blk"]["B"].copy()
rr = np.random.default_rng(5).random(w4["blk"]["A"].shape)
for rho in (0.0, 0.5, 1.0):
    w4["blk"]["B"] = base_B | (w4["blk"]["A"] & (rr < rho))
    vals = [m4.evaluate(w4, *c)[0]*100 for c in ((4, 2, 0), (4, 2, 2), (6, 3, 3))]
    print(f"rho={rho}: (4,2,0)={vals[0]:.1f}%, (4,2,2)={vals[1]:.1f}%, (6,3,3)={vals[2]:.1f}%")

print("\n=== ТАБЛИЦА 4 / РИС. 5 (Параллельный режим, РИС D, R=1000) ===")
m1.rng = np.random.default_rng(42)
m1.R = 1000
L_sec = m1.run(5, "saison seche", True)
L_pluie = m1.run(5, "saison des pluies", True)
for d in (4, 8, 12, 24, 48, 168):
    med_s = np.median(np.minimum(d, L_sec))
    p95_s = np.percentile(np.minimum(d, L_sec), 95)
    med_p = np.median(np.minimum(d, L_pluie))
    p95_p = np.percentile(np.minimum(d, L_pluie), 95)
    print(f"Отказ {d} ч | Сухо: {med_s:.1f} ; {p95_s:.1f} | Дождь: {med_p:.1f} ; {p95_p:.1f}")


print("\n=== ТАБЛИЦА 5 / РИС. 7 (Пять узлов Габона, РИС G, R=800) ===")
base7 = m7.make_base(800)

T1 = m7.table(base7, False)
F1, idx1 = m7.exact_front(T1)

T2 = m7.table(base7, True)
F2, idx2 = m7.exact_front(T2)

print(f"единая ось: решений={len(F1)}, min(F2)={F1[:,1].min()*100:.1f}%, min(F1)={F1[:,0].min()*100:.1f}%")
print(f"две оси: решений={len(F2)}, min(F2)={F2[:,1].min()*100:.1f}%, min(F1)={F2[:,0].min()*100:.1f}%")

города = ['Чибанга', 'Маюмба', 'Макоку', 'Манджи', 'Оконджа']
for k in (2, 4, 8):
    vals = {v: T1[v][k] for v in города}
    print(f"Униформа k={k} -> {vals}")

print("\n--- Столбцы / Ключи T1 ---")
if hasattr(T1, "columns"):
    print("Colonnes T1:", list(T1.columns))
    print(T1.head(2))
else:
    print("Тип T1:", type(T1), "Ключи:", list(T1.keys()) if isinstance(T1, dict) else T1[:2])

print("\n--- Оптимизированные точки фронта ---")
for i in np.where(F1[:, 1] <= 0.15)[0][:3]:
    row = T1.iloc[idx1[i]] if hasattr(T1, "iloc") else idx1[i]
    print(f"1 axe (F2<=0.15) -> F={F1[i]} | row={row}")

for i in np.where(F2[:, 1] <= 0.051)[0][:3]:
    row = T2.iloc[idx2[i]] if hasattr(T2, "iloc") else idx2[i]
    print(f"2 axes (F2<=0.051) -> F={F2[i]} | row={row}")


for i in np.where(F2[:, 1] <= 0.051)[0][:3]:
    print(f"2 axes (F2<=0.051) -> F1={F2[i,0]*100:.1f}%, F2={F2[i,1]*100:.1f}%, F={F2[i]}")
