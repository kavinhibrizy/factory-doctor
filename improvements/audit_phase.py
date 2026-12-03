import numpy as np, pandas as pd
from fd_lib import DATA
tr = pd.read_csv(f'{DATA}/train_machines.csv'); F = pd.read_parquet('cache/F_train.parquet')
lab = tr.label.values
# phase0/1 = cos/sin(phi2 - 2 phi1); phase2/3 = (phi3 - 3 phi1); phase4/5 = (phi4 - 4 phi1)
for j, name in [(0, '2X-2*1X'), (2, '3X-3*1X'), (4, '4X-4*1X')]:
    z = F[f'phase{j}'].values + 1j * F[f'phase{j+1}'].values
    print(f'\n{name}: mean resultant length per class (1 = fixed phase, 0 = random)')
    for c in sorted(set(lab)):
        for mt in ['pump','fan','compressor','conveyor_motor']:
            s = (lab == c) & (tr.machine_type.values == mt)
            zz = z[s]; R = np.abs(zz.mean()); ang = np.angle(zz.mean(), deg=True)
            print(f'  {c:13s} {mt:15s} R={R:.3f} mean_angle={ang:7.1f}  n={s.sum()}')
