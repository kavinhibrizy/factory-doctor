import numpy as np, pandas as pd
exec(open('audit_1x.py').read().split("tgt = 'ls1.0_log'")[0])
tgt='ls1.0_log'
base = meta+floors+['ls2.0_log','ls3.0_log']
for add in [['hum50_log'],['hum100_log'],['hum50_log','hum100_log'],['tone0_rel'],['tone0_order'],['resid_log_rms'],['log_rms'],['shaft_log_rms']]:
    print(f'{str(add):34s} ridge {oof_resid(base+add,tgt,h,"ridge").std():.3f}')
# Without anything containing 1X: tone0 in absolute log
F['tone0_abs'] = np.log(F['tone0_rel']+1e-6)+F['log_rms']
print('tone0_abs', oof_resid(base+['tone0_abs'],tgt,h,'ridge').std().round(3))
print('tone0_abs+order+hum', oof_resid(base+['tone0_abs','tone0_order','hum50_log','hum100_log'],tgt,h,'lgb').std().round(3))
