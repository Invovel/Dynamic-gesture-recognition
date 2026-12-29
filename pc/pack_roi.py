from pc.edge_pack import emit
import numpy as np
from pathlib import Path
base=Path('Database/edge_v4')
with np.load(base/'student_int8.npz') as f:
    (base/'roi_weights.hpp').write_text('#pragma once\n#include <cstdint>\nnamespace roi_weights {\n'+''.join(emit(k,f[k]) for k in f.files)+'}\n',encoding='ascii')
