import numpy as np
from nprime.goldbach import random_model_table
Gr, Er = random_model_table(200_000_000, seed=1)
np.save("Gr.npy", Gr.astype(np.float32)); del Gr
np.save("Er.npy", Er.astype(np.float32))
print("ok")
