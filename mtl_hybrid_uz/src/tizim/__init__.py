import os

TIZIM_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repository root
MALUMOTLAR_DIR = os.path.join(TIZIM_DIR, 'data', 'raw')
NATIJALAR_DIR = os.path.join(TIZIM_DIR, 'results')
