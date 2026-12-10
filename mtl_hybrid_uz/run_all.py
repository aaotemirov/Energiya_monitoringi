"""Reproduce every table and figure of the article:  python run_all.py   (several hours on a 4-core CPU)."""
import subprocess
import sys

for step in (['src/download_data.py'], ['src/tajriba_uz.py', 'M,A,R,D,AB,Q,RO,HS,C,S'], ['src/validatsiya_uz.py'],
             ['src/baho_uz.py'], ['src/make_figures.py']):
    print('>>', *step, flush=True)
    subprocess.run([sys.executable, *step], check=True)
