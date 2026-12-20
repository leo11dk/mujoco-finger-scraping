"""Run the default batches and tests headlessly, in separate Python processes."""
import subprocess
import sys
from pathlib import Path


def main():
    root = Path(__file__).resolve().parent
    for directory in ('finger_air','finger_scrape'):
        print(f'\n--- {directory} ---', flush=True)
        for cmd in (['run.py','--batch'],['-m','unittest','discover','-s','tests','-v']):
            subprocess.run([sys.executable,*cmd],cwd=root/directory,check=True)


if __name__=='__main__':
    main()
