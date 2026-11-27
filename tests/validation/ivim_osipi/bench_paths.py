"""Folders of the IVIM/OSIPI benchmark (see README.md):
IVIM_BENCH_WORK  results root (default <tmp>/gacelle_ivim_osipi); outputs in WORK/results
IVIM_BENCH_DATA  OSIPI TF2.4 data, Zenodo 22959607 (default ~/Downloads/OSIPI_TF24_zenodo22959607)
OSIPI_REPO       clone of github.com/OSIPI/TF2.4_IVIM-MRI_CodeCollection (benchmark: commit b339427)"""
import os, sys, tempfile
WORK = os.environ.get('IVIM_BENCH_WORK', os.path.join(tempfile.gettempdir(), 'gacelle_ivim_osipi'))
DATA = os.environ.get('IVIM_BENCH_DATA', os.path.expanduser('~/Downloads/OSIPI_TF24_zenodo22959607'))
RES = os.path.join(WORK, 'results'); os.makedirs(RES, exist_ok=True)
def osipi():
    """put the OSIPI repository on sys.path (its wrapper checks for the resolved root) and return OsipiBase"""
    repo = os.environ.get('OSIPI_REPO')
    if not repo: raise RuntimeError('set OSIPI_REPO to a clone of github.com/OSIPI/TF2.4_IVIM-MRI_CodeCollection')
    repo = os.path.realpath(repo); sys.path.insert(0, repo)
    from src.wrappers.OsipiBase import OsipiBase
    return OsipiBase, repo
