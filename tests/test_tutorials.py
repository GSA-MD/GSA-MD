###### Test of the tutorials: all the cells of each notebook must run without errors.

import os
import glob
import pytest

nbformat       = pytest.importorskip("nbformat")
nbclient       = pytest.importorskip("nbclient")
pytest.importorskip("ipykernel")

root_dir       = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
notebook_paths = sorted(glob.glob(root_dir+"/tutorials/*.ipynb"))

@pytest.mark.parametrize("notebook_path",notebook_paths,ids=[os.path.basename(path) for path in notebook_paths])
def test_tutorial_runs_without_errors(notebook_path,tmp_path):
    notebook = nbformat.read(notebook_path,as_version=4)
    # an exception is raised if a cell fails; the notebook file is not modified
    nbclient.NotebookClient(notebook,timeout=600,kernel_name="python3",resources={"metadata":{"path":str(tmp_path)}}).execute()
