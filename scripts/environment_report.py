"""Capture reproducibility metadata without internet access."""
import importlib.metadata as metadata, json, platform, subprocess
from pathlib import Path

packages=['sentence-transformers','transformers','torch','numpy','scipy','huggingface-hub','tokenizers']
versions={}
for name in packages:
    try: versions[name]=metadata.version(name)
    except metadata.PackageNotFoundError: versions[name]=None
cache=Path.home()/'.cache/huggingface/hub/models--sentence-transformers--all-MiniLM-L6-v2/refs/main'
revision=cache.read_text().strip() if cache.exists() else None
hardware=subprocess.run(['system_profiler','SPHardwareDataType'],capture_output=True,text=True).stdout
hardware='\n'.join(line for line in hardware.splitlines() if any(k in line for k in ['Model Name:', 'Chip:', 'Total Number of Cores:', 'Memory:']))
output={'python':platform.python_version(),'platform':platform.platform(),'architecture':platform.machine(),'hardware':hardware,'packages':versions,'cached_model_revision':revision,'note':'Cached ref is informative; prior embedding cache is keyed only by model name, not verified revision.'}
Path('reports/environment.json').write_text(json.dumps(output,indent=2)+'\n'); print(json.dumps(output,indent=2))
