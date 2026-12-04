"""Repeatable CPU-only validation: python scripts/run_tests.py [--workers 2] [pytest args]."""
from __future__ import annotations

import argparse
import importlib.util
import os
from pathlib import Path
import sys
import time


def main():
    parser=argparse.ArgumentParser(description=__doc__,add_help=False)
    parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--profile',action='store_true')
    options,args=parser.parse_known_args()
    if not args: args=['-q','tests']
    if options.workers<0: parser.error('--workers must be zero or greater')
    root=Path(__file__).resolve().parents[1]
    os.chdir(root)
    sys.path.insert(0,str(root))
    if (root/'.devdeps').is_dir(): sys.path.insert(0,str(root/'.devdeps'))
    # This entry point deliberately runs CPU tests. CUDA validation is separate
    # and explicit; never claim the skipped CUDA tests were verified here.
    for key,value in {'CUDA_VISIBLE_DEVICES':'-1','KUKKIRI_DEVICE':'cpu','KUKKIRI_TEST_CUDA':'0',
                      'QT_QPA_PLATFORM':'offscreen','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1'}.items():
        os.environ[key]=value
    bundled=Path(os.environ.get('LOCALAPPDATA',''))/'Programs/kukkiri/ffmpeg'
    if bundled.is_dir(): os.environ['PATH']=str(bundled)+os.pathsep+os.environ.get('PATH','')
    if importlib.util.find_spec('pytest') is None:
        parser.error('Install test dependencies first: python -m pip install -e ".[test]"')
    if options.workers and importlib.util.find_spec('xdist') is None:
        parser.error('Parallel tests need pytest-xdist; install ".[test]", or use --workers 0')
    # Only the required test plugins: avoid machine-specific auto-loaded plugins.
    os.environ['PYTEST_DISABLE_PLUGIN_AUTOLOAD']='1'
    if options.workers:
        args=['-p','xdist.plugin','-n',str(options.workers),'--dist=loadfile','--max-worker-restart=0',*args]
    if options.profile:
        report=root/'.devdeps/latest-test-profile.xml'; report.parent.mkdir(exist_ok=True)
        args+=['--durations=20',f'--junitxml={report}']
    import pytest
    started=time.perf_counter()
    code=pytest.main(args or ['-q','tests'])
    print(f'Validation: {time.perf_counter()-started:.2f}s; workers={options.workers}; CPU only',flush=True)
    return code


if __name__=='__main__': raise SystemExit(main())
