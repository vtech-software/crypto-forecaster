import os
import sys

from .cli import main

code = main()
# Leave without Python's normal shutdown. On Windows, PyTorch's CUDA libraries can
# crash while unloading (exit code 0xC0000409) after all the work is done and
# saved, which would make a finished command look like a failure.
sys.stdout.flush()
sys.stderr.flush()
os._exit(code or 0)
