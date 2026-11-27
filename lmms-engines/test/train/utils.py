import os
import shutil
import socket
import subprocess
import tempfile
import time
from functools import wraps


def find_free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("", 0))
        return str(s.getsockname()[1])


# Copied from https://github.com/axolotl-ai-cloud/axolotl/blob/main/tests/e2e/utils.py
def with_temp_dir(test_func):
    @wraps(test_func)
    def wrapper(*args, **kwargs):
        temp_dir = tempfile.mkdtemp()
        try:
            test_func(*args, temp_dir=temp_dir, **kwargs)
        finally:
            shutil.rmtree(temp_dir)

    return wrapper


def get_available_gpus():
    try:
        import torch

        return torch.cuda.device_count()
    except ImportError:
        return 0


def launch_torchrun_training(
    script_path,
    output_dir,
    nproc_per_node=None,
    nnodes=1,
    node_rank=0,
    master_addr="127.0.0.1",
    master_port=None,
    timeout=300,
):
    if nproc_per_node is None:
        nproc_per_node = get_available_gpus()
        if nproc_per_node == 0:
            nproc_per_node = 1

    if master_port is None:
        master_port = find_free_port()
        print(f"Auto-selected free port: {master_port}")

    cmd = [
        "torchrun",
        f"--nproc_per_node={nproc_per_node}",
        f"--nnodes={nnodes}",
        f"--node_rank={node_rank}",
        f"--master_addr={master_addr}",
        f"--master_port={master_port}",
        script_path,
        "--output_dir",
        output_dir,
        "--nproc_per_node",
        str(nproc_per_node),
        "--nnodes",
        str(nnodes),
        "--node_rank",
        str(node_rank),
        "--master_addr",
        master_addr,
        "--master_port",
        master_port,
    ]

    print(f"Launching torchrun with command: {' '.join(cmd)}")

    try:
        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            universal_newlines=True,
            cwd=os.getcwd(),
        )

        output_lines = []
        start_time = time.time()

        while True:
            if process.poll() is not None:
                break

            if timeout and (time.time() - start_time) > timeout:
                process.terminate()
                process.wait()
                print(f"Training process timed out after {timeout} seconds")
                return None

            line = process.stdout.readline()
            if line:
                line = line.rstrip()
                print(f"[TRAINING] {line}")
                output_lines.append(line)
            else:
                time.sleep(0.1)

        return_code = process.wait()

        class StreamingResult:
            def __init__(self, returncode, stdout, stderr=None):
                self.returncode = returncode
                self.stdout = stdout
                self.stderr = stderr

        return StreamingResult(return_code, "\n".join(output_lines))

    except Exception as e:
        print(f"Error launching training: {e}")
        return None


def with_multi_gpu_training(test_func):

    @wraps(test_func)
    def wrapper(*args, **kwargs):
        nproc_per_node = get_available_gpus()
        if nproc_per_node == 0:
            print("No GPUs available, falling back to single process")
            nproc_per_node = 1

        test_func(*args, nproc_per_node=nproc_per_node, **kwargs)

    return wrapper
