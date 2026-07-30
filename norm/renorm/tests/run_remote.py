"""Remote execution helper for A5 machine (192.168.13.241, Ascend950)."""
import paramiko
import os
import sys
import time
import socket

HOST = "192.168.13.241"
USER = "npu_user1"
PASS = "KEueOcOerriTg61y"
REMOTE_BASE = "/home/npu_user1/r00858213/code/ops-nn/norm/renorm"

# A5 env from atk.md
A5_ENV = (
    'source /home/npu_user1/miniconda3/etc/profile.d/conda.sh && conda activate rrh && '
    'source /home/npu_user1/r00858213/zhengbao/0625/cann/set_env.sh && '
    'export ASCEND_CUSTOM_OPP_PATH=/home/npu_user1/r00858213/zhengbao/0625/cann/opp'
)

FILES = [
    (r"d:\code\ops-nn\norm\renorm\op_kernel\arch35\renorm_sm_cr.h",
     f"{REMOTE_BASE}/op_kernel/arch35/renorm_sm_cr.h"),
    (r"d:\code\ops-nn\norm\renorm\op_kernel\arch35\renorm_sm_st.h",
     f"{REMOTE_BASE}/op_kernel/arch35/renorm_sm_st.h"),
    (r"d:\code\ops-nn\norm\renorm\op_kernel\arch35\renorm_bm_vg.h",
     f"{REMOTE_BASE}/op_kernel/arch35/renorm_bm_vg.h"),
    (r"d:\code\ops-nn\norm\renorm\op_kernel\arch35\renorm_bm_vd.h",
     f"{REMOTE_BASE}/op_kernel/arch35/renorm_bm_vd.h"),
    (r"d:\code\ops-nn\norm\renorm\op_kernel\arch35\renorm_tiling_data.h",
     f"{REMOTE_BASE}/op_kernel/arch35/renorm_tiling_data.h"),
    (r"d:\code\ops-nn\norm\renorm\op_kernel\arch35\renorm_tiling_key.h",
     f"{REMOTE_BASE}/op_kernel/arch35/renorm_tiling_key.h"),
    (r"d:\code\ops-nn\norm\renorm\op_kernel\arch35\common\renorm_common.h",
     f"{REMOTE_BASE}/op_kernel/arch35/common/renorm_common.h"),
    (r"d:\code\ops-nn\norm\renorm\op_host\arch35\renorm_tiling.cpp",
     f"{REMOTE_BASE}/op_host/arch35/renorm_tiling.cpp"),
    (r"d:\code\ops-nn\norm\renorm\op_kernel\renorm.cpp",
     f"{REMOTE_BASE}/op_kernel/renorm.cpp"),
    (r"d:\code\ops-nn\norm\renorm\tests\perf_template_df.py",
     f"{REMOTE_BASE}/tests/perf_template_df.py"),
    (r"d:\code\ops-nn\norm\renorm\tests\perf_bm_vg.py",
     f"{REMOTE_BASE}/tests/perf_bm_vg.py"),
    (r"d:\code\ops-nn\norm\renorm\tests\perf_a2_baseline.py",
     f"{REMOTE_BASE}/tests/perf_a2_baseline.py"),
]

def connect(max_attempts=15, base_wait=30):
    """Establish SSH connection with retries."""
    for attempt in range(max_attempts):
        try:
            client = paramiko.SSHClient()
            client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
            print(f"Connecting attempt {attempt+1}/{max_attempts}...")
            client.connect(HOST, port=22, username=USER, password=PASS,
                          timeout=60, banner_timeout=60, auth_timeout=60,
                          allow_agent=False, look_for_keys=False)
            print("Connected!")
            return client
        except (paramiko.SSHException, socket.error, socket.timeout, EOFError) as e:
            print(f"  Failed: {e}")
            wait = min(60, base_wait + attempt * 10)
            print(f"  Waiting {wait}s before retry...")
            time.sleep(wait)
    raise RuntimeError(f"Failed to connect after {max_attempts} attempts")

def run_cmd(client, cmd, timeout=600):
    """Run command and stream output."""
    print(f"\n>>> {cmd[:200]}...")
    stdin, stdout, stderr = client.exec_command(cmd, timeout=timeout, get_pty=True)
    output_lines = []
    while True:
        line = stdout.readline()
        if not line:
            break
        print(line, end="")
        output_lines.append(line)
    exit_code = stdout.channel.recv_exit_status()
    print(f"\n[Exit code: {exit_code}]")
    return exit_code, "".join(output_lines)

def upload_files(client):
    """Upload modified files via SFTP."""
    sftp = client.open_sftp()
    for local, remote in FILES:
        print(f"Uploading {os.path.basename(local)} -> {remote}")
        sftp.put(local, remote)
    sftp.close()
    print("All files uploaded.")

def main():
    action = sys.argv[1] if len(sys.argv) > 1 else "all"

    client = connect()

    try:
        if action in ("upload", "all"):
            upload_files(client)

        if action in ("compile", "all"):
            # Clean kernel_meta cache to avoid ld.lld stale .o file issues
            run_cmd(client,
                "cd /home/npu_user1/r00858213/code/ops-nn && "
                "rm -rf scripts/kernel/binary_script/kernel_meta_* "
                "build_out/ kernels/ 2>/dev/null; echo 'Cache cleaned'",
                timeout=30)
            exit_code, _ = run_cmd(client,
                f"{A5_ENV} && "
                "cd /home/npu_user1/r00858213/code/ops-nn && "
                "bash build.sh --pkg --soc=ascend950 --ops=renorm 2>&1 | tail -80",
                timeout=600)

        if action in ("install", "all", "compile"):
            run_cmd(client,
                f"{A5_ENV} && "
                "cd /home/npu_user1/r00858213/code/ops-nn/build_out && "
                "ls -la *.run 2>/dev/null && "
                "RUN_FILE=$(ls cann-ops-nn-custom_linux-*.run 2>/dev/null | head -1) && "
                'echo "Installing $RUN_FILE..." && '
                "./$RUN_FILE --force 2>&1 | tail -15",
                timeout=120)

        if action in ("test", "all"):
            run_cmd(client,
                f"{A5_ENV} && "
                "export ASCEND_RT_VISIBLE_DEVICES=1 && "
                "cd /home/npu_user1/r00858213/code/ops-nn/norm/renorm && "
                "timeout 120 python3 tests/test_minimal_c.py 2>&1",
                timeout=180)

        if action == "perf":
            run_cmd(client,
                f"{A5_ENV} && "
                "export ASCEND_RT_VISIBLE_DEVICES=1 && "
                "cd /home/npu_user1/r00858213/code/ops-nn/norm/renorm && "
                "timeout 300 python3 tests/perf_big_p.py 2>&1",
                timeout=360)

        if action == "perf_df":
            run_cmd(client,
                f"{A5_ENV} && "
                "export ASCEND_RT_VISIBLE_DEVICES=1 && "
                "cd /home/npu_user1/r00858213/code/ops-nn/norm/renorm && "
                "timeout 300 python3 tests/perf_template_df.py 2>&1",
                timeout=360)

        if action == "perf_bm_vg":
            run_cmd(client,
                f"{A5_ENV} && "
                "export ASCEND_RT_VISIBLE_DEVICES=1 && "
                "cd /home/npu_user1/r00858213/code/ops-nn/norm/renorm && "
                "timeout 300 python3 tests/perf_bm_vg.py 2>&1",
                timeout=360)

        if action == "perf_a2":
            # Run WITHOUT custom op env to use built-in CANN renorm
            run_cmd(client,
                f"{A5_ENV} && "
                "unset ASCEND_CUSTOM_OPP_PATH && "
                "export ASCEND_RT_VISIBLE_DEVICES=1 && "
                "cd /home/npu_user1/r00858213/code/ops-nn/norm/renorm && "
                "timeout 300 python3 tests/perf_a2_baseline.py 2>&1",
                timeout=360)

    finally:
        client.close()

if __name__ == "__main__":
    main()
