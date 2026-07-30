"""Remote execution helper for A2 machine (121.37.53.41:10001, Ascend910B)."""
import paramiko
import os
import sys
import time
import socket

HOST = "121.37.53.41"
PORT = 10001
USER = "root"
PASS = "A#E(8eKqj4"
REMOTE_DIR = "/tmp/renorm_perf"

FILES = [
    (r"d:\code\ops-nn\norm\renorm\tests\perf_a2_baseline.py",
     f"{REMOTE_DIR}/perf_a2_baseline.py"),
]

def connect(max_attempts=15, base_wait=30):
    for attempt in range(max_attempts):
        try:
            client = paramiko.SSHClient()
            client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
            print(f"Connecting attempt {attempt+1}/{max_attempts} to {HOST}:{PORT}...")
            client.connect(HOST, port=PORT, username=USER, password=PASS,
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
    sftp = client.open_sftp()
    try:
        sftp.mkdir(REMOTE_DIR)
    except IOError:
        pass  # dir exists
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

        if action in ("test", "all", "perf"):
            run_cmd(client,
                "source /root/miniconda3/etc/profile.d/conda.sh && conda activate rrh && "
                "source /opt/rrh/zhengbao/0609/ascend-toolkit/set_env.sh && "
                "export ASCEND_CUSTOM_OPP_PATH=/opt/rrh/zhengbao/0609/cann/opp && "
                "export ASCEND_RT_VISIBLE_DEVICES=0 && "
                f"cd {REMOTE_DIR} && "
                "timeout 300 python3 perf_a2_baseline.py 2>&1",
                timeout=360)
    finally:
        client.close()

if __name__ == "__main__":
    main()
