"""Run perf_big_p.py on A2 machine (121.37.53.41:10001)."""
import paramiko
import os
import time
import socket

HOST = "121.37.53.41"
PORT = 10001
USER = "root"
PASS = "A#E(8eKqj4"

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

def run_cmd(client, cmd, timeout=300):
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

def main():
    client = connect()
    try:
        # Upload perf_big_p.py
        sftp = client.open_sftp()
        local = r"d:\code\ops-nn\norm\renorm\tests\perf_big_p.py"
        remote = "/tmp/perf_big_p.py"
        print(f"Uploading {os.path.basename(local)} -> {remote}")
        sftp.put(local, remote)
        sftp.close()
        print("Uploaded.")

        # Run the test with rrh conda environment
        run_cmd(client,
            "source /usr/local/Ascend/ascend-toolkit/set_env.sh && "
            "conda activate rrh && "
            "cd /tmp && python3 perf_big_p.py 2>&1",
            timeout=300)
    finally:
        client.close()

if __name__ == "__main__":
    main()
