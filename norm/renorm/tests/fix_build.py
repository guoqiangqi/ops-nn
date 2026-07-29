"""Fix the build by patching func.cmake to add opbase include path."""
import paramiko

HOST = "192.168.13.241"
USER = "npu_user1"
PASS = "KEueOcOerriTg61y"

FUNC_CMAKE = "/home/npu_user1/r00858213/code/ops-nn/cmake/func.cmake"
OPBASE_INC = "/home/npu_user1/r00858213/code/ops-nn/third_party/opbase/include"

client = paramiko.SSHClient()
client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client.connect(HOST, port=22, username=USER, password=PASS,
               timeout=60, banner_timeout=60, auth_timeout=60,
               allow_agent=False, look_for_keys=False)

# Read func.cmake
sftp = client.open_sftp()
with sftp.open(FUNC_CMAKE, "r") as f:
    content = f.read().decode()

# Check if already patched
if OPBASE_INC in content:
    print(f"Already patched with {OPBASE_INC}")
else:
    # Add opbase include to the target_include_directories line
    old_line = "target_include_directories(opbase_tiling_objs PRIVATE ${OP_TILING_INCLUDE})"
    new_line = f"target_include_directories(opbase_tiling_objs PRIVATE ${{OP_TILING_INCLUDE}} {OPBASE_INC})"
    if old_line in content:
        content = content.replace(old_line, new_line)
        with sftp.open(FUNC_CMAKE, "w") as f:
            f.write(content)
        print(f"Patched func.cmake with opbase include path")
    else:
        print(f"WARNING: Could not find target line to patch")
        # Try to find the line
        for i, line in enumerate(content.split('\n')):
            if 'opbase_tiling_objs' in line and 'include' in line.lower():
                print(f"  Line {i+1}: {line}")

sftp.close()
client.close()
print("Done.")
