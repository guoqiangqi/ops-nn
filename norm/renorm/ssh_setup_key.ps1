# SSH 免密配置 + 远程编译验证脚本
# 使用 Posh-SSH 模块

Import-Module Posh-SSH

$remoteHost = "192.168.13.241"
$username = "npu_user1"
$password = "KEueOcOerriTg61y"
$pubkeyPath = "$env:USERPROFILE\.ssh\id_ed25519.pub"

# 读取本地公钥
$pubkey = Get-Content $pubkeyPath -Raw
$pubkey = $pubkey.Trim()

Write-Host "=== Step 1: 配置 SSH 免密 ==="

# 创建凭据
$securePassword = ConvertTo-SecureString $password -AsPlainText -Force
$credential = New-Object System.Management.Automation.PSCredential($username, $securePassword)

# 建立 SSH 会话
$session = New-SSHSession -ComputerName $remoteHost -Credential $credential -AcceptKey -ErrorAction Stop

# 将公钥追加到远程 authorized_keys
$cmd = "mkdir -p ~/.ssh && echo '$pubkey' >> ~/.ssh/authorized_keys && chmod 600 ~/.ssh/authorized_keys && chmod 700 ~/.ssh && echo KEY_SETUP_OK"
$result = Invoke-SSHCommand -SessionId $session.SessionId -Command $cmd
Write-Host $result.Output

# 关闭会话
Remove-SSHSession -SessionId $session.SessionId

Write-Host "=== Step 2: 测试免密登录 ==="
$testResult = ssh -o StrictHostKeyChecking=no -o BatchMode=yes $username@$remoteHost "echo SSH_PASSWORDLESS_OK"
Write-Host $testResult

if ($LASTEXITCODE -eq 0) {
    Write-Host "=== SSH 免密配置成功 ==="
} else {
    Write-Host "=== SSH 免密配置失败 ==="
    exit 1
}
