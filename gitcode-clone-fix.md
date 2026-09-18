# git clone gitcode.com 报错 "Recv failure: Connection reset by peer" 解决方案

## 报错现象

```bash
git clone https://gitcode.com/cann/canndev.git
# fatal: unable to access 'https://gitcode.com/cann/canndev.git/': Recv failure: Connection reset by peer
```

说明 TCP 连接被对端或中间网络设备中断，不是 git 本身的问题。

## 排查步骤

### 1. 先确认是网络问题还是站点问题

```bash
curl -v https://gitcode.com
```

- 完全连不上 → 本地网络/防火墙/代理问题
- 能连上但 git 中途断开 → 传输被重置，试下面的缓冲/浅克隆方案

### 2. 检查并配置代理

```bash
# 查看当前代理配置
git config --global --get http.proxy

# 如环境需要代理（端口按实际修改）
git config --global http.proxy http://127.0.0.1:7890
git config --global https.proxy http://127.0.0.1:7890

# 如不需要代理但被误配置，清除
git config --global --unset http.proxy
git config --global --unset https.proxy
```

### 3. 加大缓冲 + 浅克隆（大仓库常用）

```bash
git config --global http.postBuffer 524288000
git clone --depth 1 https://gitcode.com/cann/canndev.git

# 之后如需完整历史
git -C canndev fetch --unshallow
```

### 4. 改用 SSH 协议

```bash
git clone git@gitcode.com:cann/canndev.git
```

（需先在 GitCode 账号中配置 SSH 公钥）

### 5. GitCode 服务不稳定时

稍后重试，或尝试强制 HTTP/1.1（某些网络下 HTTP/2 会被重置）：

```bash
git config --global http.version HTTP/1.1
```

## 推荐组合（网络较差环境）

```bash
git config --global http.postBuffer 524288000
git config --global http.version HTTP/1.1
git clone --depth 1 https://gitcode.com/cann/canndev.git
```
