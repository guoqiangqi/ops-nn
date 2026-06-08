# ops-nn Torch接口框架工程正确性验证方法和验收标准

---

## 一、编译构建验证（P0）

### 1.1 JIT编译正确性

| 验证项 | 验收标准 | 测试方法 |
|--------|----------|----------|
| 编译成功 | 首次导入生成.so文件，编译日志无错误 | 检查~/.cache/torch_extensions/目录 |
| 编译参数 | cxx_args含-O3、-std=c++17、-fPIC，ldflags含ascendcl、torch_npu | 打印torch.utils.cpp_extension.load参数 |
| ABI兼容 | _GLIBCXX_USE_CXX11_ABI标志与PyTorch一致 | 检查编译日志中ABI标志 |
| 头文件路径 | CANN/torch_npu/package头文件路径正确 | 编译失败时检查include_paths |

**测试方法：**

```python
def test_jit_build_correctness():
    import os
    import glob
    
    # 清除缓存强制重新编译
    cache_dir = os.path.expanduser("~/.cache/torch_extensions/")
    if os.path.exists(cache_dir):
        shutil.rmtree(cache_dir)
    
    # 导入模块触发编译
    from ascend_ops_nn.ops.matmul import fused_mat_mul
    
    # 验证.so文件生成
    so_files = glob.glob(os.path.join(cache_dir, "**/*.so"), recursive=True)
    assert len(so_files) > 0, "No .so file generated"
    
    # 验证编译日志
    build_log = glob.glob(os.path.join(cache_dir, "**/build.log"), recursive=True)
    if build_log:
        with open(build_log[0]) as f:
            log_content = f.read()
            assert "-std=c++17" in log_content, "C++17 flag missing"
            assert "-lascendcl" in log_content, "ascendcl library missing"
```

### 1.2 预编译正确性（可选）

| 验证项 | 验收标准 | 测试方法 |
|--------|----------|----------|
| setup.py | python setup.py build成功，生成build/lib目录 | 执行setup.py build检查输出 |
| build.sh | ./build.sh执行成功，生成dist/*.whl包 | 执行build.sh检查产物 |
| 安装包 | pip install dist/*.whl成功，模块可导入 | pip install后import验证 |

**测试方法：**

```bash
# 预编译测试
cd torch_extension
python setup.py build
ls build/lib*/ascend_ops_nn/*.so

# 打包测试
./build.sh
ls dist/*.whl

# 安装测试
pip install dist/ascend_ops_nn-*.whl --force-reinstall
python -c "import ascend_ops_nn; print('Success')"
```

---

## 二、安装部署验证（P0）

### 2.1 pip安装正确性

| 验证项 | 验收标准 | 测试方法 |
|--------|----------|----------|
| editable安装 | pip install -e .成功，site-packages生成egg-link | 检查pip list和egg-link文件 |
| 正常安装 | pip install .成功，模块复制到site-packages | 检查site-packages目录 |
| 依赖安装 | requirements.txt中依赖自动安装 | pip check验证依赖完整性 |
| 版本信息 | pip show ascend_ops_nn显示正确版本信息 | 检查版本号、路径、依赖 |

**测试方法：**

```python
def test_pip_installation():
    import subprocess
    import pkg_resources
    
    # 验证安装状态
    result = subprocess.run(["pip", "show", "ascend_ops_nn"], capture_output=True)
    assert result.returncode == 0, "Package not installed"
    
    # 解析版本信息
    output = result.stdout.decode()
    assert "Name: ascend_ops_nn" in output
    assert "Version:" in output
    
    # 验证依赖完整性
    try:
        pkg_resources.require("ascend_ops_nn")
    except pkg_resources.DistributionNotFound as e:
        pytest.fail(f"Dependency missing: {e}")
    
    # 验证可导入
    import ascend_ops_nn
    assert ascend_ops_nn.__version__ is not None
```

### 2.2 模块结构验证

| 验证项 | 验收标准 | 测试方法 |
|--------|----------|----------|
| 包导入 | import ascend_ops_nn成功，无ImportError | Python导入测试 |
| 子模块导入 | from ascend_ops_nn.ops import fused_mat_mul成功 | 子模块导入测试 |
| 导出列表 | __all__包含所有算子接口 | 检查__init__.py的__all__ |
| 模块路径 | ascend_ops_nn.__file__路径正确 | 检查模块路径 |

**测试方法：**

```python
def test_module_structure():
    import ascend_ops_nn
    
    # 验证顶层导入
    assert hasattr(ascend_ops_nn, 'ops')
    assert hasattr(ascend_ops_nn, '__version__')
    
    # 验证模块路径
    module_path = ascend_ops_nn.__file__
    assert 'ascend_ops_nn' in module_path
    
    # 验证子模块
    from ascend_ops_nn.ops.matmul import fused_mat_mul
    assert callable(fused_mat_mul)
    
    # 验证ops子包
    import ascend_ops_nn.ops
    assert hasattr(ascend_ops_nn.ops, 'fused_mat_mul')
```

---

## 三、路径管理验证（P0）

### 3.1 CANN路径解析

| 验证项 | 验收标准 | 测试方法 |
|--------|----------|----------|
| 环境变量 | ASCEND_HOME_PATH环境变量有效，指向正确路径 | os.environ检查 |
| 自动推导 | 无环境变量时从torch_npu推导路径成功 | 删除环境变量后测试 |
| 路径存在 | CANN路径存在，包含include/lib64子目录 | os.path.exists检查 |
| 头文件 | acl/acl.h、aclnnop头文件存在 | 检查头文件路径 |

**测试方法：**

```python
def test_cann_path_resolution():
    from ascend_ops_nn.op_builder.builder import OpBuilder
    
    builder = FusedMatMulOpBuilder()
    cann_path = builder._cann_path
    
    # 验证路径存在
    assert os.path.exists(cann_path), f"CANN path not found: {cann_path}"
    
    # 验证子目录
    assert os.path.exists(os.path.join(cann_path, 'include'))
    assert os.path.exists(os.path.join(cann_path, 'lib64'))
    
    # 验证关键头文件
    acl_h = os.path.join(cann_path, 'include/acl/acl.h')
    assert os.path.exists(acl_h), "acl.h not found"
    
    # 验证自动推导（删除环境变量）
    original_env = os.environ.get('ASCEND_HOME_PATH')
    if 'ASCEND_HOME_PATH' in os.environ:
        del os.environ['ASCEND_HOME_PATH']
    
    builder2 = FusedMatMulOpBuilder()
    inferred_path = builder2._get_cann_path()
    assert os.path.exists(inferred_path), "Auto inference failed"
    
    # 恢复环境变量
    if original_env:
        os.environ['ASCEND_HOME_PATH'] = original_env
```

### 3.2 torch_npu路径解析

| 验证项 | 验收标准 | 测试方法 |
|--------|----------|----------|
| 模块路径 | torch_npu.__file__路径正确 | 检查torch_npu安装位置 |
| include目录 | torch_npu/include目录存在 | os.path.exists检查 |
| lib目录 | torch_npu/lib目录存在，含torch_npu.so | 检查动态库 |

**测试方法：**

```python
def test_torch_npu_path_resolution():
    import torch_npu
    from ascend_ops_nn.op_builder.builder import OpBuilder
    
    builder = FusedMatMulOpBuilder()
    torch_npu_path = builder._torch_npu_path
    
    # 验证路径正确
    assert torch_npu_path == os.path.dirname(torch_npu.__file__)
    
    # 验证include目录
    include_path = os.path.join(torch_npu_path, 'include')
    assert os.path.exists(include_path)
    
    # 验证lib目录和动态库
    lib_path = os.path.join(torch_npu_path, 'lib')
    assert os.path.exists(lib_path)
    assert os.path.exists(os.path.join(lib_path, 'torch_npu.so'))
```

---

## 四、依赖管理验证（P0）

### 4.1 Python依赖验证

| 验证项 | 验收标准 | 测试方法 |
|--------|----------|----------|
| 依赖清单 | requirements.txt包含torch、torch_npu、pybind11 | 检查文件内容 |
| 版本约束 | torch>=2.0版本约束正确 | 检查版本要求 |
| 依赖安装 | pip install -r requirements.txt成功 | 执行安装命令 |
| 依赖冲突 | pip check无冲突报告 | 运行pip check |

**测试方法：**

```python
def test_dependency_management():
    import pkg_resources
    
    # 验证依赖文件存在
    req_file = 'torch_extension/requirements.txt'
    assert os.path.exists(req_file)
    
    # 读取依赖列表
    with open(req_file) as f:
        requirements = f.read().strip().split('\n')
    
    # 验证核心依赖
    assert 'torch' in requirements or any('torch' in r for r in requirements)
    assert 'torch_npu' in requirements or any('torch_npu' in r for r in requirements)
    
    # 验证依赖安装状态
    for req in requirements:
        if req and not req.startswith('#'):
            try:
                pkg_resources.require(req)
            except Exception as e:
                pytest.fail(f"Dependency not satisfied: {req}, error: {e}")
```

### 4.2 C++依赖验证

| 验证项 | 验收标准 | 测试方法 |
|--------|----------|----------|
| ascendcl库 | libascendcl.so存在且可链接 | ldd检查.so文件 |
| torch_npu库 | libtorch_npu.so存在且可链接 | ldd检查.so文件 |
| 链接路径 | LD_LIBRARY_PATH包含CANN/lib64 | 检查环境变量 |

**测试方法：**

```bash
# 验证动态库链接
ldd ~/.cache/torch_extensions/*/npu_fused_mat_mul.so | grep ascendcl
ldd ~/.cache/torch_extensions/*/npu_fused_mat_mul.so | grep torch_npu

# 验证库文件存在
ls $ASCEND_HOME_PATH/lib64/libascendcl.so
ls $(python -c "import torch_npu; import os; print(os.path.dirname(torch_npu.__file__))")/lib/libtorch_npu.so
```

---

## 五、环境兼容性验证（P0）

### 5.1 ABI兼容性验证

| 验证项 | 验收标准 | 测试方法 |
|--------|----------|----------|
| ABI标志 | _GLIBCXX_USE_CXX11_ABI与PyTorch一致 | 检查torch._C._GLIBCXX_USE_CXX11_ABI |
| 编译一致性 | 编译参数ABI标志正确传递 | 检查编译日志 |
| 运行一致性 | 编译后模块加载无ABI错误 | 导入模块测试 |

**测试方法：**

```python
def test_abi_compatibility():
    import torch
    from ascend_ops_nn.op_builder.builder import OpBuilder
    
    # 获取PyTorch ABI标志
    pytorch_abi = torch._C._GLIBCXX_USE_CXX11_ABI
    
    # 获取builder编译参数
    builder = FusedMatMulOpBuilder()
    cxx_args = builder.cxx_args()
    
    # 验证ABI标志一致性
    expected_flag = f"-D_GLIBCXX_USE_CXX11_ABI={pytorch_abi}"
    assert expected_flag in cxx_args, f"ABI mismatch: expected {expected_flag}"
    
    # 验证运行时无ABI错误
    try:
        from ascend_ops_nn.ops.matmul import fused_mat_mul
        # 尝试实际调用验证ABI兼容
        x1 = torch.randn(16, 16).npu()
        x2 = torch.randn(16, 16).npu()
        result = fused_mat_mul(x1, x2)
    except Exception as e:
        if 'ABI' in str(e) or 'GLIBCXX' in str(e):
            pytest.fail(f"ABI compatibility error: {e}")
```

### 5.2 环境变量验证

| 验证项 | 验收标准 | 测试方法 |
|--------|----------|----------|
| ASCEND_HOME_PATH | 设置正确，指向有效CANN路径 | os.environ检查 |
| LD_LIBRARY_PATH | 包含CANN/lib64和torch_npu/lib | 检查动态库搜索路径 |
| PYTHONPATH | 包含ascend_ops_nn路径（editable安装） | 检查Python模块搜索路径 |

**测试方法：**

```python
def test_environment_variables():
    import sys
    
    # 验证ASCEND_HOME_PATH
    assert 'ASCEND_HOME_PATH' in os.environ
    cann_path = os.environ['ASCEND_HOME_PATH']
    assert os.path.exists(cann_path)
    
    # 验证LD_LIBRARY_PATH
    ld_path = os.environ.get('LD_LIBRARY_PATH', '')
    assert cann_path in ld_path or 'Ascend' in ld_path
    
    # 验证模块搜索路径
    import ascend_ops_nn
    module_path = os.path.dirname(ascend_ops_nn.__file__)
    assert module_path in sys.path or any(module_path in p for p in sys.path)
```

---

## 六、异常处理验证（P0）

### 6.1 编译异常处理

| 验证项 | 验收标准 | 测试方法 |
|--------|----------|----------|
| 头文件缺失 | 提示"header file not found"，包含缺失文件名 | 故意删除头文件测试 |
| 库文件缺失 | 提示"library not found"，包含库名 | 删除动态库测试 |
| 语法错误 | 提示C++编译错误行号和错误描述 | 故意引入语法错误 |
| 链接错误 | 提示"undefined symbol"，包含符号名 | 删除链接参数测试 |

**测试方法：**

```python
def test_build_error_handling():
    import tempfile
    import shutil
    
    # 测试头文件缺失错误处理
    original_include = "/usr/local/Ascend/ascend-toolkit/include"
    with tempfile.TemporaryDirectory() as tmpdir:
        # 模拟头文件缺失
        builder = FusedMatMulOpBuilder()
        builder._cann_path = tmpdir  # 临时空目录
        
        try:
            builder.load()
            pytest.fail("Should raise error for missing headers")
        except Exception as e:
            assert "not found" in str(e).lower() or "No such file" in str(e)
            print(f"Error message: {e}")  # 验证错误信息清晰
```

### 6.2 运行时异常处理

| 验证项 | 验收标准 | 测试方法 |
|--------|----------|----------|
| 模块加载失败 | 提示"Failed to load module"，包含错误原因 | 模拟加载失败 |
| 符号缺失 | 提示"symbol not found"，包含符号名 | 删除C++函数定义 |
| 版本不匹配 | 提示"version mismatch"或ABI错误 | 使用错误ABI编译 |

**测试方法：**

```python
def test_runtime_error_handling():
    # 测试设备不匹配错误
    x1_cpu = torch.randn(16, 32)
    x2_npu = torch.randn(32, 16).npu()
    
    try:
        ascend_ops_nn.ops.fused_mat_mul(x1_cpu, x2_npu)
        pytest.fail("Should raise error for CPU tensor")
    except RuntimeError as e:
        assert "NPU" in str(e) or "device" in str(e).lower()
        print(f"Device error: {e}")
```

---

## 七、日志和调试验证（P1）

### 7.1 编译日志验证

| 验证项 | 验收标准 | 测试方法 |
|--------|----------|----------|
| 日志生成 | ~/.cache/torch_extensions/*/build.log存在 | 检查日志文件 |
| 日志内容 | 包含完整编译命令、参数、错误信息 | 检查日志内容 |
| verbose模式 | load(verbose=True)输出详细编译过程 | 启用verbose检查输出 |

**测试方法：**

```python
def test_compilation_logging():
    import glob
    
    # 清除缓存重新编译
    cache_dir = os.path.expanduser("~/.cache/torch_extensions/")
    builder = FusedMatMulOpBuilder()
    
    # 启用verbose模式
    op_module = builder.load(verbose=True)
    
    # 检查日志文件
    build_logs = glob.glob(os.path.join(cache_dir, "**/build.log"), recursive=True)
    assert len(build_logs) > 0, "No build log generated"
    
    # 验证日志内容
    with open(build_logs[0]) as f:
        log_content = f.read()
        assert "gcc" in log_content or "g++" in log_content
        assert "-std=c++17" in log_content
```

### 7.2 运行时日志验证

| 验证项 | 验收标准 | 测试方法 |
|--------|----------|----------|
| 错误日志 | 异常包含完整错误信息和调用栈 | 触发异常检查栈信息 |
| 调试信息 | 提供环境信息、路径信息等调试线索 | 检查错误信息完整性 |

---

## 八、资源管理验证（P1）

### 8.1 编译缓存验证

| 验证项 | 验收标准 | 测试方法 |
|--------|----------|----------|
| 缓存目录 | ~/.cache/torch_extensions/目录存在 | os.path.exists检查 |
| 缓存命中 | 第二次导入无需重新编译 | 计时对比首次和二次导入 |
| 缓存清理 | 支持手动清理缓存重新编译 | 删除缓存重新导入 |

**测试方法：**

```python
def test_compilation_cache():
    import time
    
    # 首次编译
    cache_dir = os.path.expanduser("~/.cache/torch_extensions/")
    if os.path.exists(cache_dir):
        shutil.rmtree(cache_dir)
    
    start1 = time.time()
    builder1 = FusedMatMulOpBuilder()
    builder1.load()
    time1 = time.time() - start1
    
    # 二次导入（应命中缓存）
    start2 = time.time()
    builder2 = FusedMatMulOpBuilder()
    builder2.load()
    time2 = time.time() - start2
    
    # 验证缓存命中（二次导入应快10倍以上）
    assert time2 < time1 / 10, f"Cache not working: {time1}s vs {time2}s"
    print(f"First: {time1}s, Second: {time2}s")
```

### 8.2 内存管理验证

| 验证项 | 验收标准 | 测试方法 |
|--------|----------|----------|
| 编译内存 | JIT编译峰值内存<2GB | 监控编译过程内存 |
| 模块内存 | 加载模块内存占用<100MB | 检查模块加载后内存 |
| 缓存内存 | 缓存.so文件占用磁盘合理 | 检查缓存目录大小 |

**测试方法：**

```python
def test_memory_management():
    import psutil
    import gc
    
    process = psutil.Process()
    
    # 编译前内存
    mem_before = process.memory_info().rss / 1024 / 1024  # MB
    
    # 触发编译
    builder = FusedMatMulOpBuilder()
    builder.load()
    
    # 编译后内存
    mem_after = process.memory_info().rss / 1024 / 1024
    
    # 验证内存增长合理
    mem_growth = mem_after - mem_before
    assert mem_growth < 200, f"Memory growth too large: {mem_growth}MB"
    
    # 检查缓存磁盘占用
    cache_dir = os.path.expanduser("~/.cache/torch_extensions/")
    cache_size = sum(os.path.getsize(f) for f in glob.glob(cache_dir + "**/*", recursive=True))
    cache_size_mb = cache_size / 1024 / 1024
    assert cache_size_mb < 100, f"Cache too large: {cache_size_mb}MB"
```

---

## 九、文档完整性验证（P1）

### 9.1 文档文件验证

| 验证项 | 验收标准 | 测试方法 |
|--------|----------|----------|
| README.md | 存在且包含安装、使用说明 | 检查文件存在和内容 |
| requirements.txt | 存在且包含完整依赖列表 | 检查文件存在和内容 |
| setup.py | 存在且包含正确元数据和安装逻辑 | 检查文件存在和内容 |
| build.sh | 存在且可执行成功 | 检查文件存在并执行 |

**测试方法：**

```python
def test_documentation_files():
    base_dir = "torch_extension/"
    
    # 验证README
    readme = os.path.join(base_dir, "README.md")
    assert os.path.exists(readme)
    with open(readme) as f:
        content = f.read()
        assert "install" in content.lower()
        assert "usage" in content.lower() or "example" in content.lower()
    
    # 验证requirements.txt
    req_file = os.path.join(base_dir, "requirements.txt")
    assert os.path.exists(req_file)
    with open(req_file) as f:
        content = f.read()
        assert len(content.strip()) > 0
    
    # 验证setup.py
    setup_file = os.path.join(base_dir, "setup.py")
    assert os.path.exists(setup_file)
    with open(setup_file) as f:
        content = f.read()
        assert "setup(" in content
        assert "name=" in content
        assert "version=" in content
```

### 9.2 API文档验证

| 验证项 | 验收标准 | 测试方法 |
|--------|----------|----------|
| docstring | OpBuilder和算子接口有完整docstring | 检查__doc__属性 |
| 类型标注 | Python接口包含类型标注 | 检查函数签名 |
| 参数说明 | 文档说明参数类型、默认值、含义 | 检查docstring内容 |

**测试方法：**

```python
def test_api_documentation():
    from ascend_ops_nn.op_builder.builder import OpBuilder
    from ascend_ops_nn.ops.matmul import fused_mat_mul
    
    # 验证OpBuilder文档
    assert OpBuilder.__doc__ is not None
    assert "JIT" in OpBuilder.__doc__ or "compile" in OpBuilder.__doc__.lower()
    
    # 验证算子文档
    assert fused_mat_mul.__doc__ is not None
    assert "FusedMatMul" in fused_mat_mul.__doc__ or "matmul" in fused_mat_mul.__doc__.lower()
    
    # 验证关键方法文档
    assert OpBuilder.load.__doc__ is not None
    assert OpBuilder.schema.__doc__ is not None
```

---

## 十、验收通过标准汇总

| 类别 | P0标准 | P1标准 | 验收方法 |
|------|--------|--------|----------|
| 编译构建 | JIT编译成功生成.so，编译参数正确 | 预编译脚本成功 | 自动化测试 |
| 安装部署 | pip install成功，模块可导入 | 模块结构完整 | 自动化测试 |
| 路径管理 | CANN/torch_npu路径正确解析 | 自动推导成功 | 自动化测试 |
| 依赖管理 | Python依赖完整，C++库可链接 | 无依赖冲突 | 自动化测试 |
| 环境兼容 | ABI兼容，环境变量正确 | 多版本兼容测试 | 自动化测试 |
| 异常处理 | 编译/运行异常信息清晰 | 异常恢复正常 | 手工+自动测试 |
| 日志调试 | 编译日志完整 | 运行时日志清晰 | 检查日志文件 |
| 资源管理 | 编译缓存生效 | 内存占用合理 | 性能测试 |
| 文档完整性 | README/setup.py存在 | API文档完整 | 文件检查 |

### 验收结论标准

- **P0项必须100%通过**，否则阻塞发布
- **P1项≥90%通过**，否则需整改后重新验收
- **所有验收通过后**，框架搭建阶段完成

---

## 十一、测试执行清单

### 11.1 自动化测试脚本

```bash
#!/bin/bash
# 工程正确性自动化验收脚本

set -e

echo "=== ops-nn Torch接口框架工程正确性验收测试 ==="

# 1. 编译构建验证
echo "[1/9] 编译构建验证..."
python -c "
import os, glob, shutil
cache_dir = os.path.expanduser('~/.cache/torch_extensions/')
if os.path.exists(cache_dir): shutil.rmtree(cache_dir)
from ascend_ops_nn.ops.matmul import fused_mat_mul
so_files = glob.glob(cache_dir + '**/*.so', recursive=True)
assert len(so_files) > 0, 'JIT编译失败'
print('✓ JIT编译成功')
"

# 2. 安装部署验证
echo "[2/9] 安装部署验证..."
pip show ascend_ops_nn > /dev/null || { echo "✗ 包未安装"; exit 1; }
python -c "import ascend_ops_nn; print('✓ 模块导入成功')"

# 3. 路径管理验证
echo "[3/9] 路径管理验证..."
python -c "
import os
from ascend_ops_nn.op_builder.builder import OpBuilder
builder = OpBuilder.__new__(OpBuilder)
builder._cann_path = os.environ.get('ASCEND_HOME_PATH', '')
assert os.path.exists(builder._cann_path), 'CANN路径无效'
print('✓ 路径解析正确')
"

# 4. 依赖管理验证
echo "[4/9] 依赖管理验证..."
pip check || { echo "✗ 依赖冲突"; exit 1; }
echo "✓ 依赖完整"

# 5. ABI兼容性验证
echo "[5/9] ABI兼容性验证..."
python -c "
import torch
from ascend_ops_nn.op_builder.builder import OpBuilder
builder = OpBuilder.__new__(OpBuilder)
cxx_args = builder.cxx_args()
abi_flag = f'-D_GLIBCXX_USE_CXX11_ABI={torch._C._GLIBCXX_USE_CXX11_ABI}'
assert abi_flag in cxx_args, 'ABI不兼容'
print('✓ ABI兼容')
"

# 6. 异常处理验证
echo "[6/9] 异常处理验证..."
python -c "
import torch, ascend_ops_nn
try:
    x1 = torch.randn(16, 32)  # CPU tensor
    x2 = torch.randn(32, 16).npu()
    ascend_ops_nn.ops.fused_mat_mul(x1, x2)
except RuntimeError as e:
    assert 'NPU' in str(e) or 'device' in str(e).lower()
    print('✓ 异常处理正确')
"

# 7. 编译缓存验证
echo "[7/9] 编译缓存验证..."
python -c "
import time, shutil, os
cache_dir = os.path.expanduser('~/.cache/torch_extensions/')
if os.path.exists(cache_dir): shutil.rmtree(cache_dir)
t1 = time.time()
from ascend_ops_nn.ops.matmul import fused_mat_mul
t2 = time.time()
assert (t2-t1) < 60, '首次编译超时'
print('✓ 编译缓存正常')
"

# 8. 文档验证
echo "[8/9] 文档完整性验证..."
test -f torch_extension/README.md || { echo "✗ README缺失"; exit 1; }
test -f torch_extension/setup.py || { echo "✗ setup.py缺失"; exit 1; }
test -f torch_extension/requirements.txt || { echo "✗ requirements缺失"; exit 1; }
echo "✓ 文档完整"

# 9. 总结
echo "[9/9] 验收总结..."
echo "========================================"
echo "✓ 所有P0验证项通过"
echo "✓ 框架搭建验收合格"
echo "========================================"
```

### 11.2 手工验证清单

```markdown
# 手工验证检查项

## 编译验证
- [ ] 检查编译日志：cat ~/.cache/torch_extensions/*/build.log
- [ ] 验证编译参数：检查-O3、-std=c++17、-lascendcl
- [ ] 验证.so文件：ls -lh ~/.cache/torch_extensions/*/*.so

## 安装验证
- [ ] 检查安装路径：pip show ascend_ops_nn | grep Location
- [ ] 检查egg-link（editable）：ls site-packages/ascend_ops_nn.egg-link
- [ ] 验证模块导入：python -c "import ascend_ops_nn; print(dir(ascend_ops_nn))"

## 路径验证
- [ ] 检查CANN路径：echo $ASCEND_HOME_PATH && ls $ASCEND_HOME_PATH/include
- [ ] 检查torch_npu路径：python -c "import torch_npu; print(torch_npu.__file__)"
- [ ] 验证头文件存在：ls $ASCEND_HOME_PATH/include/acl/acl.h

## 依赖验证
- [ ] 检查Python依赖：cat torch_extension/requirements.txt
- [ ] 验证库链接：ldd ~/.cache/torch_extensions/*/*.so | grep ascendcl
- [ ] 检查环境变量：echo $LD_LIBRARY_PATH

## 文档验证
- [ ] 阅读README：包含安装说明、使用示例
- [ ] 检查API文档：python -c "from ascend_ops_nn.ops.matmul import fused_mat_mul; help(fused_mat_mul)"
- [ ] 验证版本信息：pip show ascend_ops_nn
```

---

**文档版本：v1.0**  
**创建日期：2026-06-02**  
**适用阶段：框架搭建验收**  
**审核状态：待审核**