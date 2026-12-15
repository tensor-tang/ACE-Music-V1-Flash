# 8080 部署模板

本文件仅包含示例值。真实域名、IP、模型路径、环境路径、PID 和部署日志应保存在仓库外的私有配置目录中。

原生服务监听 `127.0.0.1:18080`，`src/tools/network_proxy.py` 将它转发到网络端口 8080。代理使用原生服务提供的网页资源，保留流式响应、音频 Range 及 Host/Origin 校验。

在已经配置好模型依赖和动态库路径的推理环境中，按实际环境替换以下示例：

```sh
export CUDA_VISIBLE_DEVICES=0
export ACEMUSIC_PYTHON=/path/to/inference/python
export ACEMUSIC_ALLOWED_HOSTS=music.example
export XDG_CONFIG_HOME=/path/to/private-config
```

在私有配置目录的 `acemusic/settings.json` 中保存：

```json
{"launch":{"mode":"auto","vram_4gb":true,"loop_depth":2}}
```

启动模型服务：

```sh
acemusic service start --backend pytorch --lm-backend vllm --models /path/to/models --out /path/to/music --port 18080 --json
```

单独启动网络入口：

```sh
/path/to/inference/python src/tools/network_proxy.py --port 8080 --upstream http://127.0.0.1:18080
```

`ACEMUSIC_ALLOWED_HOSTS` 应填写用户实际访问的域名或 IP，多个地址用逗号分隔。网页入口示例为 `http://music.example:8080/`，本机也可访问 `http://127.0.0.1:8080/`。

采用持久化设置启用 4 GB 模式，因此网页中仍可取消勾选并保存重启。网页“保存并重启”会重启模型服务，网络入口继续转发。使用进程管理器维护这两个进程时，将真实配置和日志放在仓库外。

停止模型服务：

```sh
ACEMUSIC_HOST=http://127.0.0.1:18080 acemusic service stop --json
```

网络入口可通过其进程管理器发送 SIGTERM 关闭。服务 PID、具体机器地址及启动凭据不应提交到 Git。
