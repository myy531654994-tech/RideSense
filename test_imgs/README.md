# 成员 4 自测图片清单

把下列图片放到本目录（文件名可改，命令里的路径同步改）：

| 文件名 | 用途 | 期望 |
| :--- | :--- | :--- |
| `fire.jpg` | 真实明火/烟雾 | `verify_roi` 判定为真，不能误拦 |
| `sunset.jpg` | 夕阳、晚霞、车尾红灯、红色霓虹或白雾 | `verify=false` 一级可能误报，`verify=true` 应被过滤 |
| `double_ebike.jpg` | 双人骑电动车 | `count_riders >= 2`，触发 P2 `double_riding` |
| `passerby_ebike.jpg`（可选） | 站立在车旁的路人 | 尽量过滤为 0；不能把路人算成双载 |

运行：

```bash
python members/m4_verify/verify.py test_imgs/fire.jpg
python members/m4_verify/verify.py test_imgs/sunset.jpg
python members/m4_verify/verify.py test_imgs/double_ebike.jpg --bbox 0,298,500,852
```

答辩截图建议使用一级检测框作为输入，保证与线上一致：

```bash
python members/m4_verify/make_demo.py \
  --fire-image test_imgs/fire.jpg \
  --ride-image test_imgs/double_ebike.jpg --ride-bbox 0,298,500,852

python members/m4_verify/make_demo.py \
  --fire-image test_imgs/sunset.jpg
```

> 图片仅用于本地自测与答辩截图；如涉及版权或体积较大，不要随 Git 提交。`test_imgs/` 的上传策略由
> 组长统一决定。

## 本交付包的图片来源

- `fire.jpg`：D-Fire 测试集 `AoF07837`（真实火情/烟雾，原始文件来自
  `sayedgamal99/smoke-fire-detection-yolo` 公开数据集的测试集）；
- `sunset.jpg`：通过百度图片搜索“夕阳晚霞 天空 高清”获取的公开图片；
- `double_ebike.jpg`：通过百度图片搜索“双人骑电动车 两人同乘”获取的公开图片；
- `passerby_ebike.jpg`：通过百度图片搜索“单人骑电动车”获取的公开图片，用于检查车旁路人过滤。

这些图只用于成员 4 的界面自测和答辩截图，不参与训练集切分。

## 全场景演示素材清单与现场操作建议

以下演示图均从各场景**独立 `test` / `val` 数据集**精选，配套演示视频位于 `demo_videos/`（`1280×720`、`15 FPS`、H.264 `avc1` 编码，约 9.3–10.0 秒/段，浏览器原生可播）。

### 推荐演示图片（`test_imgs/`）

| 文件名 | 推荐场景 Tab | 二级复核 | 现场演示看点 |
| :--- | :---: | :---: | :--- |
| `demo_elevator_entering.jpg` | 电梯入梯 (`elevator`) | 关闭 | **真实电梯监控**（`3栋右电梯`）：电动车正推过电梯门进入轿厢，高置信检出 `ebike` (P1) |
| `demo_elevator_cabin_contrast.jpg` | 电梯入梯 (`elevator`) | 关闭 | **真实电梯监控**（`89号楼电梯2`）：电动车推门入梯（`ebike` P1）+ 厅外普通自行车（`bicycle` INFO）同框对照 |
| `demo_elevator_ebike_vs_bike.jpg` | 电梯入梯 (`elevator`) | 关闭 | 室外同框高置信区分 **2 辆 `ebike` (P1)** 与 **1 辆 `bicycle` (INFO)** |
| `demo_elevator_ebike_vs_bike_02.jpg` | 电梯入梯 (`elevator`) | 关闭 | 1 辆 `ebike` + 1 辆 `bicycle` 清晰对照 |
| `double_ebike.jpg` | 电梯入梯 (`elevator`) / 骑行头盔 (`riding`) | **开启** | `elevator` 触发 `count_riders` 双载判定（**P2 `double_riding`**）；`riding` 现役 `C4_allweather_plus` 也可检出近景 `no_helmet`（`0.744`） |
| `passerby_ebike.jpg` | 电梯入梯 (`elevator`) | **开启** | 仅 1 人骑乘，不误报双载 |
| `demo_night_ab_01.jpg` | 先「电梯入梯」再「夜间低照度」 | 关闭 | **A/B 对比亮点**：普通版原始暗图漏检（`0`），切到夜间版自动对比度增强（`L: 2.5 → 61.7`）并检出 **2 辆 `ebike`** |
| `demo_night_ab_02.jpg` | 先「电梯入梯」再「夜间低照度」 | 关闭 | 切换对比：`ebike` 检出数量与置信度明显提升 |
| `fire.jpg` | 消防明火 (`fire`) | **开启** | 无泄漏重训 `B2_v3_s` 真实火情图，经 `verify_roi` 复核输出 **`3` 个 P0 告警框**（`smoke 0.835`、`fire 0.661 / 0.373`） |
| `demo_fire_smoke.jpg` | 消防明火 (`fire`) | **开启** | 真明火 + 浓烟同框，经 `verify_roi` 二级复核后输出 **`6` 个 P0 告警框** |
| `demo_fire_smoke_02.jpg` | 消防明火 (`fire`) | **开启** | 多处真火 + 烟雾双重确认 |
| `sunset.jpg` | 消防明火 (`fire`) | **开启** | 晚霞强红光干扰图，验证 `0` 误报 |
| `demo_riding_multi.jpg` | 骑行头盔 (`riding`) | **开启** | 密集道路多目标（同时检出戴头盔与未戴头盔） |
| `demo_riding_ped_filter.jpg` | 骑行头盔 (`riding`) | 先关再开 | **空间关联过滤亮点**：关闭时检出 `2` 个 `no_helmet`，开启后过滤步行路人仅保留 `1` 个骑行者 |
| `demo_riding_ped_filter_02.jpg` | 骑行头盔 (`riding`) | 先关再开 | 多人道路场景：`no_helmet` 过滤步行路人 |
| `demo_riding_night.jpg` | 骑行头盔 (`riding`) | **开启** | **夜间低照度头盔增强亮点**：系统自动识别暗光（`L < 85`）并启用 Adaptive Gamma + CLAHE 增强，配合现役 **`C4_allweather_plus`** 检出 **`10` 个目标**（`8 helmet + 2 no_helmet`） |

### 推荐演示视频（`demo_videos/`）

| 文件名 | 推荐场景 Tab | 二级复核 | 说明 |
| :--- | :---: | :---: | :--- |
| `demo_elevator.mp4` | 电梯入梯 (`elevator`) | 关闭 | `5` 段真实电梯轿厢监控画面（`3栋右电梯`/`89号楼电梯2`/`88号楼电梯2`/`2栋1单元电梯左`），含电动车推门入梯、轿厢内自行车不误报与电动车 P1 告警对照（`150` 帧 / `10 秒`） |
| `demo_night.mp4` | 夜间低照度 (`night`) | 关闭 | 4 段暗光画面；分析后输出视频自动带 Adaptive Gamma + CLAHE 增强 |
| `demo_fire.mp4` | 消防明火 (`fire`) | **开启** | 4 段明火+烟雾画面，带二级复核过滤与 P0 告警 |
| `demo_riding.mp4` | 骑行头盔 (`riding`) | **开启** | 4 段头盔/路人混合画面，带两轮车空间关联过滤 |

> **局域网摄像头演示提示**：其他设备通过局域网访问并需要实时调用摄像头时，请打开 **`https://<本机局域网IP>:5443`**（或在 `:5000` 的「摄像头」栏点击 **「切换 HTTPS 开镜头」**，首次打开点「高级 → 继续前往」）；HTTP 下也可直接点 **「拍照检测」** 拉起原生相机。

