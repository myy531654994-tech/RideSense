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

