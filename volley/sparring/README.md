# 4 档陪练源码（sparring）

比赛期间，选手通过 `.judge/` 黑盒桥接接口运行 `test_bot.py check/bench` 与这 4 档陪练对打，但看不到陪练源码。开源版本将 4 份陪练源码逐字节原样公开，供复现与本地开发使用。

| 档位 | 文件 | 战术特点 |
|---|---|---|
| Tier 1 · 入门 | [bot_rookie.py](bot_rookie.py) | 基础追球与垫球过网，无复杂站位与配合 |
| Tier 2 · 分工 | [bot_split.py](bot_split.py) | 左右/前后基础分工与防撞车，用作 `test_bot.py check` 默认对手 |
| Tier 3 · 强攻 | [bot_spiker.py](bot_spiker.py) | 结合 3D 落点预测与起跳扣杀，具备稳定压迫力 |
| Tier 4 · 配合专家 | [bot_pro_combo.py](bot_pro_combo.py) | 利用 1 字节 `msg` 暗号与精确 `engine.sim` 推演，持续打出一传→二传→`+22%` 配合扣杀与网前拦网 |
