# Lane B（工具）正式运行报告

750/750 会话完成（tau2 450 + BFCL 300），预注册题单 seed=20261222
未换题。口径：benchmark 子集 under LOOM harness，非官方分。
复算：python3 bench/adapters/tools/summarize_formal.py
（读 bench/ablation-v3/formal/tools-results.jsonl，750 行无重复键，
traces-tools/ 750 个 gzip）。偏差见 PROTOCOL-DEVIATIONS-tools.md。

## tau2（reward = DB x COMMUNICATE basis，NL 未判 99 会话）

| 域/配置 | ok/n | pass^1 | pass^2 | pass^3 | token 均/会话 | 墙钟均 |
|---|---|---|---|---|---|---|
| retail simple | 74/90 | 23/30 .767 | 21/30 .700 | 20/30 .667 | 60,102 | 83s |
| retail planning | 76/90 | 25/30 .833 | 23/30 .767 | 20/30 .667 | 63,103 | 86s |
| retail deep | 1/90 | 0/30 | 0/30 | 0/30 | 105,916 | 166s |
| airline simple | 47/60 | 14/20 .700 | 13/20 .650 | 13/20 .650 | 41,320 | 94s |
| airline planning | 48/60 | 16/20 .800 | 14/20 .700 | 13/20 .650 | 57,616 | 85s |
| airline deep | 9/60 | 4/20 .200 | 2/20 .100 | 1/20 .050 | 22,383 | 119s |

NL judge（gpt-4.1-2025-04-14）端点不可达：retail 11 题 x9 = 99
会话 nl_unjudged=true、subscores.nl=null、reward_official=null，
只报 DB（retail）/ DBxCOMMUNICATE（airline）。judge token 0。

## BFCL v3 multi-turn（官方 checker，1 trial）

| 类/配置 | ok/n | token 均/会话 | 墙钟均 |
|---|---|---|---|
| base simple | 19/50 .380 | 272,907 | 160s |
| base planning | 21/50 .420 | 187,906 | 122s |
| base summarization | 15/50 .300 | 35,941 | 98s |
| long_context simple | 21/50 .420 | 91,606 | 89s |
| long_context planning | 19/50 .380 | 81,635 | 80s |
| long_context summarization | 3/50 .060 | 28,899 | 140s |

## 成本与失败分类

- token：agent 61,545,258 + user-sim 1,299,617 + judge 0
  = formal 62,844,875；含 pilot 343,745 与 outage archive 43,901，
  lane 累计 63,232,521（用户已取消上限；原外推 30-47M，超因：
  BFCL 循环爆炸超时行单行最高 2.78M token、deep 失败前长跑、
  long_context 大上下文）。墙钟合计 82,512s（串行，并发 1）。
- 失败分类（750 行）：ok 353 / M 192 / F 194 / P 11。
  F 几乎全为 summarization/deep 压缩 orphan tool message -> 502
  （tau2 deep 137、BFCL summarization 41+、探针实证，见偏差 §4）：
  deep 在 retail 1/90、airline 9/60，summarization long_context
  3/50——中间件缺陷主导，非模型能力结论。
- provider outage（2026-12-22 19:33 UTC）137 行已隔离至
  tools-outage-archive.jsonl 并重跑补齐（偏差 §5）；剩余 P 11 行
  含 BFCL 900s 循环爆炸超时 8 行。
- planning vs simple：tau2 两域 planning pass^1 更高、pass^3 持平，
  token +5%（retail）/+39%（airline）；BFCL base planning 更高且
  更省，long_context planning 略低。样本小，不下强结论。
